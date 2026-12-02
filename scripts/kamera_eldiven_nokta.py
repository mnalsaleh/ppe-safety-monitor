"""Guided live comparison of MediaPipe hand regions and V4 glove detections."""
from __future__ import annotations

import argparse
import json
import os
import runpy
import struct
import subprocess
import sys
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from functools import cache
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from time import monotonic

import cv2
import numpy as np
from PIL import Image

from kamera_eldiven_el_bolgesi import GLOVE_CONFIDENCE, GLOVE_RUN, LABELS, ROOT, load_checkpoint, predict, sha
from kamera_eldiven_v2 import CLASSES, Cancelled, frame_from, preview
from stage4_glove_gate import (
    HAND_MATCH_IOU, MAX_GEAR_TO_HAND_AREA, MIN_HAND_COVERAGE,
    GloveState, HandDecision, evaluate_hands,
)

MEDIA_RUN = ROOT / "pilot_el_noktalari_20261130_01"
MEDIA_PYTHON = MEDIA_RUN / ".venv-mediapipe" / "Scripts" / "python.exe"
CLASSIFIER_RUN = ROOT / "pilot_el_siniflandirma_20261130_01"
CLASSIFIER_CONFIDENCE = .50
CLASSIFIER_MARGIN = .12
CLASSIFIER_SIZE = 160
FRAME_HEADER = struct.Struct("<II")
MAX_PIXELS = 1920 * 1080
WINDOW = "PPE Safety Monitor | Eldiven canli pilot"
MEASURE_SECONDS = 6.0
SAMPLE_INTERVAL = .20
MATCHING = {
    "iou": HAND_MATCH_IOU,
    "min_hand_coverage": MIN_HAND_COVERAGE,
    "max_gear_to_hand_area": MAX_GEAR_TO_HAND_AREA,
    "require_gear_center_in_hand": True,
}
CONDITIONS = (
    ("eldivenli", "Eldivenli tek el | Acik avuc, yana eg, el sirti", GloveState.GLOVED),
    ("ciplak", "Ciplak tek el | Eldiven masada | Ayni hareketler", GloveState.BARE),
    ("arka_plan", "Iki el kadraj disinda | Eldiven masada", None),
)


class HandWorker:
    def __enter__(self):
        if not MEDIA_PYTHON.is_file():
            raise RuntimeError("MediaPipe ortami hazir degil")
        self.messages: Queue[bytes] = Queue()
        env = dict(os.environ, MPLCONFIGDIR=str(MEDIA_RUN / ".matplotlib"))
        self.process = subprocess.Popen(
            [str(MEDIA_PYTHON), "-u", str(Path(__file__).with_name("el_nokta_isci.py"))],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env,
        )
        self.reader = Thread(target=self._receive, daemon=True)
        self.reader.start()
        try:
            self.metadata = self._reply(45)
            if self.metadata.get("ready") is not True:
                raise RuntimeError("El modeli baslatilamadi")
        except BaseException:
            self.close()
            raise
        return self

    def _receive(self):
        assert self.process.stdout is not None
        with self.process.stdout as stream:
            for line in stream:
                self.messages.put(line)
        self.messages.put(b"")

    def _reply(self, timeout: int) -> dict:
        try:
            line = self.messages.get(timeout=timeout)
        except Empty as exc:
            raise RuntimeError("El modeli zamaninda yanit vermedi") from exc
        if not line:
            raise RuntimeError("El modeli islemi kapandi. Terminaldeki hata satirlarini kontrol edin.")
        return json.loads(line)

    def predict(self, frame) -> list[dict]:
        height, width = frame.shape[:2]
        if frame.shape != (height, width, 3) or frame.dtype != np.uint8 or not 0 < width * height <= MAX_PIXELS:
            raise ValueError("8 bit renkli kamera karesi bekleniyor")
        assert self.process.stdin is not None
        try:
            self.process.stdin.write(FRAME_HEADER.pack(width, height))
            self.process.stdin.write(frame.tobytes())
            self.process.stdin.flush()
        except BrokenPipeError as exc:
            raise RuntimeError("El modeline kamera karesi gonderilemedi") from exc
        return self._reply(10)["hands"]

    def close(self):
        if self.process.stdin is not None:
            try:
                self.process.stdin.close()
            except BrokenPipeError:
                pass
        try:
            self.process.wait(timeout=4)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.reader.join(timeout=2)

    def __exit__(self, *_):
        self.close()


def v4_in_regions(frame, hands, glove_model, device: str):
    raw = predict(glove_model, frame, GLOVE_CONFIDENCE, device)
    candidates = [{"xyxy": tuple(hand["xyxy"]), "class_name": "hand", "confidence": 1.0}
                  for hand in hands]
    return raw, evaluate_hands(candidates, raw, allow_hand_coverage=True)


def infer(frame, hand_model: HandWorker, glove_model, device: str):
    hands = hand_model.predict(frame)
    raw, decisions = v4_in_regions(frame, hands, glove_model, device)
    return hands, raw, decisions


@cache
def classifier_crop():
    recipe = runpy.run_path(str(CLASSIFIER_RUN / "egit.py"))
    if recipe["SIZE"] != CLASSIFIER_SIZE or recipe["CONTEXT"] != CLASSIFIER_MARGIN:
        raise ValueError("Siniflandirici kirpim tarifi dogrulanan deneyle eslesmiyor")
    return recipe["hand_chip"]


def classify_regions(frame, hands, model, device: str):
    if not hands:
        return [], []
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    make_crop = classifier_crop()
    crops = [make_crop(image, hand["xyxy"], CLASSIFIER_MARGIN) for hand in hands]
    predictions = model.predict(crops, imgsz=CLASSIFIER_SIZE, device=device,
                                quantize=32, verbose=False, save=False)
    records, decisions = [], []
    for hand, prediction in zip(hands, predictions, strict=True):
        gloved, bare = prediction.probs.data.tolist()
        confidence = max(gloved, bare)
        if confidence < CLASSIFIER_CONFIDENCE or gloved == bare:
            state, reason = GloveState.UNCERTAIN, "classifier_uncertain"
        else:
            state = GloveState.GLOVED if gloved > bare else GloveState.BARE
            reason = "crop_classifier"
        box = tuple(hand["xyxy"])
        records.append({"xyxy": box, "gloves": gloved, "no_gloves": bare})
        decisions.append(HandDecision(box, confidence, state, reason))
    return records, decisions


def infer_classified_hands(frame, hand_model: HandWorker, model, device: str):
    hands = hand_model.predict(frame)
    records, decisions = classify_regions(frame, hands, model, device)
    return hands, records, decisions


def paired_metadata(v4_hash: str, crop_hash: str) -> dict:
    return {**decision_metadata(v4_hash, False), **decision_metadata(crop_hash, True),
            "method": "paired_v4_and_hand_crop"}


def decision_metadata(model_hash: str, classifier: bool) -> dict:
    if classifier:
        return {"method": "hand_crop_classifier", "classifier_sha256": model_hash,
                "classifier_confidence": CLASSIFIER_CONFIDENCE,
                "classifier_margin": CLASSIFIER_MARGIN, "classifier_imgsz": CLASSIFIER_SIZE}
    return {"glove_sha256": model_hash, "glove_confidence": GLOVE_CONFIDENCE, "matching": MATCHING}


def frame_outcome(decisions: list[HandDecision], expected: GloveState | None) -> str:
    if expected is None:
        if any(item.state is not GloveState.UNCERTAIN for item in decisions):
            return "unexpected_decision"
        return "uncertain" if decisions else "clear"
    if len(decisions) != 1 or decisions[0].state is GloveState.UNCERTAIN:
        return "uncertain"
    return "matched" if decisions[0].state is expected else "wrong_class"


def measure_frame(frame, hand_model, glove_model, device, expected, *, classifier=False, comparison_model=None):
    if comparison_model is not None:
        hands = hand_model.predict(frame)
        raw, decisions = v4_in_regions(frame, hands, glove_model, device)
        crop_predictions, crop_decisions = classify_regions(frame, hands, comparison_model, device)
        details = {"raw_v4": raw, "crop_predictions": crop_predictions,
                   "crop_decisions": [asdict(item) for item in crop_decisions],
                   "crop_outcome": frame_outcome(crop_decisions, expected)}
    else:
        detect = infer_classified_hands if classifier else infer
        evidence_key = "crop_predictions" if classifier else "raw_v4"
        hands, raw, decisions = detect(frame, hand_model, glove_model, device)
        details = {evidence_key: raw}
        crop_decisions = None
    details.update({"decisions": [asdict(item) for item in decisions],
                    "outcome": frame_outcome(decisions, expected)})
    return hands, decisions, crop_decisions, details


def display_state(decisions):
    if not decisions:
        return "El bulunamadi"
    if len(decisions) != 1:
        return "Birden fazla el kutusu"
    return LABELS[decisions[0].state][0]


def draw(frame, hands, decisions):
    height, width = frame.shape[:2]
    for hand in hands:
        for x, y in hand["points"]:
            if 0 <= x < 1 and 0 <= y < 1:
                cv2.circle(frame, (round(x * width), round(y * height)), 2, (100, 220, 70), -1)
    for decision in decisions:
        x1, y1, x2, y2 = map(round, decision.xyxy)
        label, color = LABELS[decision.state]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, max(50, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2, cv2.LINE_AA)


def draw_preview(frame, hands, decisions, crop_decisions):
    draw(frame, hands, decisions)
    if crop_decisions is not None:
        height, width = frame.shape[:2]
        cv2.rectangle(frame, (0, height - 31), (width - 1, height - 1), (25, 25, 25), -1)
        labels = f"V4: {display_state(decisions)} | Kirpim: {display_state(crop_decisions)}"
        cv2.putText(frame, labels, (8, height - 9), cv2.FONT_HERSHEY_SIMPLEX,
                    .52, (245, 245, 245), 1, cv2.LINE_AA)


def capture(camera, hand_model, glove_model, device, condition, records, *, classifier=False, comparison_model=None):
    case, prompt, expected = condition
    print(prompt, flush=True)
    while True:
        frame = frame_from(camera)
        hands, decisions, crop_decisions, _ = measure_frame(
            frame, hand_model, glove_model, device, expected,
            classifier=classifier, comparison_model=comparison_model,
        )
        draw_preview(frame, hands, decisions, crop_decisions)
        if preview(frame, f"{prompt} | Enter", window=WINDOW) in (10, 13):
            break

    first = monotonic()
    next_sample = 0.0
    while (elapsed := monotonic() - first) < MEASURE_SECONDS:
        frame = frame_from(camera)
        hands, decisions, crop_decisions, details = measure_frame(
            frame, hand_model, glove_model, device, expected,
            classifier=classifier, comparison_model=comparison_model,
        )
        if elapsed >= next_sample:
            records.append({
                "elapsed_s": round(elapsed, 4), "frame_size_wh": [frame.shape[1], frame.shape[0]],
                "detected_hands": len(hands), **details,
            })
            next_sample = (int(elapsed / SAMPLE_INTERVAL) + 1) * SAMPLE_INTERVAL
        draw_preview(frame, hands, decisions, crop_decisions)
        preview(frame, f"{case} | Olcum {elapsed:.1f}/{MEASURE_SECONDS:g} sn | Q/Esc", window=WINDOW)


def live(hand_model, glove_model, device, camera_index, glove_hash, *, classifier=False, comparison=None):
    camera = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not camera.isOpened():
        camera.release()
        camera = cv2.VideoCapture(camera_index, cv2.CAP_MSMF)
    started = datetime.now().astimezone()
    comparison_model, comparison_hash = comparison if comparison else (None, None)
    metadata = paired_metadata(glove_hash, comparison_hash) if comparison else decision_metadata(glove_hash, classifier)
    result = {
        "started_at": started.isoformat(), "status": "interrupted",
        "protocol": "one visible hand during positive stages; no hands during table stage",
        "hand_model": hand_model.metadata, **metadata,
        "measure_seconds": MEASURE_SECONDS,
        "sample_interval_s": SAMPLE_INTERVAL, "conditions": [],
    }
    try:
        if not camera.isOpened():
            raise RuntimeError(f"Kamera {camera_index} acilamadi. Acik kamera uygulamalarini kapatin.")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        print("Her kosul hazir olunca kamera penceresinde Enter'a basin. Q/Esc: cikis.", flush=True)
        for condition in CONDITIONS:
            case, _, expected = condition
            rows: list[dict] = []
            stage = {"case": case, "expected": expected, "frames": rows, "complete": False}
            result["conditions"].append(stage)
            capture(camera, hand_model, glove_model, device, condition, rows,
                    classifier=classifier, comparison_model=comparison_model)
            stage["complete"] = bool(rows)
        if all(stage["complete"] for stage in result["conditions"]):
            result["status"] = "complete"
    except (Cancelled, KeyboardInterrupt):
        print("Oturum erken kapatildi.", flush=True)
    finally:
        camera.release()
        cv2.destroyAllWindows()
        if result["conditions"]:
            for stage in result["conditions"]:
                rows = stage["frames"]
                stage["counts"] = dict(Counter(row["outcome"] for row in rows))
                stage["gated_gloves_frames"] = sum(any(d["state"] == GloveState.GLOVED for d in row["decisions"]) for row in rows)
                stage["frames_with_hand"] = sum(row["detected_hands"] > 0 for row in rows)
                raw_summary = ""
                if not classifier:
                    stage["raw_gloves_frames"] = sum(any(b["class_name"] == "gloves" for b in row["raw_v4"]) for row in rows)
                    raw_summary = f"V4 eldiven kutusu {stage['raw_gloves_frames']} | "
                if comparison:
                    stage["crop_counts"] = dict(Counter(row["crop_outcome"] for row in rows))
                    stage["crop_gloves_frames"] = sum(any(d["state"] == GloveState.GLOVED
                                                         for d in row["crop_decisions"]) for row in rows)
                    print(f"{stage['case']} | {len(rows)} kare | V4 {stage['counts']} | "
                          f"Kirpim {stage['crop_counts']}", flush=True)
                else:
                    print(f"{stage['case']} | {len(rows)} kare | {stage['counts']} | "
                          f"{raw_summary}Pilot eldivenli {stage['gated_gloves_frames']}", flush=True)
            if comparison:
                output, prefix = CLASSIFIER_RUN / "karsilastirma_oturumlari", "eldiven_karsilastirma"
            elif classifier:
                output, prefix = CLASSIFIER_RUN / "canli_oturumlar", "eldiven_kirpim"
            else:
                output, prefix = MEDIA_RUN / "canli_oturumlar", "eldiven_nokta"
            output.mkdir(exist_ok=True)
            path = output / f"{prefix}_{started:%Y%m%d_%H%M%S_%f}.json"
            with path.open("x", encoding="utf8") as handle:
                json.dump(result, handle, ensure_ascii=False, indent=2)
            print(f"Sonuc: {path}", flush=True)


def replay(hand_model, glove_model, device, protocol: Path, output: Path, glove_hash: str, *, classifier=False,
           comparison=None):
    comparison_model, comparison_hash = comparison if comparison else (None, None)
    metadata = paired_metadata(glove_hash, comparison_hash) if comparison else decision_metadata(glove_hash, classifier)
    plan = json.loads(protocol.read_bytes())
    session = ROOT / "test_sessions" / plan["session"]
    manifest = session / "session.json"
    if sha(manifest) != plan["manifest_sha256"]:
        raise ValueError("Oturum ozeti protokolle eslesmiyor")
    hashes = {row["image"]: row["sha256"] for row in json.loads(manifest.read_bytes())["records"]}
    records = []
    for row in plan["records"]:
        image = session / row["image"]
        if sha(image) != hashes[row["image"]]:
            raise ValueError(f"Kare degismis: {image}")
        frame = cv2.imdecode(np.frombuffer(image.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"Kare okunamadi: {image}")
        expected = {"gloves": GloveState.GLOVED, "no_gloves": GloveState.BARE, None: None}[row["expected"]]
        hands, _, _, details = measure_frame(
            frame, hand_model, glove_model, device, expected,
            classifier=classifier, comparison_model=comparison_model,
        )
        records.append({"image": row["image"], "case": row["case"],
                        "hand_boxes": [h["xyxy"] for h in hands], **details})
    with output.open("x", encoding="utf8") as handle:
        json.dump({"session": plan["session"], "protocol_sha256": sha(protocol),
                   "hand_model": hand_model.metadata, **metadata,
                   "records": records}, handle, indent=2)
    print(f"Kayitli kareler ayni canli akisla islendi: {len(records)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--check-only", action="store_true")
    options.add_argument("--replay", type=Path)
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--classifier", action="store_true", help="El kirpimi siniflandirici pilotu")
    models.add_argument("--compare", action="store_true", help="Iki modeli ayni karelerde olc")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("cpu", "0"), default="0")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()
    if args.camera < 0 or bool(args.replay) != bool(args.output):
        parser.error("Kamera numarasi pozitif veya sifir olmali. Kayitli test icin --replay ve --output birlikte gerekir.")

    comparison = None
    if args.classifier:
        classifier_crop()
        glove_model, glove_hash = load_checkpoint(CLASSIFIER_RUN, "siniflandirici.json", "weights_sha256", CLASSES)
    else:
        glove_model, glove_hash = load_checkpoint(GLOVE_RUN, "egitim_tamamlandi.json", "best_sha256", CLASSES)
        if args.compare:
            classifier_crop()
            comparison = load_checkpoint(CLASSIFIER_RUN, "siniflandirici.json", "weights_sha256", CLASSES)
    with HandWorker() as worker:
        if args.check_only:
            if args.compare:
                label = "V4 ve el kirpimi siniflandiricisi"
            else:
                label = "El kirpimi siniflandiricisi" if args.classifier else "V4 modeli"
            print(f"MediaPipe ve {label} hazir. Kamera acilmadi.", flush=True)
        elif args.replay:
            replay(worker, glove_model, args.device, args.replay, args.output, glove_hash,
                   classifier=args.classifier, comparison=comparison)
        else:
            live(worker, glove_model, args.device, args.camera, glove_hash,
                 classifier=args.classifier, comparison=comparison)


if __name__ == "__main__":
    main()

