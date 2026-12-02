"""Replay a camera test or preview the hand-localised glove pilot."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import cv2

from kamera_eldiven_v2 import CLASSES, Cancelled, frame_from, iou, preview, score
from stage4_glove_gate import (
    DUPLICATE_HAND_IOU, HAND_MATCH_IOU, Candidate, GloveState,
    HandDecision, evaluate_hands,
)

ROOT = Path(__file__).resolve().parents[1] / "outputs" / "eldiven_v3_veri"
HAND_RUN = ROOT / "pilot_el_bolgesi_20261130_01"
GLOVE_RUN = ROOT / "pilot_v4_20261130_01"
HAND_CONFIDENCE = .25
GLOVE_CONFIDENCE = .25
WINDOW = "PPE Safety Monitor | Eldiven el bolgesi pilotu"
LABELS = {
    GloveState.GLOVED: ("Eldivenli", (90, 212, 90)),
    GloveState.BARE: ("Ciplak el", (0, 165, 245)),
    GloveState.UNCERTAIN: ("Belirsiz", (210, 210, 210)),
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def load_checkpoint(run: Path, manifest: str, hash_field: str, names: dict[int, str]):
    from ultralytics import YOLO

    metadata = read_json(run / manifest)
    weights = run / metadata["weights"]
    checksum = sha(weights)
    if checksum != metadata[hash_field]:
        raise ValueError(f"Model dosyasinin ozeti eslesmedi: {weights}")
    model = YOLO(str(weights))
    if model.names != names:
        raise ValueError(f"Beklenmeyen model siniflari: {model.names}")
    return model, checksum


def predict(model, image, confidence: float, device: str) -> list[Candidate]:
    result, = model.predict(image, conf=confidence, imgsz=640, iou=.70,
                            device=device, quantize=32, verbose=False, save=False)
    return [
        {"xyxy": tuple(rect), "class_name": model.names[int(cls)], "confidence": conf}
        for rect, cls, conf in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(),
                                   result.boxes.conf.tolist(), strict=True)
        if rect[2] > rect[0] and rect[3] > rect[1]
    ]


def state_for_reference(decisions: list[HandDecision], reference):
    states = {d.state for d in decisions if iou(d.xyxy, reference) >= .50}
    if len(states) == 1:
        return states.pop()
    return GloveState.UNCERTAIN


def replay(hand_model, glove_model, hashes, device: str, protocol: Path, output: Path) -> None:
    from PIL import Image

    plan = read_json(protocol)
    if plan["iou_match"] != .50:
        raise ValueError("Test protokolu IoU 0.50 kullanmali")
    session = ROOT / "test_sessions" / plan["session"]
    manifest = session / "session.json"
    if sha(manifest) != plan["manifest_sha256"]:
        raise ValueError("Test oturumu protokol ile eslesmiyor")
    image_hashes = {row["image"]: row["sha256"] for row in read_json(manifest)["records"]}
    for row in plan["records"]:
        if sha(session / row["image"]) != image_hashes[row["image"]]:
            raise ValueError(f"Test karesi degismis: {row['image']}")

    counts = Counter()
    totals = Counter()
    records = []
    for row in plan["records"]:
        case = row["case"]
        groups = [case] + ([row["subset"]] if row.get("subset") else [])
        reference = row["reference_xyxy"]
        with Image.open(session / row["image"]) as image:
            hands = predict(hand_model, image, HAND_CONFIDENCE, device)
            raw = predict(glove_model, image, GLOVE_CONFIDENCE, device)
        decisions = evaluate_hands(hands, raw)
        baseline = score([{"xyxy": b["xyxy"], "class": b["class_name"]} for b in raw],
                         reference, row["expected"])
        any_raw_gloved = any(b["class_name"] == "gloves" for b in raw)
        any_gated_gloved = any(d.state is GloveState.GLOVED for d in decisions)
        if reference is None:
            found_hand = bool(decisions)
            status = None
        else:
            found_hand = any(iou(d.xyxy, reference) >= .50 for d in decisions)
            status = state_for_reference(decisions, reference)
        for group in groups:
            totals[group] += 1
            for metric, applies in (
                ("raw_correct", baseline == "matched"),
                ("raw_ambiguous", baseline == "ambiguous"),
                ("raw_any_gloved", any_raw_gloved),
                ("localised_hand", found_hand),
                ("gated_any_gloved", any_gated_gloved),
                ("gated_correct", status is GloveState.GLOVED and row["expected"] == "gloves"
                 or status is GloveState.BARE and row["expected"] == "no_gloves"),
                ("gated_uncertain", status is GloveState.UNCERTAIN),
            ):
                counts[group, metric] += int(applies)
        records.append({**row, "raw_score": baseline, "raw_boxes": raw, "hand_boxes": hands,
                        "decisions": [asdict(d) for d in decisions], "hand_localised": found_hand,
                        "reference_state": status})

    output.mkdir(parents=True, exist_ok=False)
    with (output / "kare_sonuclari.json").open("x", encoding="utf8") as file:
        json.dump({"session": plan["session"], "protocol_sha256": sha(protocol),
                   "weights_sha256": hashes, "hand_confidence": HAND_CONFIDENCE,
                   "hand_match_iou": HAND_MATCH_IOU, "duplicate_hand_iou": DUPLICATE_HAND_IOU,
                   "decision_sha256": sha(Path(__file__).with_name("stage4_glove_gate.py")),
                   "glove_confidence": GLOVE_CONFIDENCE, "records": records}, file, indent=2)
    with (output / "ozet.csv").open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("case", "metric", "count", "frames"))
        for (group, metric), value in sorted(counts.items()):
            writer.writerow((group, metric, value, totals[group]))
            print(f"{group} | {metric} | {value}/{totals[group]}")


def webcam(hand_model, glove_model, device: str, camera_index: int) -> None:
    camera = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not camera.isOpened():
        camera.release()
        camera = cv2.VideoCapture(camera_index, cv2.CAP_MSMF)
    try:
        if not camera.isOpened():
            raise RuntimeError(f"Kamera {camera_index} acilamadi")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        while True:
            image = frame_from(camera)
            hands = predict(hand_model, image, HAND_CONFIDENCE, device)
            raw = predict(glove_model, image, GLOVE_CONFIDENCE, device) if hands else []
            decisions = evaluate_hands(hands, raw)
            for decision in decisions:
                x1, y1, x2, y2 = map(round, decision.xyxy)
                label, color = LABELS[decision.state]
                cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
                cv2.putText(image, label, (x1, max(50, y1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2, cv2.LINE_AA)
            message = "El gorunurlugu belirsiz" if not decisions else "El bolgesi pilotu"
            preview(image, f"{message} | Q/Esc: cikis", window=WINDOW)
    except (Cancelled, KeyboardInterrupt):
        return
    finally:
        camera.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--protocol", type=Path)
    mode.add_argument("--webcam", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("0", "cpu"), default="0")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()
    if bool(args.protocol) != bool(args.output) or args.camera < 0:
        parser.error("Protokol testi icin --protocol ve --output birlikte ve kamera numarasi >= 0 olmali.")

    hand_model, hand_hash = load_checkpoint(HAND_RUN, "el_modeli.json", "sha256", {0: "hand"})
    glove_model, glove_hash = load_checkpoint(GLOVE_RUN, "egitim_tamamlandi.json", "best_sha256", CLASSES)
    if args.check_only:
        print("El ve V4 modelleri yuklendi. Kamera acilmadi.")
        return
    if args.protocol:
        replay(hand_model, glove_model, {"hand": hand_hash, "V4": glove_hash},
               args.device, args.protocol, args.output)
    else:
        webcam(hand_model, glove_model, args.device, args.camera)


if __name__ == "__main__":
    main()

