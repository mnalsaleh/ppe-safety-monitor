"""Controlled webcam test for the two-class V2 glove pilot."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
from time import monotonic

import cv2

WINDOW = "PPE Safety Monitor | Eldiven V2 testi"
WEIGHTS = (Path.home() / "Documents" / "ppe-safety-monitor" / "outputs" / "glove_pilot_v2"
           / "veri_fg3_w8tj_egitim" / "weights" / "best.pt")
WEIGHTS_SHA256 = "866e243927ef17f0fae9872fc64d86b427cfab39a80f15a7930e84c7ef56a80b"
CLASSES = {0: "gloves", 1: "no_gloves"}
THRESHOLDS = (0.05, 0.25)
CONDITIONS = (
    ("eldivenli", "Eldivenli tek elini kameraya goster", "gloves"),
    ("ciplak", "Ayni eli eldivensiz goster", "no_gloves"),
    ("kadraj_disi", "Iki elini de goruntu disinda tut", None),
)


class Cancelled(Exception):
    pass


def frame_from(camera):
    ok, pixels = camera.read()
    if not ok:
        raise RuntimeError("Kameradan kare okunamadi")
    return pixels


def preview(pixels, message, reference=None, *, window=WINDOW):
    image = pixels.copy()
    if reference is not None:
        cv2.rectangle(image, tuple(reference[:2]), tuple(reference[2:]), (0, 220, 115), 2)
    cv2.rectangle(image, (0, 0), (image.shape[1], 34), (22, 29, 34), -1)
    cv2.putText(image, message, (9, 23), cv2.FONT_HERSHEY_SIMPLEX, .51, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imshow(window, image)
    key = cv2.waitKey(1) & 0xff
    if key in (ord("q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
        raise Cancelled()
    return key


def capture_condition(camera, prompt, expected):
    while True:
        pixels = frame_from(camera)
        if preview(pixels, prompt + " | Enter") not in (10, 13):
            continue
        reference = None
        if expected is not None:
            print("Yalniz gorunen elin etrafina kutu ciz. Bosluk: onayla. C: iptal.", flush=True)
            x, y, w, h = map(int, cv2.selectROI(WINDOW, pixels, False, False))
            if w == 0 or h == 0:
                continue
            reference = [x, y, x + w, y + h]
        break
    until = monotonic() + 2
    while monotonic() < until:
        preview(frame_from(camera), "Hazirlik | Konumu sabit tut", reference)
    first = monotonic()
    next_time = 0.0
    frames = []
    while True:
        pixels = frame_from(camera)
        elapsed = monotonic() - first
        if elapsed >= 6:
            break
        if elapsed >= next_time:
            frames.append((round(elapsed, 4), pixels.copy()))
            next_time = (int(elapsed * 5) + 1) / 5
        preview(pixels, f"Olcum {elapsed:.1f}/6 sn | Sabit dur", reference)
    return reference, frames


def iou(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    total = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / total if total > 0 else 0.0


def score(boxes, reference, expected):
    if reference is None:
        return "unexpected_box" if boxes else "clear"
    eligible = [box for box in boxes if iou(box["xyxy"], reference) >= .50]
    if not eligible:
        return "no_match"
    classes = {box["class"] for box in eligible}
    if len(classes) > 1:
        return "ambiguous"
    return "matched" if expected in classes else "wrong_class"


def main():
    from ultralytics import YOLO

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--device", choices=("0", "cpu"), default="0")
    parser.add_argument("--glove-type", choices=("is", "kis"), default="is")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "outputs" / "eldiven_testleri")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.camera < 0:
        parser.error("Kamera numarasi sifir veya pozitif olmali")
    if not args.weights.is_file():
        parser.error(f"V2 model dosyasi bulunamadi: {args.weights}")
    digest = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    if digest != WEIGHTS_SHA256:
        parser.error("Agirlik, denetlenen eldiven V2 dosyasi ile eslesmiyor")
    model = YOLO(str(args.weights))
    if model.names != CLASSES:
        parser.error(f"Beklenmeyen model siniflari: {model.names}")
    if args.check_only:
        print("Hazir: V2; siniflar gloves/no_gloves; kamera acilmadi.")
        return 0

    camera = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not camera.isOpened():
        camera.release()
        camera = cv2.VideoCapture(args.camera, cv2.CAP_MSMF)
    captures = []
    try:
        if not camera.isOpened():
            parser.error(f"Kamera {args.camera} acilamadi. Diger kamera pencerelerini kapat.")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        for label, prompt, expected in CONDITIONS:
            print(prompt, flush=True)
            reference, frames = capture_condition(camera, prompt, expected)
            if not frames or len({image.shape for _, image in frames}) != 1:
                raise RuntimeError("Kare sayisi veya cozunurluk olcume uygun degil")
            captures.append((label, expected, reference, frames))
    except Cancelled:
        print("Test durduruldu.")
        return 1
    finally:
        camera.release()
        cv2.destroyAllWindows()

    result = {"glove_type": args.glove_type, "weights_sha256": digest,
              "match_iou": .50, "thresholds": THRESHOLDS, "conditions": []}
    for label, expected, reference, frames in captures:
        rows = []
        for threshold in THRESHOLDS:
            tested = []
            for timestamp, pixels in frames:
                pred, = model.predict(pixels, conf=threshold, imgsz=640, iou=.70,
                                      device=args.device, quantize=32, verbose=False, save=False)
                boxes = [
                    {"xyxy": xyxy, "confidence": confidence, "class": CLASSES[int(cls)]}
                    for xyxy, confidence, cls in zip(pred.boxes.xyxy.tolist(), pred.boxes.conf.tolist(),
                                                     pred.boxes.cls.tolist(), strict=True)
                ]
                tested.append({"timestamp_s": timestamp, "boxes": boxes, "result": score(boxes, reference, expected)})
            counts = dict(Counter(frame["result"] for frame in tested))
            print(f"{label} | {threshold:.2f} | {len(tested)} kare | {counts}", flush=True)
            rows.append({"threshold": threshold, "counts": counts, "frames": tested})
        h, w = frames[0][1].shape[:2]
        result["conditions"].append({"name": label, "reference_xyxy": reference,
                                     "frame_size_wh": [w, h], "measurements": rows})
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"eldiven_v2_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
    with path.open("x", encoding="utf8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"Sonuc: {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

