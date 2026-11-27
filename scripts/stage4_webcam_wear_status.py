"""Stage 4 webcam pilot: shows PPE association separately from wear verification.

This preview never declares PPE compliance or absence. By default it saves
nothing. With --capture-after it saves one annotated camera frame, then exits.
It never saves video, identity, or an event log. Goggles/alerts are disabled.
"""

from __future__ import annotations

import argparse
import os
import platform
from functools import lru_cache
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from stage4_candidate_gate import preview_candidates
from stage4_decision import Box, Detection, State, evaluate_frame


MODEL_PATH = Path(
    "outputs/core_final_runs/core_v10_final_candidate_20261031_160809_311374/weights/best.pt"
)
NAMES = ("Person", "helmet", "vest")


def model_detections(result, width: int, height: int) -> list[Detection]:
    boxes = result.boxes
    detections: list[Detection] = []
    for xyxy, cls, conf in zip(boxes.xyxy.cpu().tolist(),
                               boxes.cls.cpu().tolist(),
                               boxes.conf.cpu().tolist(), strict=True):
        kind = NAMES[int(cls)]
        x1, y1, x2, y2 = xyxy
        # A box reduced to zero area by clipping cannot be evaluated.
        x1, y1 = max(0.0, min(float(x1), width)), max(0.0, min(float(y1), height))
        x2, y2 = max(0.0, min(float(x2), width)), max(0.0, min(float(y2), height))
        if x1 < x2 and y1 < y2:
            detections.append(Detection(kind, Box(x1, y1, x2, y2), float(conf)))
    return detections


@lru_cache(maxsize=4)
def ui_font(size):
    for name in (Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/segoeui.ttf",
                 "DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(str(name), size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def draw(frame, roi: Box, detections: list[Detection], *, countdown=None):
    height, width = frame.shape[:2]
    decisions = sorted(evaluate_frame(width, height, roi, detections),
                       key=lambda row: (detections[row.person_detection_index].box.center[0],
                                        row.person_detection_index))
    claimed = {index for row in decisions for index in row.matched_gear_detection_index.values()
               if index is not None}
    font, small = ui_font(17), ui_font(15)
    panel_width = max(width, 560)
    panel = Image.new("RGB", (panel_width, height + 98 + 30 * max(1, len(decisions))), "#17232c")
    panel.paste(Image.fromarray(frame[:, :, ::-1]))
    pen = ImageDraw.Draw(panel)
    pen.rectangle((min(width-1, roi.x1), min(height-1, roi.y1),
                   min(width-1, roi.x2), min(height-1, roi.y2)),
                  outline="#4cdf68", width=2)
    palette = ("#60b6ff", "#f5a4d0", "#f9c866", "#bbabff")
    people = {row.person_detection_index: palette[i % len(palette)] for i, row in enumerate(decisions)}
    for index, det in enumerate(detections):
        box = det.box
        color = people.get(index, "#999999")
        if index in claimed:
            color = "#41e3df" if det.kind == "helmet" else "#ff9c32"
        pen.rectangle((min(width-1, box.x1), min(height-1, box.y1),
                       min(width-1, box.x2), min(height-1, box.y2)),
                      outline=color, width=2)

    occupied = []
    states = {State.SEEN: "Aday eşleşti", State.UNKNOWN: "Belirsiz", State.OUTSIDE: "Alan dışında",
              State.DISABLED: "Kapalı", State.POSSIBLE_MISSING: "Eksik olabilir"}
    pen.text((10, height+4), "Yeşil çerçeve: izleme alanı   ·   Q / Esc: çıkış", font=small)
    note = "Giyilme doğrulanmadı. Gözlük ve uyarılar kapalı."
    if countdown is not None:
        note += f"   ·   PNG: {countdown:.0f} sn"
    pen.text((10, height+28), note, font=small, fill="#ffd389")
    columns = (10, panel_width//3, 2*panel_width//3)
    for x, title in zip(columns, ("Kişi (bu kare)", "Baret", "Yelek"), strict=True):
        pen.text((x, height+62), title, font=font, fill="#c1d8e2")
    for i, row in enumerate(decisions):
        index = row.person_detection_index
        box = detections[index].box
        tag = f"P{index}"
        color = people[index]
        badge_width = int(pen.textlength(tag, font=small)) + 12
        badge_height = 23
        # Anchor each tag to its person's box; move down if another tag is there.
        left = max(0, min(round(box.x1), width-badge_width))
        right = max(0, min(round(box.x2)-badge_width, width-badge_width))
        y0 = max(0, min(round(box.y1), height-badge_height))
        def slots():
            for y in range(y0, min(height-badge_height, max(y0, round(box.y2)-badge_height))+1,
                           badge_height+2):
                for x in (left, right):
                    yield x, y, x+badge_width, y+badge_height
        for badge in slots():
            x, y, x2, y2 = badge
            if all(x2 < a or b < x or y2 < c or d < y for a, c, b, d in occupied):
                pen.rectangle(badge, fill=color)
                pen.text((x+5, y+1), tag, font=small, fill="#101920")
                occupied.append(badge)
                break
        top = height + 91 + 30*i
        pen.line((0, top-2, panel_width-1, top-2), fill="#344550")
        pen.text((columns[0], top), f"{tag}  ({detections[index].confidence:.2f})", font=font, fill=color)
        for x, kind in zip(columns[1:], ("helmet", "vest"), strict=True):
            match = row.matched_gear_detection_index[kind]
            label = states[row.state[kind]]
            if match is not None:
                label += f"  {detections[match].confidence:.2f}"
            pen.text((x, top), label, font=font)
    if not decisions:
        pen.text((10, height+91), "Kişi algılanmadı", font=font)
    return np.ascontiguousarray(np.asarray(panel)[:, :, ::-1])


def main() -> None:
    import cv2
    from ultralytics import YOLO

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--conf", type=float, default=.35,
                        help="Provisional display threshold; not a safety decision")
    parser.add_argument("--person-conf", type=float, default=.50,
                        help="Preview-only Person threshold; provisional, not calibrated")
    parser.add_argument("--capture-after", type=float, default=None, metavar="SECONDS",
                        help="Save one annotated PNG this many seconds after ROI selection, then exit")
    parser.add_argument("--capture-dir", type=Path,
                        default=Path("outputs/stage4_preview_checks"),
                        help="Folder for the optional PNG")
    parser.add_argument("--device", default=None)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(f"Model bulunamadi: {args.model}")
    if not 0 < args.conf < 1:
        parser.error("--conf 0 ile 1 arasinda olmali")
    if not args.conf <= args.person_conf < 1:
        parser.error("--person-conf, --conf degerinden kucuk veya 1 ve uzeri olamaz")
    if args.capture_after is not None and not 0 < args.capture_after < 3600:
        parser.error("--capture-after 0 ile 3600 saniye arasinda olmali")
    model = YOLO(str(args.model.resolve()))
    if len(model.names) != 3 or tuple(model.names[i] for i in range(3)) != NAMES:
        parser.error(f"Beklenen siniflar {NAMES}; bulunan: {model.names}")
    if args.check_only:
        print(f"Ready: {args.model.resolve()} | classes: {NAMES} | "
              f"person preview threshold: {args.person_conf:.2f} | "
              f"auto capture: {args.capture_after if args.capture_after is not None else 'off'} | "
              "no camera opened")
        return

    import torch
    device = args.device or ("0" if torch.cuda.is_available() else "cpu")
    backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
    camera = cv2.VideoCapture(args.camera, backend)
    if not camera.isOpened():
        parser.error(f"Kamera {args.camera} acilamadi; --camera 1 deneyin")
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    try:
        okay, first = camera.read()
        if not okay:
            raise RuntimeError("Kamera ilk kareyi vermedi")
        height, width = first.shape[:2]
        print("Ilk karede yesil izleme alani icin bir dikdortgen cizin; ENTER ile secin.")
        print("Secimi iptal ederseniz tum goruntu alan olur. Canli pencerede Q veya ESC cikis.")
        selected = cv2.selectROI("Select ROI - ENTER accept / C cancel", first,
                                 showCrosshair=True, fromCenter=False)
        cv2.destroyWindow("Select ROI - ENTER accept / C cancel")
        sx, sy, sw, sh = (int(v) for v in selected)
        if sw < 2 or sh < 2:
            sx, sy, sw, sh = 0, 0, width, height
        # Keep the area valid if the camera resolution changes while running.
        rel = (sx / width, sy / height, (sx + sw) / width, (sy + sh) / height)
        print(f"Pilot aday gosterimi: Person >= {args.person_conf:.2f}; karar/uyari yok.")
        if args.capture_after is not None:
            print(f"ROI seciminden {args.capture_after:g} saniye sonra tek isaretli "
                  f"kamera karesi {args.capture_dir} klasorune PNG olarak kaydedilir; "
                  "ardindan pencere kapanir. Video kaydi yok.")
        else:
            print("Goruntu/video kaydi yok. Q veya ESC ile cikin.")
        start = time.monotonic()  # ROI selection time does not count.
        captured = False
        while True:
            okay, frame = camera.read()
            if not okay:
                print("Kamera kare vermeyi durdurdu; kapanıyor.")
                break
            h, w = frame.shape[:2]
            roi = Box(rel[0] * w, rel[1] * h, rel[2] * w, rel[3] * h)
            result = model.predict(frame, device=device, imgsz=640,
                                   conf=args.conf, verbose=False)[0]
            raw = model_detections(result, w, h)
            remaining = (max(0.0, args.capture_after - (time.monotonic() - start))
                         if args.capture_after is not None else None)
            preview = draw(frame, roi, preview_candidates(raw, person_confidence=args.person_conf),
                           countdown=remaining)
            cv2.imshow("PPE Stage 4 association preview", preview)
            if args.capture_after is not None and time.monotonic() - start >= args.capture_after:
                args.capture_dir.mkdir(parents=True, exist_ok=True)
                name = datetime.now().strftime("stage4_preview_%Y%m%d_%H%M%S_%f.png")
                path = args.capture_dir / name
                if not cv2.imwrite(str(path), preview):
                    raise RuntimeError(f"PNG yazilamadi: {path}")
                captured = True
                print(f"Saved one annotated camera frame: {path.resolve()}")
                break
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
        if args.capture_after is not None and not captured:
            print("Capture time was not reached; no PNG saved.")
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
