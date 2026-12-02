"""Show and review PPE candidates from a webcam or recorded video."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
from contextlib import ExitStack
from math import isfinite
import os
import platform
import sqlite3
from functools import lru_cache, partial
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from stage4_candidate_gate import preview_candidates
from stage4_alerts import EQUIPMENT_LABELS, MAX_FRAME_GAP, TimedAlerts, event_history, store_events
from stage4_decision import GEAR, GOGGLES, Box, Detection, State, evaluate_frame
from stage4_glove_gate import GloveState, HandDecision


MODEL_PATH = Path(
    "outputs/core_final_runs/core_v10_final_candidate_20261031_160809_311374/weights/best.pt"
)
NAMES = ("Person", "helmet", "vest")
GOGGLES_MODEL_NAMES = {0: "protective_eyewear_worn"}
GLOVE_LABELS = {
    GloveState.GLOVED: ("Eldivenli", "eldivenli", "#5ad45a"),
    GloveState.BARE: ("Çıplak el", "çıplak", "#ffc369"),
    GloveState.UNCERTAIN: ("Belirsiz", "belirsiz", "#b7c2cb"),
}


def model_detections(result, width: int, height: int, *, names=NAMES) -> list[Detection]:
    boxes = result.boxes
    detections: list[Detection] = []
    for xyxy, cls, conf in zip(boxes.xyxy.cpu().tolist(),
                               boxes.cls.cpu().tolist(),
                               boxes.conf.cpu().tolist(), strict=True):
        kind = names[int(cls)]
        x1, y1, x2, y2 = xyxy
        # A box reduced to zero area by clipping cannot be evaluated.
        x1, y1 = max(0.0, min(float(x1), width)), max(0.0, min(float(y1), height))
        x2, y2 = max(0.0, min(float(x2), width)), max(0.0, min(float(y2), height))
        if x1 < x2 and y1 < y2:
            detections.append(Detection(kind, Box(x1, y1, x2, y2), float(conf)))
    return detections


def preview_gloves(frame, roi: Box, device: str, *, worker, classifier) -> list[HandDecision]:
    """Classify hands that MediaPipe finds in the current monitoring area."""
    from kamera_eldiven_nokta import classify_regions

    hands = [hand for hand in worker.predict(frame) if roi.contains(Box(*hand["xyxy"]).center)]
    _, decisions = classify_regions(frame, hands, classifier, device)
    return decisions


def glove_text(hands: Sequence[HandDecision]) -> str:
    counts = Counter(hand.state for hand in hands)
    if not counts or set(counts) == {GloveState.UNCERTAIN}:
        return GLOVE_LABELS[GloveState.UNCERTAIN][0]
    if len(hands) == 1:
        return GLOVE_LABELS[hands[0].state][0]
    return " · ".join(f"{counts[state]} {short}" for state, (_, short, _) in GLOVE_LABELS.items()
                      if counts[state])


@lru_cache(maxsize=4)
def ui_font(size):
    for name in (Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/segoeui.ttf",
                 "DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(str(name), size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def draw(frame, roi: Box, detections: list[Detection], *, countdown=None,
         enabled=GEAR, decisions=None, advisory: str | None = None,
         glove_hands: Sequence[HandDecision] | None = None):
    height, width = frame.shape[:2]
    if decisions is None:
        decisions = evaluate_frame(width, height, roi, detections, enabled=enabled)
    decisions = sorted(decisions, key=lambda row: (
        detections[row.person_detection_index].box.center[0], row.person_detection_index))
    claimed = {index for row in decisions for index in row.matched_gear_detection_index.values()
               if index is not None}
    font, small = ui_font(17), ui_font(15)
    goggles_enabled = GOGGLES in enabled
    kinds = (*GEAR, GOGGLES) if goggles_enabled else GEAR
    titles = ("Kişi (bu kare)", *(EQUIPMENT_LABELS[kind] for kind in kinds))
    panel_width = max(width, 740 if goggles_enabled else 560)
    table_bottom = height + 98 + 30 * max(1, len(decisions))
    panel_height = table_bottom + (38 if glove_hands is not None else 0)
    panel = Image.new("RGB", (panel_width, panel_height), "#17232c")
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
            color = {"helmet": "#41e3df", "vest": "#ff9c32", GOGGLES: "#bd9cff"}[det.kind]
        pen.rectangle((min(width-1, box.x1), min(height-1, box.y1),
                       min(width-1, box.x2), min(height-1, box.y2)),
                      outline=color, width=2)
    for hand in glove_hands or ():
        x1, y1, x2, y2 = hand.xyxy
        pen.rectangle((x1, y1, min(width-1, x2), min(height-1, y2)),
                      outline=GLOVE_LABELS[hand.state][2], width=2)
    occupied = []
    states = {State.SEEN: "Aday eşleşti", State.UNKNOWN: "Belirsiz", State.OUTSIDE: "Alan dışında",
              State.DISABLED: "Kapalı", State.POSSIBLE_MISSING: "Eksik olabilir"}
    pen.text((10, height+4), "Yeşil çerçeve: izleme alanı   ·   Q / Esc: çıkış", font=small)
    note = advisory or ("Giyilme doğrulanmadı. Gözlük aday gösterimi. Uyarılar kapalı."
                        if goggles_enabled else "Giyilme doğrulanmadı. Gözlük ve uyarılar kapalı.")
    if countdown is not None:
        note += f"   ·   PNG: {countdown:.0f} sn"
    pen.text((10, height+28), note, font=small, fill="#ffd389")
    columns = (10, *(i * panel_width // len(titles) for i in range(1, len(titles))))
    for x, title in zip(columns, titles, strict=True):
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
        for x, kind in zip(columns[1:], kinds, strict=True):
            match = row.matched_gear_detection_index[kind]
            label = states[row.state[kind]]
            if match is not None:
                label += f"  {detections[match].confidence:.2f}"
            pen.text((x, top), label, font=font)
    if not decisions:
        pen.text((10, height+91), "Kişi algılanmadı", font=font)
    if glove_hands is not None:
        pen.line((0, table_bottom, panel_width-1, table_bottom), fill="#344550")
        pen.text((10, table_bottom+8), "Eldiven (pilot) · İzleme alanı", font=font, fill="#c1d8e2")
        pen.text((panel_width // 2, table_bottom+8), glove_text(glove_hands), font=font)
    return np.ascontiguousarray(np.asarray(panel)[:, :, ::-1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, default=0)
    source.add_argument("--video", type=Path, help="Kayıtlı video dosyası")
    parser.add_argument("--headless", action="store_true",
                        help="Videoyu pencere açmadan işle ve aday eşleşmelerini say")
    parser.add_argument("--goggles-model", type=Path, help="V6 koruyucu gözlük ağırlığı")
    parser.add_argument("--goggles-conf", type=float, default=.25)
    parser.add_argument("--glove-preview", action="store_true",
                        help="İzleme alanındaki eller için eldiven pilotunu aç")
    parser.add_argument("--equipment", nargs="+", choices=(*GEAR, GOGGLES),
                        help="İzleme alanında denetlenecek ekipmanlar")
    parser.add_argument("--alert-after", type=float, metavar="SECONDS",
                        help="Operatör görünürlüğü onayladığında olası eksiklik uyarısını aç")
    parser.add_argument("--event-db", type=Path, default=Path("outputs/ppe_events.sqlite3"))
    parser.add_argument("--history", action="store_true", help="Son 20 yerel olayı göster")
    parser.add_argument("--video-visible", action="store_true",
                        help="Başsız kontrollü video testinde görünürlüğü önceden onayla")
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
    if args.history:
        try:
            history = event_history(args.event_db)
        except (OSError, sqlite3.Error) as exc:
            parser.error(f"Olay gecmisi okunamadi: {exc}")
        if not history:
            print("Kaydedilmis olay yok.")
        for recorded_at, source_name, area, kind, elapsed in history:
            print(f"{recorded_at} | {EQUIPMENT_LABELS.get(kind, kind)} | "
                  f"{source_name} | ROI {area} | {elapsed:.2f} sn")
        return
    if args.alert_after is not None and not 0 < args.alert_after <= 120:
        parser.error("--alert-after 0 ile 120 saniye arasinda olmali")
    if args.video_visible and (not args.headless or args.alert_after is None):
        parser.error("--video-visible, --headless ve --alert-after ile kullanilir")
    if not args.model.is_file():
        parser.error(f"Model bulunamadi: {args.model}")
    if args.goggles_model is not None and not args.goggles_model.is_file():
        parser.error(f"Gozluk modeli bulunamadi: {args.goggles_model}")
    if not 0 < args.goggles_conf < 1:
        parser.error("--goggles-conf 0 ile 1 arasinda olmali")
    if args.video is not None and not args.video.is_file():
        parser.error(f"Video bulunamadi: {args.video}")
    if args.camera < 0:
        parser.error("Kamera numarasi negatif olamaz")
    if args.headless and (args.video is None or args.capture_after is not None):
        parser.error("--headless kayitli video gerektirir ve --capture-after ile kullanilamaz")
    if not 0 < args.conf < 1:
        parser.error("--conf 0 ile 1 arasinda olmali")
    if not args.conf <= args.person_conf < 1:
        parser.error("--person-conf, --conf degerinden kucuk veya 1 ve uzeri olamaz")
    if args.capture_after is not None and not 0 < args.capture_after < 3600:
        parser.error("--capture-after 0 ile 3600 saniye arasinda olmali")
    supported = (*GEAR, GOGGLES) if args.goggles_model is not None else GEAR
    enabled = tuple(dict.fromkeys(args.equipment)) if args.equipment else supported
    if GOGGLES in enabled and args.goggles_model is None:
        parser.error("Gozluk denetimi icin --goggles-model gerekli")

    import cv2
    from ultralytics import YOLO

    model = YOLO(str(args.model.resolve()))
    if len(model.names) != 3 or tuple(model.names[i] for i in range(3)) != NAMES:
        parser.error(f"Beklenen siniflar {NAMES}; bulunan: {model.names}")
    goggles = None
    if GOGGLES in enabled:
        goggles = YOLO(str(args.goggles_model.resolve()))
        if goggles.names != GOGGLES_MODEL_NAMES:
            parser.error(f"Beklenen gozluk sinifi {GOGGLES_MODEL_NAMES}; bulunan: {goggles.names}")
    if args.check_only:
        print(f"Ready: {args.model.resolve()} | classes: {NAMES} | "
              f"person preview threshold: {args.person_conf:.2f} | "
              f"auto capture: {args.capture_after if args.capture_after is not None else 'off'} | "
              "no camera opened")
        if goggles is not None:
            print(f"Goggles ready: {args.goggles_model.resolve()} | threshold: {args.goggles_conf:.2f}")

    with ExitStack() as resources:
        find_gloves = None
        if args.glove_preview:
            from kamera_eldiven_nokta import (
                CLASSES, CLASSIFIER_RUN, HandWorker, classifier_crop, load_checkpoint,
            )

            try:
                classifier, checksum = load_checkpoint(
                    CLASSIFIER_RUN, "siniflandirici.json", "weights_sha256", CLASSES)
                classifier_crop()
                worker = resources.enter_context(HandWorker())
            except (OSError, ValueError, RuntimeError) as exc:
                parser.error(f"Eldiven pilotu baslatilamadi: {exc}")
            find_gloves = partial(preview_gloves, worker=worker, classifier=classifier)
            print(f"Eldiven pilotu hazir | MediaPipe {worker.metadata['mediapipe_version']} | "
                  f"Siniflandirici SHA-256: {checksum}", flush=True)
        if not args.check_only:
            run_preview(args, parser, enabled, model, goggles, find_gloves=find_gloves)


def run_preview(args, parser, enabled, model, goggles, *, find_gloves):
    import cv2

    import torch
    device = args.device or ("0" if torch.cuda.is_available() else "cpu")
    backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
    cf = str(args.video.resolve()) if args.video is not None else args.camera
    stream = cv2.VideoCapture(cf, cv2.CAP_ANY if args.video is not None else backend)
    if not stream.isOpened():
        stream.release()
        parser.error(f"Goruntu kaynagi acilamadi: {cf}")
    if args.video is None:
        stream.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        stream.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    try:
        okay, first = stream.read()
        if not okay:
            parser.error(f"Goruntu kaynaginin ilk karesi okunamadi: {cf}")
        height, width = first.shape[:2]
        if args.headless:
            selected = 0, 0, width, height
        else:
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
        timer = TimedAlerts(args.alert_after) if args.alert_after is not None else None
        rate = stream.get(cv2.CAP_PROP_FPS) if timer is not None and args.video is not None else None
        if rate is not None and (not isfinite(rate) or rate <= 0):
            parser.error("Sure olcumu icin videonun FPS degeri okunabilmeli")
        print(f"Pilot aday gosterimi: Person >= {args.person_conf:.2f}.")
        if find_gloves is not None and not args.headless:
            print("Eldiven pilotu: izleme alanindaki gorunen eller. "
                  "E: bu karenin eldiven durumunu terminale yaz.", flush=True)
        if timer is not None and not args.headless:
            print("ROI icinde tek kisi ve ilgili vucut bolgeleri gorunurken V ile onay verin. "
                  "Gorunurluk degisirse V ile durdurun.")
        if args.capture_after is not None:
            print(f"ROI seciminden {args.capture_after:g} saniye sonra tek isaretli "
                  f"kamera karesi {args.capture_dir} klasorune PNG olarak kaydedilir; "
                  "ardindan pencere kapanir. Video kaydi yok.")
        elif not args.headless:
            print("Goruntu/video kaydi yok. Q veya ESC ile cikin.")
        start = time.monotonic()  # ROI selection time does not count.
        captured = False
        frames = 0
        matching_frames = dict.fromkeys(enabled, 0)
        glove_frames = Counter()
        approval = False
        source_name = "video" if args.video is not None else "kamera"
        normalized_roi = Box(*rel)
        frame = first
        okay = True
        if args.video is None:
            okay, frame = stream.read()
        while okay:
            h, w = frame.shape[:2]
            roi = Box(rel[0] * w, rel[1] * h, rel[2] * w, rel[3] * h)
            stamp = frames / rate if rate is not None else time.monotonic()
            frames += 1
            result = model.predict(frame, device=device, imgsz=640,
                                   conf=args.conf, verbose=False)[0]
            raw = model_detections(result, w, h)
            if goggles is not None:
                goggles_result = goggles.predict(frame, device=device, imgsz=640,
                                                 conf=args.goggles_conf, iou=.70, verbose=False)[0]
                raw.extend(model_detections(goggles_result, w, h, names=(GOGGLES,)))
            visible = preview_candidates(raw, person_confidence=args.person_conf)
            glove_hands = None
            if find_gloves is not None:
                try:
                    glove_hands = find_gloves(frame, roi, device)
                except (OSError, ValueError, RuntimeError) as exc:
                    parser.error(f"Eldiven pilotu durdu: {exc}")
                glove_status = glove_text(glove_hands)
            rows = None
            advisory = None
            if timer is not None:
                in_roi = [i for i, det in enumerate(visible)
                          if det.kind == "Person" and roi.contains(det.box.center)]
                gap = timer.last_time is not None and stamp - timer.last_time > MAX_FRAME_GAP
                if len(in_roi) != 1 or gap:
                    approval = False
                confirmed = len(in_roi) == 1 and (approval or args.video_visible)
                view = {in_roi[0]: dict.fromkeys(enabled, True)} if confirmed else None
                rows = evaluate_frame(w, h, roi, visible, enabled=enabled, visible_regions=view)
                states = next((row.state for row in rows if row.in_roi), {}) if confirmed else {}
                events = timer.update(stamp, states)
                if events:
                    try:
                        store_events(args.event_db, source_name, normalized_roi, events)
                    except (OSError, sqlite3.Error) as exc:
                        parser.error(f"Olay kaydedilemedi: {exc}")
                    for kind, elapsed in events.items():
                        print(f"Olası eksiklik | {EQUIPMENT_LABELS[kind]} | {elapsed:.2f} sn")
                if timer.active:
                    advisory = "Olası eksiklik · " + ", ".join(
                        EQUIPMENT_LABELS[kind] for kind in enabled if kind in timer.active)
                    advisory += " · V ile durdur"
                elif confirmed:
                    advisory = f"Görünürlük onaylı · V ile durdur · Uyarı süresi {timer.delay:g} sn"
                else:
                    advisory = "Görünürlük onayı bekleniyor · ROI içinde tek kişi · V"
            if args.headless:
                if rows is None:
                    rows = evaluate_frame(w, h, roi, visible, enabled=enabled)
                for kind in enabled:
                    matching_frames[kind] += any(row.state[kind] == State.SEEN for row in rows)
                if glove_hands is not None:
                    glove_frames[glove_status] += 1
                okay, frame = stream.read()
                continue
            remaining = (max(0.0, args.capture_after - (time.monotonic() - start))
                         if args.capture_after is not None else None)
            preview = draw(frame, roi, visible, countdown=remaining, enabled=enabled,
                           decisions=rows, advisory=advisory, glove_hands=glove_hands)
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
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if timer is not None and key in (ord("v"), ord("V")) and len(in_roi) == 1:
                approval = not approval
            if glove_hands is not None and key in (ord("e"), ord("E")):
                print(f"Eldiven | {glove_status} | kare {frames}", flush=True)
            okay, frame = stream.read()
        if args.headless:
            print(f"Islenen kare: {frames}; aday eslesen kareler: {matching_frames}")
            if find_gloves is not None:
                print(f"Eldiven pilotu | kareler: {dict(glove_frames)}")
        elif not okay and args.video is None:
            print("Kamera kare vermeyi durdurdu; kapanıyor.")
        if args.capture_after is not None and not captured:
            print("Capture time was not reached; no PNG saved.")
    finally:
        stream.release()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
