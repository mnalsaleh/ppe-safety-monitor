"""Capture controlled glove data with manual labels in the V2 class order."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path

import cv2

from kamera_eldiven_v2 import Cancelled, frame_from, preview


WINDOW = "PPE Safety Monitor | Eldiven veri toplama"
OUTPUT = Path(__file__).resolve().parents[1] / "outputs" / "eldiven_v3_veri"
CLASS_NAMES = ("gloves", "no_gloves")
CASES = (
    ("eldivenli", "Is eldivenli tek el", 0, 12),
    ("ciplak", "Ayni el, eldivensiz", 1, 8),
    ("arka_plan", "Eller goruntu disinda", None, 8),
)
POSE_PROTOCOL = "eldiven_pozlari_v1"
POSE_CASES = (
    ("acik_avuc_60cm", "Acik avuc kameraya | Yaklasik 60 cm", 0, 3),
    ("acik_avuc_100cm", "Acik avuc kameraya | Yaklasik 100 cm", 0, 3),
    ("egik_avuc_60cm", "Avuc yana egik | Yaklasik 60 cm", 0, 3),
    ("egik_avuc_100cm", "Avuc yana egik | Yaklasik 100 cm", 0, 3),
    ("el_sirti_60cm", "El sirti kameraya | Yaklasik 60 cm", 0, 3),
    ("el_sirti_100cm", "El sirti kameraya | Yaklasik 100 cm", 0, 3),
)


def yolo_label(class_id, rect, width, height):
    if class_id is None:
        return ""
    x, y, w, h = rect
    if not (0 <= x < x + w <= width and 0 <= y < y + h <= height):
        raise ValueError("El kutusu goruntu sinirlari icinde olmali")
    box = ((x + w / 2) / width, (y + h / 2) / height, w / width, h / height)
    return f"{class_id} " + " ".join(f"{v:.8f}" for v in box) + "\n"


class Session:
    def __init__(self, output, purpose, scene, glove_type, *, pose_test=False):
        stamp = datetime.now().astimezone()
        self.folder = output / f"{purpose}_sessions" / stamp.strftime("%Y%m%d_%H%M%S_%f")
        self.folder.mkdir(parents=True, exist_ok=False)
        (self.folder / "images").mkdir()
        (self.folder / "labels").mkdir()
        self.data = {
            "started_at": stamp.isoformat(timespec="seconds"),
            "purpose": purpose,
            "scene": scene,
            "glove_type": glove_type,
            "names": list(CLASS_NAMES),
            "status": "in_progress",
            "records": [],
        }
        if pose_test:
            self.data["protocol"] = POSE_PROTOCOL
            self.data["target_counts"] = {case: target for case, _, _, target in POSE_CASES}
        self.digests = set()
        self.write_manifest()

    def write_manifest(self):
        temp = self.folder / "session.tmp"
        temp.write_text(json.dumps(self.data, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
        temp.replace(self.folder / "session.json")

    def save(self, pixels, rect, class_id, case, index):
        height, width = pixels.shape[:2]
        label = yolo_label(class_id, rect, width, height)
        ok, image = cv2.imencode(".png", pixels)
        if not ok:
            raise RuntimeError("Kamera karesi PNG olarak yazilamadi")
        encoded = image.tobytes()
        checksum = hashlib.sha256(encoded).hexdigest()
        if checksum in self.digests:
            return False
        stem = f"{self.folder.name}_{case}_{index:02d}"
        photo = self.folder / "images" / f"{stem}.png"
        annotation = self.folder / "labels" / f"{stem}.txt"
        with photo.open("xb") as target:
            target.write(encoded)
        with annotation.open("x", encoding="ascii") as target:
            target.write(label)
        self.data["records"].append({
            "image": photo.relative_to(self.folder).as_posix(),
            "label": annotation.relative_to(self.folder).as_posix(),
            "case": case, "class_id": class_id, "roi_xywh": rect,
            "width": width, "height": height, "sha256": checksum,
        })
        self.write_manifest()
        self.digests.add(checksum)
        return True

    def finish(self, status):
        self.data["status"] = status
        self.data["counts"] = dict(Counter(row["case"] for row in self.data["records"]))
        self.write_manifest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--purpose", choices=("train", "test"))
    parser.add_argument("--scene", help="Kamera ve arka plan konumunun kisa adi")
    parser.add_argument("--pose-test", action="store_true", help="Uc eldivenli poz, iki mesafe, toplam 18 test karesi")
    parser.add_argument("--glove-type", choices=("is", "kis"), default="is")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    purpose = args.purpose or ("test" if args.pose_test else "train")
    scene = args.scene if args.scene is not None else ("eldiven_pozlari" if args.pose_test else "oda_masa")
    cases = POSE_CASES if args.pose_test else CASES
    if args.camera < 0 or not scene.strip():
        parser.error("Kamera numarasi sifir veya pozitif ve sahne adi dolu olmali")
    if args.pose_test and purpose != "test":
        parser.error("Poz incelemesi --purpose test ile kaydedilir")
    if args.check_only:
        summary = "6 kosul, kosul basina 3 kare (18)" if args.pose_test else "Eldivenli 12, ciplak 8, arka plan 8"
        print(f"Hazir | {summary} | Kamera acilmadi")
        return 0

    camera = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not camera.isOpened():
        camera.release()
        camera = cv2.VideoCapture(args.camera, cv2.CAP_MSMF)
    session = None
    status = "interrupted"
    try:
        if not camera.isOpened():
            parser.error(f"Kamera {args.camera} acilamadi. Acik kamera pencerelerini kapat.")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        session = Session(args.output, purpose, scene.strip(), args.glove_type, pose_test=args.pose_test)
        print(f"Oturum: {session.folder}", flush=True)
        print("Yuzun kadraj disinda kalsin. Kareler Enter ile, birer birer kaydedilir.", flush=True)
        if args.pose_test:
            print("Tek eldivenli el. Pozu ve mesafeyi koru, her karede elin kadrajdaki yerini biraz degistir.", flush=True)
        else:
            print("Kareler arasinda elin acisini, uzakligini veya kadrajdaki yerini degistir.", flush=True)
        for case, prompt, class_id, target in cases:
            print(f"{prompt} | {target} kare", flush=True)
            count = 0
            while count < target:
                pixels = frame_from(camera)
                key = preview(pixels, f"{prompt} | {count}/{target} | Enter", window=WINDOW)
                if key not in (10, 13):
                    continue
                rect = None
                if class_id is not None:
                    x, y, w, h = map(int, cv2.selectROI(WINDOW, pixels, False, False))
                    if w == 0 or h == 0:
                        continue
                    rect = [x, y, w, h]
                if session.save(pixels, rect, class_id, case, count + 1):
                    count += 1
                    print(f"Kaydedildi | {case} | {count}/{target}", flush=True)
                else:
                    print("Ayni kare atlandi. Konumu degistirip yeniden dene.", flush=True)
        status = "complete"
    except (Cancelled, KeyboardInterrupt):
        print("Oturum erken kapatildi. Kaydedilen kareler saklandi.")
    finally:
        camera.release()
        cv2.destroyAllWindows()
        if session:
            session.finish(status)
    if session:
        print(f"Sonuc: {session.folder}", flush=True)
    return 0 if status == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())

