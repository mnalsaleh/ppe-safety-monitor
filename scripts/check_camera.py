"""Seçilen kameradan görüntü alma ve güvenli kapatma testi."""

import argparse

import cv2


def main() -> int:
    parser = argparse.ArgumentParser(description="Kamera bağlantı testi")
    parser.add_argument("--camera", type=int, default=0, help="Kamera numarası")
    args = parser.parse_args()

    camera = cv2.VideoCapture(args.camera)

    try:
        if not camera.isOpened():
            print(f"HATA: {args.camera} numaralı kamera açılamadı.")
            return 1

        print(f"Kamera numarası: {args.camera}")
        print(f"Kamera arka ucu: {camera.getBackendName()}")
        print("Görüntü penceresine tıkla. Çıkmak için Q veya Esc tuşuna bas.")

        first_frame = True

        while True:
            success, frame = camera.read()

            if not success or frame is None:
                print("HATA: Kameradan görüntü alınamadı.")
                return 1

            if first_frame:
                height, width = frame.shape[:2]
                print(f"Alınan görüntü boyutu: {width} x {height}")
                first_frame = False

            cv2.imshow("PPE Safety Monitor - Kamera Testi", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("Kamera bağlantısı kapatıldı.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())