"""CPU MediaPipe worker for the V4 glove pilot. Frames travel only over stdin."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from kamera_eldiven_nokta import MAX_PIXELS, FRAME_HEADER, MEDIA_RUN

sys.path.insert(0, str(MEDIA_RUN))
from el_noktalari import (
    MAX_HANDS, MIN_DETECTION_CONFIDENCE, cv2, landmark_roi, mp, np, read, sha,
)


def send(message: dict) -> None:
    print(json.dumps(message, allow_nan=False), flush=True)


def main() -> None:
    reference = read(MEDIA_RUN / "son_oturum" / "el_noktalari.json")
    package = Path(mp.__file__).parent
    if (mp.__version__ != reference["mediapipe_version"]
            or len(reference["tflite_sha256"]) != 2
            or any(sha(package / name) != value for name, value in reference["tflite_sha256"].items())):
        raise RuntimeError("MediaPipe modeli kayitli testteki surumle eslesmiyor")

    with mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=MAX_HANDS,
                                  model_complexity=1, min_detection_confidence=MIN_DETECTION_CONFIDENCE) as hands:
        send({"ready": True, "mediapipe_version": mp.__version__,
              "tflite_sha256": reference["tflite_sha256"]})
        source = sys.stdin.buffer
        while header := source.read(FRAME_HEADER.size):
            width, height = FRAME_HEADER.unpack(header)
            pixels = width * height
            if not 0 < pixels <= MAX_PIXELS:
                raise ValueError("Kare cozunurlugu sinir disinda")
            payload = source.read(pixels * 3)
            if len(payload) != pixels * 3:
                raise EOFError("Kamera karesi eksik geldi")
            frame = np.frombuffer(payload, dtype=np.uint8).reshape(height, width, 3)
            result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            proposals = []
            for hand in result.multi_hand_landmarks or ():
                points = [(float(point.x), float(point.y)) for point in hand.landmark]
                roi = landmark_roi(points, width, height)
                if roi is not None:
                    proposals.append({"xyxy": roi, "points": points})
            send({"hands": proposals})


if __name__ == "__main__":
    main()

