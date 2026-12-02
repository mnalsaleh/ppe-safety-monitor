"""Run the pinned MediaPipe Hands detector on the existing replay protocols."""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

MIN_DETECTION_CONFIDENCE = .50
MAX_HANDS = 2
FINGERTIPS = (4, 8, 12, 16, 20)
ROI_PADDING = .12


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_bytes())


def inside(point: tuple[float, float]) -> bool:
    return all(0.0 <= value <= 1.0 for value in point)


def landmark_roi(points, width, height):
    if (len(points) != 21 or any(not math.isfinite(n) for point in points for n in point)
            or not inside(points[0]) or sum(inside(points[i]) for i in FINGERTIPS) < 3):
        return None
    xs, ys = zip(*points, strict=True)
    left, right = min(xs), max(xs)
    top, bottom = min(ys), max(ys)
    delta_x = (right - left) * ROI_PADDING
    delta_y = (bottom - top) * ROI_PADDING
    roi = [max(0, left - delta_x) * width, max(0, top - delta_y) * height,
           min(1, right + delta_x) * width, min(1, bottom + delta_y) * height]
    return roi if roi[0] < roi[2] and roi[1] < roi[3] else None


def process(root: Path, protocol: Path, output: Path) -> None:
    plan = read(protocol)
    session = root / plan["session"]
    manifest = session / "session.json"
    assert sha(manifest) == plan["manifest_sha256"]
    images = {row["image"]:row["sha256"] for row in read(manifest)["records"]}
    results = []
    with mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=MAX_HANDS,
                                  model_complexity=1, min_detection_confidence=MIN_DETECTION_CONFIDENCE) as detector:
        for row in plan["records"]:
            path = session / row["image"]
            assert sha(path) == images[row["image"]]
            frame = cv2.imdecode(np.frombuffer(path.read_bytes(),dtype=np.uint8),cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(f"Kare okunamadi: {path}")
            height, width = frame.shape[:2]
            inference = detector.process(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
            proposals = []
            for hand in inference.multi_hand_landmarks or ():
                points = [(float(p.x),float(p.y)) for p in hand.landmark]
                roi = landmark_roi(points,width,height)
                safe_points = [[value if math.isfinite(value) else None for value in point] for point in points]
                proposals.append({"landmarks_xy":safe_points,"xyxy":roi})
            results.append({"image":row["image"],"proposals":proposals})

    package = Path(mp.__file__).parent
    models = {model.relative_to(package).as_posix():sha(model) for model in
              sorted((package / "modules").glob("*/*full.tflite"))
              if "hand_landmark" in model.name or "palm_detection" in model.name}
    assert len(models) == 2
    with output.open("x", encoding="utf8") as f:
        json.dump({"session":plan["session"],"protocol_sha256":sha(protocol),
                   "manifest_sha256":plan["manifest_sha256"],"mediapipe_version":mp.__version__,
                   "tflite_sha256":models,"min_detection_confidence":MIN_DETECTION_CONFIDENCE,
                   "model_complexity":1,"max_hands":MAX_HANDS,"roi_padding":ROI_PADDING,
                   "visibility_rule":"wrist and at least three fingertips inside the frame",
                   "static_image_mode":True,"records":results},f,indent=2,allow_nan=False)
    print(plan["session"],"frames",len(results),
          "accepted hand boxes",sum(item["xyxy"] is not None for row in results for item in row["proposals"]))


def main() -> None:
    root, protocol, output = map(Path, sys.argv[1:])
    assert mp.__version__ == "0.10.21"
    process(root,protocol,output)


if __name__ == "__main__":
    main()

