"""The hand-pose capture must keep test labels and collection targets intact."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import eldiven_v3_veri_topla as capture


class PoseCaptureTests(unittest.TestCase):
    def test_pose_mode_saves_18_labeled_frames_to_the_test_split(self):
        with tempfile.TemporaryDirectory() as scratch:
            output = Path(scratch)
            camera = Mock()
            frames = (np.full((48, 64, 3), value, dtype=np.uint8) for value in range(18))
            with patch.object(sys, "argv", ["capture", "--pose-test", "--output", str(output)]), \
                    patch.multiple(capture, frame_from=lambda _: next(frames), preview=lambda *args, **kwargs: 13), \
                    patch.multiple(capture.cv2, VideoCapture=lambda *args: camera, namedWindow=Mock(),
                                   destroyAllWindows=Mock(), selectROI=lambda *args: (10, 8, 20, 21)):
                self.assertEqual(capture.main(), 0)
            manifest, = (output / "test_sessions").glob("*/session.json")
            data = json.loads(manifest.read_bytes())
            targets = {case: count for case, _, _, count in capture.POSE_CASES}
            self.assertEqual(data["purpose"], "test")
            self.assertEqual(data["protocol"], capture.POSE_PROTOCOL)
            self.assertEqual(data["counts"], targets)
            self.assertEqual(data["target_counts"], targets)
            self.assertEqual(len(data["records"]), 18)
            for row in data["records"]:
                self.assertEqual(row["class_id"], 0)
                self.assertEqual(row["roi_xywh"], [10, 8, 20, 21])
                self.assertTrue((manifest.parent / row["image"]).is_file())
                label = (manifest.parent / row["label"]).read_text(encoding="ascii")
                self.assertEqual(label, capture.yolo_label(0, (10, 8, 20, 21), 64, 48))
            camera.release.assert_called_once()

    def test_pose_mode_rejects_explicit_training_split(self):
        with patch.object(sys, "argv", ["capture", "--pose-test", "--purpose", "train", "--check-only"]):
            with self.assertRaises(SystemExit) as error:
                capture.main()
        self.assertEqual(error.exception.code, 2)

