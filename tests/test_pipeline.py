"""Unit tests for robot_cv pipeline, NIST CSF controls, and dataset hygiene."""

import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from robot_cv import (
    AuditLogger,
    CameraIntrinsics,
    SafetyZone,
    backproject_depth_roi,
    estimate_grasp_pose,
    evaluate_per_class_metrics,
    preprocess_rgb_frame,
    split_by_scene_id,
    verify_model_checksum,
)
from robot_cv.dataset_hygiene import SampleRecord


class TestRobotCVPipeline(unittest.TestCase):
    def test_preprocess_rgb_frame_shape_and_range(self) -> None:
        bgr = np.full((120, 160, 3), 255, dtype=np.uint8)
        tensor = preprocess_rgb_frame(bgr, target_size=(64, 32))
        self.assertEqual(tensor.shape, (1, 3, 32, 64))
        self.assertEqual(tensor.dtype, np.float32)
        self.assertAlmostEqual(float(tensor.min()), 1.0, places=5)
        self.assertAlmostEqual(float(tensor.max()), 1.0, places=5)

    def test_backproject_depth_roi_geometry(self) -> None:
        depth = np.zeros((100, 100), dtype=np.float32)
        depth[40:60, 40:60] = 0.5  # 0.5m planar patch
        intrinsics = CameraIntrinsics(fx=500.0, fy=500.0, cx=50.0, cy=50.0)
        pts = backproject_depth_roi(depth, (40, 40, 60, 60), intrinsics, max_depth_m=2.0)
        self.assertEqual(pts.shape, (400, 3))
        self.assertAlmostEqual(float(pts[:, 2].mean()), 0.5, places=5)

    def test_estimate_grasp_pose_safety_zone_estop(self) -> None:
        zone = SafetyZone(x_min=-0.5, x_max=0.5, y_min=-0.5, y_max=0.5, z_min=0.1, z_max=1.0)
        logger = AuditLogger("test.audit")

        safe_pts = np.tile(np.array([[0.0, 0.0, 0.5]], dtype=np.float32), (20, 1))
        ok_res = estimate_grasp_pose(safe_pts, zone, min_points=10, audit_logger=logger)
        self.assertTrue(ok_res.is_safe)
        self.assertEqual(ok_res.status, "OK")

        oob_pts = np.tile(np.array([[1.5, 0.0, 0.5]], dtype=np.float32), (20, 1))
        estop_res = estimate_grasp_pose(oob_pts, zone, min_points=10, audit_logger=logger)
        self.assertFalse(estop_res.is_safe)
        self.assertEqual(estop_res.status, "ESTOP_OUT_OF_BOUNDS")
        self.assertEqual(logger.events[-1]["event_type"], "ESTOP_OUT_OF_BOUNDS")

    def test_verify_model_checksum(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            model_file = Path(tmpdir) / "weights.bin"
            payload = b"dummy-model-weights-v1"
            model_file.write_bytes(payload)
            expected = hashlib.sha256(payload).hexdigest()
            self.assertTrue(verify_model_checksum(model_file, expected))
            self.assertFalse(verify_model_checksum(model_file, "0" * 64))

    def test_split_by_scene_id_has_zero_leakage(self) -> None:
        records = [
            SampleRecord(sample_id=f"frame_{s}_{i}", scene_id=f"scene_{s}", label=s % 2)
            for s in range(20)
            for i in range(5)
        ]
        train, val, test = split_by_scene_id(records, train_ratio=0.7, val_ratio=0.15)
        train_scenes = {r.scene_id for r in train}
        val_scenes = {r.scene_id for r in val}
        test_scenes = {r.scene_id for r in test}
        self.assertEqual(len(train_scenes & val_scenes), 0)
        self.assertEqual(len(train_scenes & test_scenes), 0)
        self.assertEqual(len(val_scenes & test_scenes), 0)
        self.assertEqual(len(train) + len(val) + len(test), len(records))

    def test_evaluate_per_class_metrics_imbalanced(self) -> None:
        # 9 majority-class samples predicted right, 1 minority-class sample missed
        y_true = [0] * 9 + [1]
        y_pred = [0] * 10
        metrics = evaluate_per_class_metrics(y_true, y_pred)
        self.assertAlmostEqual(metrics[0]["recall"], 1.0)
        self.assertAlmostEqual(metrics[1]["recall"], 0.0)
        self.assertAlmostEqual(metrics[1]["f1"], 0.0)


if __name__ == "__main__":
    unittest.main()
