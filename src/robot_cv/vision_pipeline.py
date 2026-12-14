"""Low-latency 2D/3D robotic vision pipeline with fail-safe workspace checks."""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .config import CameraIntrinsics, SafetyZone
from .security import AuditLogger

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover - pure NumPy fallback when OpenCV is absent
    cv2 = None


@dataclass(frozen=True)
class GraspPoseResult:
    """Result of 3D grasp target estimation with safety status."""

    centroid_xyz: Optional[Tuple[float, float, float]]
    point_count: int
    is_safe: bool
    status: str


def preprocess_rgb_frame(
    frame_bgr: np.ndarray,
    target_size: Tuple[int, int] = (640, 640),
) -> np.ndarray:
    """Resize BGR image, convert to RGB, and normalize to NCHW float32 in [0, 1].

    Time complexity: O(H' * W') where (W', H') = target_size.
    Space complexity: O(H' * W').
    """
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError("frame_bgr must have shape (H, W, 3).")

    target_w, target_h = target_size
    if cv2 is not None:
        resized = cv2.resize(frame_bgr, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    else:
        # Nearest-neighbour fallback using NumPy indexing to keep dependencies minimal
        in_h, in_w, _ = frame_bgr.shape
        y_idx = (np.linspace(0, in_h - 1, target_h)).astype(np.intp)
        x_idx = (np.linspace(0, in_w - 1, target_w)).astype(np.intp)
        resized = frame_bgr[np.ix_(y_idx, x_idx)]
        rgb = resized[:, :, ::-1]

    chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
    return np.ascontiguousarray(chw[np.newaxis, ...])


def backproject_depth_roi(
    depth_m: np.ndarray,
    bbox_xyxy: Tuple[int, int, int, int],
    intrinsics: CameraIntrinsics,
    max_depth_m: float = 2.0,
) -> np.ndarray:
    """Back-project valid depth pixels inside a 2D ROI to 3D camera coordinates (N, 3).

    Time complexity: O(B_H * B_W) for ROI dimensions.
    Space complexity: O(N) where N <= B_H * B_W is the number of valid depth points.
    """
    if depth_m.ndim != 2:
        raise ValueError("depth_m must be a 2D array of depths in metres.")

    h, w = depth_m.shape
    x1, y1, x2, y2 = bbox_xyxy
    x1_c, x2_c = max(0, x1), min(w, x2)
    y1_c, y2_c = max(0, y1), min(h, y2)
    if x1_c >= x2_c or y1_c >= y2_c:
        return np.empty((0, 3), dtype=np.float32)

    roi = depth_m[y1_c:y2_c, x1_c:x2_c]
    ys, xs = np.nonzero((roi > 0.0) & (roi < max_depth_m) & np.isfinite(roi))
    if ys.size == 0:
        return np.empty((0, 3), dtype=np.float32)

    z = roi[ys, xs].astype(np.float32)
    u = xs.astype(np.float32) + float(x1_c)
    v = ys.astype(np.float32) + float(y1_c)
    x = (u - intrinsics.cx) * z / intrinsics.fx
    y = (v - intrinsics.cy) * z / intrinsics.fy
    return np.stack((x, y, z), axis=-1)


def is_pose_within_safety_zone(
    xyz: Tuple[float, float, float],
    zone: SafetyZone,
) -> bool:
    """Check whether a 3D target lies inside the calibrated robot safety zone."""
    x, y, z = xyz
    return (
        zone.x_min <= x <= zone.x_max
        and zone.y_min <= y <= zone.y_max
        and zone.z_min <= z <= zone.z_max
    )


def estimate_grasp_pose(
    points_xyz: np.ndarray,
    zone: SafetyZone,
    min_points: int = 10,
    audit_logger: Optional[AuditLogger] = None,
) -> GraspPoseResult:
    """Estimate 3D grasp centroid and enforce NIST Respond / OSHA fail-safe bounds.

    Time complexity: O(N) where N is the number of 3D points.
    Space complexity: O(1) auxiliary beyond input array.
    """
    n_pts = int(points_xyz.shape[0]) if points_xyz.ndim == 2 else 0
    if n_pts < min_points:
        if audit_logger is not None:
            audit_logger.log_event(
                "RESPOND",
                "INSUFFICIENT_3D_POINTS",
                point_count=n_pts,
                min_points=min_points,
            )
        return GraspPoseResult(
            centroid_xyz=None,
            point_count=n_pts,
            is_safe=False,
            status="ABORT_INSUFFICIENT_POINTS",
        )

    centroid = np.mean(points_xyz, axis=0)
    xyz = (float(centroid[0]), float(centroid[1]), float(centroid[2]))
    if not is_pose_within_safety_zone(xyz, zone):
        if audit_logger is not None:
            audit_logger.log_event(
                "RESPOND",
                "ESTOP_OUT_OF_BOUNDS",
                centroid_xyz=xyz,
            )
        return GraspPoseResult(
            centroid_xyz=xyz,
            point_count=n_pts,
            is_safe=False,
            status="ESTOP_OUT_OF_BOUNDS",
        )

    return GraspPoseResult(
        centroid_xyz=xyz,
        point_count=n_pts,
        is_safe=True,
        status="OK",
    )
