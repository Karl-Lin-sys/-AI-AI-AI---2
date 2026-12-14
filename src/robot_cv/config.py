"""Configuration models for NIST CSF 2.0 Govern & Identify controls."""

from dataclasses import dataclass, field
from typing import Tuple


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole camera intrinsics in pixels."""

    fx: float
    fy: float
    cx: float
    cy: float


@dataclass(frozen=True)
class SafetyZone:
    """Calibrated 3D workspace bounds (metres) for Taiwan OSHA / ISO 10218 safety."""

    x_min: float = -0.6
    x_max: float = 0.6
    y_min: float = -0.6
    y_max: float = 0.6
    z_min: float = 0.10
    z_max: float = 1.20


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level governance and operational configuration."""

    model_id: str = "grasp-detector-v1"
    expected_sha256: str = ""
    target_size: Tuple[int, int] = (640, 640)
    max_depth_m: float = 2.0
    max_latency_ms: float = 50.0
    store_raw_frames: bool = False  # Taiwan PDPA data minimization default
    safety_zone: SafetyZone = field(default_factory=SafetyZone)
