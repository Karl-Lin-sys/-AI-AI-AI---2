"""NIST CSF 2.0 Protect & Detect controls and Taiwan PDPA privacy guards."""

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def verify_model_checksum(model_path: str | Path, expected_sha256: str) -> bool:
    """Verify model weight integrity via streaming SHA-256 (O(S) time, O(1) space)."""
    if not expected_sha256:
        raise ValueError("expected_sha256 must be a non-empty hex digest.")

    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)

    return digest.hexdigest().lower() == expected_sha256.strip().lower()


class AuditLogger:
    """Structured JSON audit logger for NIST CSF Detect & Respond events."""

    def __init__(self, logger_name: str = "robot_cv.audit") -> None:
        self._logger = logging.getLogger(logger_name)
        if not self._logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("%(message)s"))
            self._logger.addHandler(handler)
        self._logger.setLevel(logging.INFO)
        self.events: list[dict[str, Any]] = []

    def log_event(self, csf_function: str, event_type: str, **details: Any) -> dict[str, Any]:
        """Record a structured security or safety event without raw frame PII."""
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "csf_function": csf_function,
            "event_type": event_type,
            "details": details,
        }
        self.events.append(record)
        self._logger.info(json.dumps(record, sort_keys=True))
        return record
