"""Dataset hygiene utilities to prevent data leakage and class-imbalance bias."""

from dataclasses import dataclass
import hashlib
from typing import Dict, Iterable, List, Sequence, Tuple


@dataclass(frozen=True)
class SampleRecord:
    """Metadata record for a single training/evaluation sample."""

    sample_id: str
    scene_id: str
    label: int


def split_by_scene_id(
    records: Sequence[SampleRecord],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
) -> Tuple[List[SampleRecord], List[SampleRecord], List[SampleRecord]]:
    """Deterministically split records by scene_id so no scene crosses splits.

    Time complexity: O(M) where M = len(records).
    Space complexity: O(M).
    """
    if not (0.0 < train_ratio < 1.0) or not (0.0 <= val_ratio < 1.0):
        raise ValueError("Ratios must be in (0, 1) and sum to < 1.0.")
    if train_ratio + val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio must be strictly less than 1.0.")

    train: List[SampleRecord] = []
    val: List[SampleRecord] = []
    test: List[SampleRecord] = []

    for rec in records:
        # Hash scene_id deterministically into [0, 1) so all frames from one scene stay together
        digest = hashlib.sha256(rec.scene_id.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "big") / float(2**32)
        if bucket < train_ratio:
            train.append(rec)
        elif bucket < train_ratio + val_ratio:
            val.append(rec)
        else:
            test.append(rec)

    return train, val, test


def evaluate_per_class_metrics(
    y_true: Iterable[int],
    y_pred: Iterable[int],
) -> Dict[int, Dict[str, float]]:
    """Compute per-class Precision, Recall, and F1 to prevent class-imbalance bias.

    Time complexity: O(M + K) where M is sample count and K is unique class count.
    Space complexity: O(K).
    """
    true_list = list(y_true)
    pred_list = list(y_pred)
    if len(true_list) != len(pred_list):
        raise ValueError("y_true and y_pred must have the same length.")

    classes = sorted(set(true_list) | set(pred_list))
    tp: Dict[int, int] = {c: 0 for c in classes}
    fp: Dict[int, int] = {c: 0 for c in classes}
    fn: Dict[int, int] = {c: 0 for c in classes}

    for yt, yp in zip(true_list, pred_list):
        if yt == yp:
            tp[yt] += 1
        else:
            fp[yp] += 1
            fn[yt] += 1

    metrics: Dict[int, Dict[str, float]] = {}
    for c in classes:
        denom_p = tp[c] + fp[c]
        denom_r = tp[c] + fn[c]
        precision = tp[c] / denom_p if denom_p > 0 else 0.0
        recall = tp[c] / denom_r if denom_r > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        metrics[c] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    return metrics
