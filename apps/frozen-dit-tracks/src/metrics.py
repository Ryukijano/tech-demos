"""TAP-Vid first-mode scores for one video.

The definitions follow Doersch et al., 2022: position accuracy averages the
fraction of ground-truth-visible points within 1, 2, 4, 8 and 16 pixels;
occlusion accuracy is agreement on visibility; Jaccard counts a true positive
only when the point is within the threshold and both sides say visible.
Frames at and before the query are not scored. This file is not the Apache-2.0
tapnet scorer.
"""

from __future__ import annotations

import numpy as np

THRESHOLDS = (1, 2, 4, 8, 16)


def snap_token_centres(tracks: np.ndarray, stride: int = 16, size: int = 256) -> np.ndarray:
    """Nearest token centre. Token k is centred at (k + 0.5) * stride. Ties go up."""
    last = size // stride - 1
    shifted = tracks / float(stride) - 0.5
    index = np.floor(shifted + 0.5).astype(np.int32)
    index = np.clip(index, 0, last)
    return (index.astype(np.float32) + 0.5) * float(stride)


def score_video(
    query_t: np.ndarray,
    gt_occluded: np.ndarray,
    gt_xy: np.ndarray,
    pred_visible: np.ndarray,
    pred_xy: np.ndarray,
) -> dict[str, float]:
    """Fractions in [0, 1] for one clip. ``query_t`` is (N,), tracks are (N, T, 2) xy."""
    n_points, frames, _ = gt_xy.shape
    if pred_xy.shape != gt_xy.shape or pred_visible.shape != gt_occluded.shape:
        raise ValueError("prediction shape does not match ground truth")
    if query_t.shape != (n_points,):
        raise ValueError("query_t shape does not match the number of points")
    rounded = np.round(query_t).astype(np.int32)
    evaluation = np.arange(frames)[None, :] > rounded[:, None]
    if int(evaluation.sum()) == 0:
        raise ValueError("no frames strictly after the query")
    gt_visible = ~gt_occluded
    visible_eval = int(np.sum(gt_visible & evaluation))
    if visible_eval == 0:
        raise ValueError("no ground-truth-visible frame after the query")
    agree = np.equal(~pred_visible, gt_occluded) & evaluation
    occlusion_accuracy = float(np.sum(agree) / np.sum(evaluation))
    dist2 = np.sum((pred_xy - gt_xy) ** 2, axis=-1)
    fracs: list[float] = []
    jaccards: list[float] = []
    for thresh in THRESHOLDS:
        within = dist2 < float(thresh * thresh)
        correct = within & gt_visible
        frac = float(np.sum(correct & evaluation) / visible_eval)
        true_pos = float(np.sum(correct & pred_visible & evaluation))
        false_pos = (~gt_visible & pred_visible) | (~within & pred_visible)
        false_pos_count = float(np.sum(false_pos & evaluation))
        denom = visible_eval + false_pos_count
        jaccard = true_pos / denom if denom else float("nan")
        fracs.append(frac)
        jaccards.append(jaccard)
    return {
        "delta": float(np.mean(fracs)),
        "aj": float(np.mean(jaccards)),
        "oa": occlusion_accuracy,
    }


def percent(metrics: dict[str, float]) -> dict[str, float]:
    """Paper tables report these fractions on a 0–100 scale."""
    return {key: 100.0 * value for key, value in metrics.items()}
