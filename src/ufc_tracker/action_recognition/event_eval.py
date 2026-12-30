"""Probability calibration and continuous 1D temporal NMS event evaluation.

Designed for StrikeVision ML Mission 5:
- Strict out-of-fold (OOF) probability calibration (temperature scaling, Platt
  scaling) with zero test peeking.
- Calibration diagnostics (masked NLL, Brier score, ECE).
- Greedy 1D temporal NMS over sliding-window multilabel predictions.
- Event-level Precision / Recall / F1, FP/min, per-fight breakdown, and optional
  covered-region (masked) evaluation.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from sklearn.metrics import precision_recall_curve

from ufc_tracker.action_recognition.contracts import ACTION_CLASSES, PRIMARY_ACTION_CLASSES


def sigmoid(logits: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid over arbitrary numpy arrays."""
    z = np.asarray(logits, dtype=np.float64)
    out = np.empty_like(z, dtype=np.float64)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    exp_z = np.exp(z[~pos])
    out[~pos] = exp_z / (1.0 + exp_z)
    return out


def logit_from_proba(probabilities: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Inverse sigmoid with clipping to avoid infinities at 0 and 1."""
    p = np.clip(np.asarray(probabilities, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def masked_nll(logits: np.ndarray, targets: np.ndarray, masks: np.ndarray) -> float:
    """Mean binary cross-entropy over known labels."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    m = np.asarray(masks, dtype=bool)
    if not m.any():
        return 0.0
    zm = z[m]
    ym = y[m]
    loss = np.logaddexp(0.0, zm) - ym * zm
    return float(np.mean(loss))


def masked_brier_score(targets: np.ndarray, probabilities: np.ndarray, masks: np.ndarray) -> float:
    """Mean squared probability error over known labels."""
    y = np.asarray(targets, dtype=np.float64)
    p = np.asarray(probabilities, dtype=np.float64)
    m = np.asarray(masks, dtype=bool)
    if not m.any():
        return 0.0
    return float(np.mean((p[m] - y[m]) ** 2))


def expected_calibration_error(
    targets: np.ndarray,
    probabilities: np.ndarray,
    masks: np.ndarray,
    *,
    n_bins: int = 15,
) -> float:
    """Compute binary ECE pooled across known entries."""
    y = np.asarray(targets, dtype=np.float64)[np.asarray(masks, dtype=bool)]
    p = np.clip(np.asarray(probabilities, dtype=np.float64)[np.asarray(masks, dtype=bool)], 0.0, 1.0)
    if y.size == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        if i == n_bins - 1:
            sel = (p >= edges[i]) & (p <= edges[i + 1])
        else:
            sel = (p >= edges[i]) & (p < edges[i + 1])
        if not np.any(sel):
            continue
        ece += (sel.sum() / y.size) * abs(float(p[sel].mean()) - float(y[sel].mean()))
    return float(ece)


def calibration_summary(
    targets: np.ndarray,
    probabilities: np.ndarray,
    masks: np.ndarray,
    *,
    logits: np.ndarray | None = None,
    n_bins: int = 15,
) -> dict[str, Any]:
    """Summarize NLL, Brier score, and ECE globally and per class."""
    z = logit_from_proba(probabilities) if logits is None else np.asarray(logits, dtype=np.float64)
    per_class: dict[str, dict[str, float | None]] = {}
    for idx, label in enumerate(ACTION_CLASSES):
        m_c = np.asarray(masks[:, idx], dtype=bool)
        if not m_c.any():
            per_class[label] = {"nll": None, "brier": None, "ece": None, "mean_prob": None, "pos_rate": None}
            continue
        p_c = np.asarray(probabilities[:, idx], dtype=np.float64)
        y_c = np.asarray(targets[:, idx], dtype=np.float64)
        z_c = z[:, idx]
        per_class[label] = {
            "nll": masked_nll(z_c, y_c, m_c),
            "brier": masked_brier_score(y_c, p_c, m_c),
            "ece": expected_calibration_error(y_c, p_c, m_c, n_bins=n_bins),
            "mean_prob": float(p_c[m_c].mean()),
            "pos_rate": float(y_c[m_c].mean()),
        }
    return {
        "nll": masked_nll(z, targets, masks),
        "brier": masked_brier_score(targets, probabilities, masks),
        "ece": expected_calibration_error(targets, probabilities, masks, n_bins=n_bins),
        "per_class": per_class,
    }


def fit_temperature_scaling(
    logits: np.ndarray,
    targets: np.ndarray,
    masks: np.ndarray,
    *,
    min_temp: float = 0.05,
    max_temp: float = 10.0,
) -> np.ndarray:
    """Fit one positive temperature T_c per class minimizing masked binary NLL."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    m = np.asarray(masks, dtype=bool)
    n_classes = z.shape[1]
    temps = np.ones(n_classes, dtype=np.float64)
    log_lo, log_hi = np.log(min_temp), np.log(max_temp)
    for c in range(n_classes):
        usable = m[:, c]
        if usable.sum() < 2 or np.unique(y[usable, c]).size < 2:
            continue
        zc = z[usable, c]
        yc = y[usable, c]

        def obj(log_t: float) -> float:
            scaled = zc / np.exp(log_t)
            return float(np.mean(np.logaddexp(0.0, scaled) - yc * scaled))

        res = minimize_scalar(obj, bounds=(log_lo, log_hi), method="bounded")
        if res.success and np.isfinite(res.x):
            temps[c] = float(np.exp(res.x))
    return temps.astype(np.float32)


def apply_temperature_scaling(logits: np.ndarray, temperatures: np.ndarray) -> np.ndarray:
    """Apply per-class temperatures to logits and return calibrated probabilities."""
    z = np.asarray(logits, dtype=np.float64)
    t = np.maximum(np.asarray(temperatures, dtype=np.float64), 1e-6)
    return sigmoid(z / t.reshape(1, -1)).astype(np.float32)


def fit_platt_scaling(
    logits: np.ndarray,
    targets: np.ndarray,
    masks: np.ndarray,
    *,
    l2_reg: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-class Platt scaling sigmoid(a * z + b) with a > 0 minimizing masked NLL."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    m = np.asarray(masks, dtype=bool)
    n_classes = z.shape[1]
    scales = np.ones(n_classes, dtype=np.float64)
    biases = np.zeros(n_classes, dtype=np.float64)
    for c in range(n_classes):
        usable = m[:, c]
        if usable.sum() < 2 or np.unique(y[usable, c]).size < 2:
            continue
        zc = z[usable, c]
        yc = y[usable, c]

        def obj(params: np.ndarray) -> float:
            log_a, b = params
            a = np.exp(np.clip(log_a, -5.0, 5.0))
            s = a * zc + b
            nll = np.mean(np.logaddexp(0.0, s) - yc * s)
            reg = l2_reg * ((a - 1.0) ** 2 + b ** 2)
            return float(nll + reg)

        res = minimize(obj, x0=np.array([0.0, 0.0]), method="BFGS")
        if np.all(np.isfinite(res.x)):
            scales[c] = float(np.exp(np.clip(res.x[0], -5.0, 5.0)))
            biases[c] = float(res.x[1])
    return scales.astype(np.float32), biases.astype(np.float32)


def apply_platt_scaling(
    logits: np.ndarray,
    scales: np.ndarray,
    biases: np.ndarray,
) -> np.ndarray:
    """Apply per-class Platt parameters (a, b) to logits and return probabilities."""
    z = np.asarray(logits, dtype=np.float64)
    a = np.asarray(scales, dtype=np.float64).reshape(1, -1)
    b = np.asarray(biases, dtype=np.float64).reshape(1, -1)
    return sigmoid(a * z + b).astype(np.float32)


def average_calibrated_fold_probs(
    fold_logits: Sequence[np.ndarray],
    *,
    temperatures: np.ndarray | None = None,
    platt_scales: np.ndarray | None = None,
    platt_biases: np.ndarray | None = None,
) -> np.ndarray:
    """Calibrate each fold's single-model logits BEFORE averaging probabilities.

    Avoids the ranking degradation of averaging uncalibrated logits across folds
    while matching the single-model logit distribution seen during OOF fitting.
    """
    if not fold_logits:
        raise ValueError("fold_logits must be non-empty")
    probs_list: list[np.ndarray] = []
    for z in fold_logits:
        if platt_scales is not None and platt_biases is not None:
            probs_list.append(apply_platt_scaling(z, platt_scales, platt_biases))
        elif temperatures is not None:
            probs_list.append(apply_temperature_scaling(z, temperatures))
        else:
            probs_list.append(sigmoid(z).astype(np.float32))
    return np.mean(np.stack(probs_list, axis=0), axis=0).astype(np.float32)


def optimize_f1_thresholds(
    targets: np.ndarray,
    probabilities: np.ndarray,
    masks: np.ndarray,
) -> np.ndarray:
    """Find exact per-class F1-maximizing thresholds via the precision-recall curve.

    Unlike a fixed [0.05, 0.95] grid with 0.01 spacing, this handles both very
    low Platt-calibrated posteriors (e.g. 0.01-0.10) and very sharp
    temperature-scaled scores (e.g. >0.95) without boundary clipping.
    """
    y = np.asarray(targets, dtype=np.float64)
    p = np.asarray(probabilities, dtype=np.float64)
    m = np.asarray(masks, dtype=bool)
    out = np.full(y.shape[1], 0.5, dtype=np.float32)
    for c in range(y.shape[1]):
        usable = m[:, c]
        if usable.sum() < 2 or np.unique(y[usable, c]).size < 2:
            continue
        prec, rec, thr = precision_recall_curve(y[usable, c].astype(int), p[usable, c])
        if thr.size == 0:
            continue
        # precision_recall_curve returns len(prec) == len(rec) == len(thr) + 1
        prec_t = prec[:-1]
        rec_t = rec[:-1]
        denom = prec_t + rec_t
        f1 = np.where(denom > 0.0, 2.0 * prec_t * rec_t / np.maximum(denom, 1e-12), 0.0)
        best_idx = int(np.argmax(f1))
        out[c] = float(thr[best_idx])
    return out


def temporal_iou(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    """Inclusive-style 1D temporal IoU on frame or second intervals."""
    inter = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    if inter <= 0.0:
        return 0.0
    union = max(a_end - a_start, 0.0) + max(b_end - b_start, 0.0) - inter
    return float(inter / union) if union > 0.0 else 0.0


def sliding_window_samples(
    round_id: str,
    fight_id: str,
    pose_path: str,
    frame_count: int,
    fps: float,
    *,
    window_seconds: float = 0.8,
    stride_seconds: float = 0.2,
    fighters: Sequence[str] = ("1", "2"),
) -> list[dict[str, Any]]:
    """Build sliding-window sample descriptors for continuous round inference."""
    if frame_count <= 0 or fps <= 0:
        return []
    window_frames = max(2, int(round(window_seconds * fps)))
    stride_frames = max(1, int(round(stride_seconds * fps)))
    if frame_count < window_frames:
        return []
    out: list[dict[str, Any]] = []
    for start in range(0, frame_count - window_frames + 1, stride_frames):
        end = start + window_frames - 1
        for fighter in fighters:
            fid = str(fighter)
            out.append({
                "sample_id": f"{round_id}:{start}:{fid}",
                "round_id": round_id,
                "fight_id": fight_id,
                "pose_path": pose_path,
                "attacker": fid,
                "fps": float(fps),
                "start_frame": int(start),
                "end_frame": int(end),
                "start_seconds": float(start / fps),
                "end_seconds": float(end / fps),
                "pose_usable": True,
            })
    return out


def window_detections_to_events(
    windows: Sequence[Mapping[str, Any]],
    thresholds: np.ndarray,
    *,
    minimum_pose_coverage: float = 0.0,
) -> list[dict[str, Any]]:
    """Convert thresholded windows directly into events without NMS (baseline)."""
    thr = np.asarray(thresholds, dtype=np.float64)
    if thr.shape != (len(ACTION_CLASSES),):
        raise ValueError(f"Expected thresholds of shape ({len(ACTION_CLASSES)},), got {thr.shape}")
    events: list[dict[str, Any]] = []
    for w in windows:
        if float(w.get("pose_coverage", 1.0)) < minimum_pose_coverage:
            continue
        probs = w["probabilities"]
        start = int(w["start_frame"])
        end = int(w["end_frame"])
        center = 0.5 * (start + end)
        for idx, label in enumerate(ACTION_CLASSES):
            score = float(probs[idx])
            if score >= float(thr[idx]):
                events.append({
                    "round_id": str(w.get("round_id", "")),
                    "fight_id": str(w.get("fight_id", "")),
                    "fighter_id": str(w["fighter_id"]),
                    "label": label,
                    "start_frame": start,
                    "end_frame": end,
                    "center_frame": float(center),
                    "score": score,
                    "window_count": 1,
                })
    events.sort(key=lambda e: (-float(e["score"]), e["round_id"], e["fighter_id"], e["label"], e["start_frame"]))
    return events


def temporal_nms_1d(
    windows: Sequence[Mapping[str, Any]],
    thresholds: np.ndarray,
    *,
    fps: float | None = None,
    iou_threshold: float = 0.3,
    min_gap_seconds: float = 0.0,
    minimum_pose_coverage: float = 0.0,
    class_agnostic_per_fighter: bool = False,
) -> list[dict[str, Any]]:
    """Greedy 1D temporal NMS over overlapping sliding-window predictions.

    Groups candidates by ``(round_id, fighter_id, label)`` (or
    ``(round_id, fighter_id)`` when ``class_agnostic_per_fighter=True``), keeps
    the highest-scoring window, and suppresses any lower-scoring window that
    overlaps with ``temporal_iou >= iou_threshold`` or whose center is within
    ``min_gap_seconds * fps`` frames.
    """
    candidates = window_detections_to_events(
        windows, thresholds, minimum_pose_coverage=minimum_pose_coverage,
    )
    if not candidates:
        return []
    # Map round_id -> fps if available on windows
    fps_by_round: dict[str, float] = {}
    for w in windows:
        rid = str(w.get("round_id", ""))
        if rid not in fps_by_round and w.get("fps") is not None:
            fps_by_round[rid] = float(w["fps"])

    groups: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for cand in candidates:
        if class_agnostic_per_fighter:
            key = (cand["round_id"], cand["fighter_id"])
        else:
            key = (cand["round_id"], cand["fighter_id"], cand["label"])
        groups[key].append(cand)

    kept: list[dict[str, Any]] = []
    for key, items in groups.items():
        items.sort(key=lambda e: (-float(e["score"]), e["start_frame"], e["end_frame"]))
        round_fps = fps if fps is not None else fps_by_round.get(key[0], 30.0)
        min_gap_frames = max(0.0, float(min_gap_seconds) * float(round_fps))
        group_kept: list[dict[str, Any]] = []
        for cand in items:
            suppressed = False
            for prev in group_kept:
                iou = temporal_iou(
                    float(cand["start_frame"]), float(cand["end_frame"]) + 1.0,
                    float(prev["start_frame"]), float(prev["end_frame"]) + 1.0,
                )
                center_dist = abs(float(cand["center_frame"]) - float(prev["center_frame"]))
                if iou >= iou_threshold or (min_gap_frames > 0.0 and center_dist <= min_gap_frames):
                    prev["window_count"] += 1
                    suppressed = True
                    break
            if not suppressed:
                group_kept.append(dict(cand))
        kept.extend(group_kept)

    kept.sort(key=lambda e: (e["round_id"], e["fighter_id"], float(e["center_frame"]), -float(e["score"])))
    return kept


def build_ground_truth_events(samples: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Convert ``positive_action`` dataset samples into GT event records."""
    gt: list[dict[str, Any]] = []
    for s in samples:
        if s.get("sample_type") != "positive_action":
            continue
        start = int(s["start_frame"])
        end = int(s["end_frame"])
        center = 0.5 * (start + end)
        for label in s.get("target_labels", []):
            if label not in ACTION_CLASSES:
                continue
            gt.append({
                "round_id": str(s["round_id"]),
                "fight_id": str(s["fight_id"]),
                "fighter_id": str(s["attacker"]),
                "label": str(label),
                "start_frame": start,
                "end_frame": end,
                "center_frame": float(center),
                "sample_id": str(s.get("sample_id", "")),
            })
    return gt


def build_covered_intervals(
    samples: Sequence[Mapping[str, Any]],
) -> dict[tuple[str, str], list[tuple[int, int]]]:
    """Merge annotated intervals (positive + confirmed_no_strike) per (round_id, fighter_id)."""
    raw: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    for s in samples:
        key = (str(s["round_id"]), str(s["attacker"]))
        raw[key].append((int(s["start_frame"]), int(s["end_frame"])))
    merged: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for key, intervals in raw.items():
        intervals.sort()
        cur_s, cur_e = intervals[0]
        out: list[tuple[int, int]] = []
        for s_f, e_f in intervals[1:]:
            if s_f <= cur_e + 1:
                cur_e = max(cur_e, e_f)
            else:
                out.append((cur_s, cur_e))
                cur_s, cur_e = s_f, e_f
        out.append((cur_s, cur_e))
        merged[key] = out
    return merged


def is_frame_covered(
    frame: float,
    intervals: Sequence[tuple[int, int]] | None,
) -> bool:
    """Return True if frame lies within any merged [start, end] interval."""
    if not intervals:
        return False
    for s_f, e_f in intervals:
        if s_f <= frame <= e_f:
            return True
    return False


def match_events(
    pred_events: Sequence[Mapping[str, Any]],
    gt_events: Sequence[Mapping[str, Any]],
    *,
    iou_threshold: float = 0.1,
    max_center_distance_frames: float | None = None,
) -> tuple[list[bool], list[bool]]:
    """Greedy one-to-one event matching sorted by prediction score descending.

    Returns ``(pred_is_tp, gt_is_matched)``.
    """
    preds_indexed = sorted(
        enumerate(pred_events),
        key=lambda item: (-float(item[1].get("score", 0.0)), int(item[1]["start_frame"])),
    )
    gt_by_key: dict[tuple[str, str, str], list[tuple[int, Mapping[str, Any]]]] = defaultdict(list)
    for g_idx, g in enumerate(gt_events):
        gt_by_key[(str(g["round_id"]), str(g["fighter_id"]), str(g["label"]))].append((g_idx, g))

    pred_tp = [False] * len(pred_events)
    gt_matched = [False] * len(gt_events)

    for p_idx, p in preds_indexed:
        key = (str(p["round_id"]), str(p["fighter_id"]), str(p["label"]))
        best_g_idx: int | None = None
        best_iou = -1.0
        best_dist = float("inf")
        p_s, p_e = float(p["start_frame"]), float(p["end_frame"]) + 1.0
        p_c = float(p.get("center_frame", 0.5 * (float(p["start_frame"]) + float(p["end_frame"]))))
        for g_idx, g in gt_by_key.get(key, ()):
            if gt_matched[g_idx]:
                continue
            g_s, g_e = float(g["start_frame"]), float(g["end_frame"]) + 1.0
            g_c = float(g.get("center_frame", 0.5 * (float(g["start_frame"]) + float(g["end_frame"]))))
            iou = temporal_iou(p_s, p_e, g_s, g_e)
            dist = abs(p_c - g_c)
            ok = iou >= iou_threshold
            if max_center_distance_frames is not None and dist <= max_center_distance_frames:
                ok = True
            if ok and (iou > best_iou or (iou == best_iou and dist < best_dist)):
                best_iou = iou
                best_dist = dist
                best_g_idx = g_idx
        if best_g_idx is not None:
            pred_tp[p_idx] = True
            gt_matched[best_g_idx] = True
    return pred_tp, gt_matched


def _event_ap_at_iou(
    pred_events: Sequence[Mapping[str, Any]],
    gt_events: Sequence[Mapping[str, Any]],
    label: str,
    *,
    iou_threshold: float,
) -> float | None:
    """Compute event-level average precision (area under P-R curve) for one class."""
    gt_c = [g for g in gt_events if g["label"] == label]
    if not gt_c:
        return None
    pred_c = sorted(
        [p for p in pred_events if p["label"] == label],
        key=lambda e: (-float(e.get("score", 0.0)), int(e["start_frame"])),
    )
    if not pred_c:
        return 0.0
    tp_flags, _ = match_events(pred_c, gt_c, iou_threshold=iou_threshold)
    tp = np.asarray(tp_flags, dtype=np.float64)
    fp = 1.0 - tp
    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recall = tp_cum / float(len(gt_c))
    precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
    # Continuous AP (all-point interpolation)
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_event_detections(
    pred_events: Sequence[Mapping[str, Any]],
    gt_events: Sequence[Mapping[str, Any]],
    *,
    round_durations_minutes: Mapping[str, float],
    covered_intervals: Mapping[tuple[str, str], Sequence[tuple[int, int]]] | None = None,
    iou_threshold: float = 0.1,
    max_center_distance_frames: float | None = None,
    compute_ap: bool = False,
) -> dict[str, Any]:
    """Evaluate event-level P/R/F1, FP/min, and per-fight breakdown.

    When ``covered_intervals`` is supplied, predictions whose center frame falls
    outside any covered annotated interval for that ``(round_id, fighter_id)``
    are excluded from precision/FP counting (while GT events are always kept).
    """
    if covered_intervals is not None:
        filtered_preds = [
            p for p in pred_events
            if is_frame_covered(
                float(p.get("center_frame", 0.5 * (float(p["start_frame"]) + float(p["end_frame"])))),
                covered_intervals.get((str(p["round_id"]), str(p["fighter_id"]))),
            )
        ]
    else:
        filtered_preds = list(pred_events)

    pred_tp, gt_matched = match_events(
        filtered_preds, gt_events,
        iou_threshold=iou_threshold,
        max_center_distance_frames=max_center_distance_frames,
    )

    total_minutes = float(sum(round_durations_minutes.values()))
    minutes_safe = max(total_minutes, 1e-9)

    per_class: dict[str, dict[str, Any]] = {}
    for label in ACTION_CLASSES:
        p_idx = [i for i, p in enumerate(filtered_preds) if p["label"] == label]
        g_idx = [i for i, g in enumerate(gt_events) if g["label"] == label]
        tp = sum(1 for i in p_idx if pred_tp[i])
        fp = len(p_idx) - tp
        fn = sum(1 for i in g_idx if not gt_matched[i])
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        entry: dict[str, Any] = {
            "support": len(g_idx),
            "predicted": len(p_idx),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "fp_per_min": float(fp / minutes_safe),
        }
        if compute_ap:
            entry["event_ap"] = _event_ap_at_iou(filtered_preds, gt_events, label, iou_threshold=iou_threshold)
        per_class[label] = entry

    def macro(labels: tuple[str, ...], key: str) -> float | None:
        vals = [per_class[c][key] for c in labels if per_class[c].get(key) is not None and per_class[c]["support"] > 0]
        return None if not vals else float(np.mean(vals))

    # Per-fight breakdown
    fight_rounds: dict[str, set[str]] = defaultdict(set)
    for g in gt_events:
        fight_rounds[str(g["fight_id"])].add(str(g["round_id"]))
    for p in filtered_preds:
        fight_rounds[str(p["fight_id"])].add(str(p["round_id"]))

    per_fight: dict[str, dict[str, Any]] = {}
    for fid in sorted(fight_rounds):
        rids = fight_rounds[fid]
        f_min = max(sum(float(round_durations_minutes.get(r, 0.0)) for r in rids), 1e-9)
        f_p_idx = [i for i, p in enumerate(filtered_preds) if str(p["fight_id"]) == fid]
        f_g_idx = [i for i, g in enumerate(gt_events) if str(g["fight_id"]) == fid]
        f_tp = sum(1 for i in f_p_idx if pred_tp[i])
        f_fp = len(f_p_idx) - f_tp
        f_fn = sum(1 for i in f_g_idx if not gt_matched[i])
        f_prec = f_tp / (f_tp + f_fp) if (f_tp + f_fp) > 0 else 0.0
        f_rec = f_tp / (f_tp + f_fn) if (f_tp + f_fn) > 0 else 0.0
        f_f1 = (2 * f_prec * f_rec / (f_prec + f_rec)) if (f_prec + f_rec) > 0 else 0.0
        fp_by_class: dict[str, float] = {}
        for label in ACTION_CLASSES:
            c_fp = sum(1 for i in f_p_idx if filtered_preds[i]["label"] == label and not pred_tp[i])
            fp_by_class[label] = float(c_fp / f_min)
        per_fight[fid] = {
            "duration_minutes": float(f_min),
            "gt_events": len(f_g_idx),
            "predicted_events": len(f_p_idx),
            "tp": f_tp,
            "fp": f_fp,
            "fn": f_fn,
            "precision": float(f_prec),
            "recall": float(f_rec),
            "f1": float(f_f1),
            "fp_per_min": float(f_fp / f_min),
            "fp_per_min_by_class": fp_by_class,
        }

    total_tp = sum(1 for x in pred_tp if x)
    total_fp = len(filtered_preds) - total_tp
    total_fn = sum(1 for x in gt_matched if not x)
    micro_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0

    result: dict[str, Any] = {
        "iou_threshold": float(iou_threshold),
        "covered_only": covered_intervals is not None,
        "total_duration_minutes": total_minutes,
        "total_gt_events": len(gt_events),
        "total_predicted_events": len(filtered_preds),
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "micro_precision": float(micro_p),
        "micro_recall": float(micro_r),
        "micro_f1": float(micro_f1),
        "total_fp_per_min": float(total_fp / minutes_safe),
        "primary_macro_event_f1": macro(PRIMARY_ACTION_CLASSES, "f1"),
        "all_class_macro_event_f1": macro(ACTION_CLASSES, "f1"),
        "primary_macro_event_precision": macro(PRIMARY_ACTION_CLASSES, "precision"),
        "primary_macro_event_recall": macro(PRIMARY_ACTION_CLASSES, "recall"),
        "classes": per_class,
        "per_fight": per_fight,
    }
    if compute_ap:
        result["primary_macro_event_ap"] = macro(PRIMARY_ACTION_CLASSES, "event_ap")
    return result


def compute_event_map_at_iou(
    windows: Sequence[Mapping[str, Any]],
    gt_events: Sequence[Mapping[str, Any]],
    *,
    score_floor: float = 0.02,
    nms_iou_threshold: float = 0.3,
    nms_min_gap_seconds: float = 0.0,
    minimum_pose_coverage: float = 0.0,
    covered_intervals: Mapping[tuple[str, str], Sequence[tuple[int, int]]] | None = None,
    match_iou_threshold: float = 0.1,
) -> dict[str, Any]:
    """Compute threshold-independent event-level mAP@IoU using low-floor NMS 1D."""
    floor_thr = np.full(len(ACTION_CLASSES), float(score_floor), dtype=np.float32)
    preds = temporal_nms_1d(
        windows,
        floor_thr,
        iou_threshold=nms_iou_threshold,
        min_gap_seconds=nms_min_gap_seconds,
        minimum_pose_coverage=minimum_pose_coverage,
    )
    if covered_intervals is not None:
        preds = [
            p for p in preds
            if is_frame_covered(
                float(p.get("center_frame", 0.5 * (float(p["start_frame"]) + float(p["end_frame"])))),
                covered_intervals.get((str(p["round_id"]), str(p["fighter_id"]))),
            )
        ]
    per_class: dict[str, float | None] = {}
    primary_vals: list[float] = []
    for label in ACTION_CLASSES:
        ap = _event_ap_at_iou(preds, gt_events, label, iou_threshold=match_iou_threshold)
        per_class[label] = ap
        if label in PRIMARY_ACTION_CLASSES and ap is not None:
            primary_vals.append(ap)
    return {
        "score_floor": float(score_floor),
        "match_iou_threshold": float(match_iou_threshold),
        "covered_only": covered_intervals is not None,
        "num_floor_events": len(preds),
        "primary_macro_event_map": None if not primary_vals else float(np.mean(primary_vals)),
        "per_class_event_ap": per_class,
    }
