"""Unit tests for OOF probability calibration and 1D temporal NMS event evaluation."""

from __future__ import annotations

import numpy as np
import pytest

from ufc_tracker.action_recognition.contracts import ACTION_CLASSES
from ufc_tracker.action_recognition.event_eval import (
    apply_platt_scaling,
    apply_temperature_scaling,
    average_calibrated_fold_probs,
    build_covered_intervals,
    build_ground_truth_events,
    calibration_summary,
    compute_event_map_at_iou,
    evaluate_event_detections,
    expected_calibration_error,
    fit_platt_scaling,
    fit_temperature_scaling,
    is_frame_covered,
    logit_from_proba,
    masked_brier_score,
    masked_nll,
    match_events,
    optimize_f1_thresholds,
    sigmoid,
    sliding_window_samples,
    temporal_iou,
    temporal_nms_1d,
    window_detections_to_events,
)


def _probs(class_name: str, score: float) -> list[float]:
    arr = [0.01] * len(ACTION_CLASSES)
    arr[ACTION_CLASSES.index(class_name)] = score
    return arr


def test_sigmoid_and_logit_numerical_stability():
    extreme = np.array([-1000.0, -50.0, 0.0, 50.0, 1000.0])
    s = sigmoid(extreme)
    assert np.all(np.isfinite(s))
    assert s[0] == pytest.approx(0.0, abs=1e-12)
    assert s[2] == pytest.approx(0.5)
    assert s[-1] == pytest.approx(1.0, abs=1e-12)

    p = np.array([0.0, 1e-9, 0.5, 1.0 - 1e-9, 1.0])
    z = logit_from_proba(p, eps=1e-6)
    assert np.all(np.isfinite(z))
    assert z[2] == pytest.approx(0.0)
    assert z[0] == pytest.approx(-z[-1])


def test_temperature_scaling_reduces_nll_on_overconfident_logits():
    rng = np.random.default_rng(42)
    n = 1000
    true_logit = rng.normal(0.0, 1.5, size=(n, len(ACTION_CLASSES)))
    y = (rng.random(true_logit.shape) < sigmoid(true_logit)).astype(np.float32)
    # Overconfident by factor 4x
    overconf = true_logit * 4.0
    mask = np.ones_like(y, dtype=bool)
    # Mask out last class completely to check fallback to T=1.0
    mask[:, -1] = False

    temps = fit_temperature_scaling(overconf, y, mask)
    assert temps.shape == (len(ACTION_CLASSES),)
    assert temps[-1] == pytest.approx(1.0)
    assert np.all(temps[:-1] > 2.0)

    nll_before = masked_nll(overconf, y, mask)
    cal_probs = apply_temperature_scaling(overconf, temps)
    nll_after = masked_nll(logit_from_proba(cal_probs), y, mask)
    assert nll_after < nll_before


def test_platt_scaling_recovers_shift_and_ignores_masked_labels():
    rng = np.random.default_rng(7)
    n = 1200
    true_logit = rng.normal(0.0, 1.2, size=(n, len(ACTION_CLASSES)))
    y = (rng.random(true_logit.shape) < sigmoid(true_logit)).astype(np.float32)
    # Shifted and overconfident logits
    shifted = true_logit * 2.5 + 1.8
    mask = np.ones_like(y, dtype=bool)
    mask[:, 5] = False  # Masked out

    scales, biases = fit_platt_scaling(shifted, y, mask)
    assert scales[5] == pytest.approx(1.0)
    assert biases[5] == pytest.approx(0.0)
    assert np.all(scales[:5] > 0.0)
    assert np.all(scales[:5] < 0.8)
    assert np.all(biases[:5] < -0.3)

    p_before = sigmoid(shifted)
    p_after = apply_platt_scaling(shifted, scales, biases)
    assert masked_brier_score(y, p_after, mask) < masked_brier_score(y, p_before, mask)
    assert expected_calibration_error(y, p_after, mask) < expected_calibration_error(y, p_before, mask)

    summ = calibration_summary(y, p_after, mask)
    assert summ["per_class"]["other_strike"]["nll"] is None
    assert summ["nll"] > 0.0


def test_temporal_iou_cases():
    assert temporal_iou(0, 10, 10, 20) == pytest.approx(0.0)
    assert temporal_iou(0, 10, 15, 25) == pytest.approx(0.0)
    assert temporal_iou(0, 10, 0, 10) == pytest.approx(1.0)
    assert temporal_iou(0, 10, 5, 15) == pytest.approx(5.0 / 15.0)
    assert temporal_iou(10, 10, 10, 10) == pytest.approx(0.0)


def test_sliding_window_samples_bounds_and_short_video():
    assert sliding_window_samples("r1", "f1", "p.jsonl", 10, 30.0, window_seconds=0.8) == []
    assert sliding_window_samples("r1", "f1", "p.jsonl", 0, 30.0) == []

    wins = sliding_window_samples("r1", "f1", "p.jsonl", 60, 30.0, window_seconds=0.8, stride_seconds=0.2)
    # window_frames=24, stride=6 -> starts: 0, 6, 12, 18, 24, 30, 36 (7 starts * 2 fighters = 14)
    assert len(wins) == 14
    assert wins[0]["start_frame"] == 0 and wins[0]["end_frame"] == 23
    assert wins[-1]["end_frame"] == 59
    assert {w["attacker"] for w in wins} == {"1", "2"}


def test_temporal_nms_1d_suppresses_duplicates_and_preserves_independent():
    thr = np.full(len(ACTION_CLASSES), 0.5, dtype=np.float32)
    windows = [
        # Fighter 1 punch_head cluster (peak at start=12)
        {"round_id": "r1", "fight_id": "f1", "fighter_id": "1", "start_frame": 6, "end_frame": 29, "fps": 30.0, "probabilities": _probs("punch_head", 0.65)},
        {"round_id": "r1", "fight_id": "f1", "fighter_id": "1", "start_frame": 12, "end_frame": 35, "fps": 30.0, "probabilities": _probs("punch_head", 0.92)},
        {"round_id": "r1", "fight_id": "f1", "fighter_id": "1", "start_frame": 18, "end_frame": 41, "fps": 30.0, "probabilities": _probs("punch_head", 0.70)},
        # Fighter 2 simultaneous punch_head (must be kept!)
        {"round_id": "r1", "fight_id": "f1", "fighter_id": "2", "start_frame": 12, "end_frame": 35, "fps": 30.0, "probabilities": _probs("punch_head", 0.80)},
        # Fighter 1 simultaneous kick_leg (kept in class-specific mode, suppressed in class-agnostic)
        {"round_id": "r1", "fight_id": "f1", "fighter_id": "1", "start_frame": 12, "end_frame": 35, "fps": 30.0, "probabilities": _probs("kick_leg", 0.75)},
        # Fighter 1 later punch_head far apart (must be kept!)
        {"round_id": "r1", "fight_id": "f1", "fighter_id": "1", "start_frame": 60, "end_frame": 83, "fps": 30.0, "probabilities": _probs("punch_head", 0.85)},
        # Low pose coverage window (must be dropped)
        {"round_id": "r1", "fight_id": "f1", "fighter_id": "1", "start_frame": 120, "end_frame": 143, "fps": 30.0, "pose_coverage": 0.2, "probabilities": _probs("punch_head", 0.99)},
    ]

    raw = window_detections_to_events(windows, thr, minimum_pose_coverage=0.5)
    assert len(raw) == 6

    kept = temporal_nms_1d(windows, thr, iou_threshold=0.3, minimum_pose_coverage=0.5)
    assert len(kept) == 4
    f1_ph = [e for e in kept if e["fighter_id"] == "1" and e["label"] == "punch_head"]
    assert len(f1_ph) == 2
    assert f1_ph[0]["start_frame"] == 12
    assert f1_ph[0]["score"] == pytest.approx(0.92)
    assert f1_ph[0]["window_count"] == 3
    assert f1_ph[1]["start_frame"] == 60

    kept_agnostic = temporal_nms_1d(
        windows, thr, iou_threshold=0.3, minimum_pose_coverage=0.5, class_agnostic_per_fighter=True,
    )
    assert len(kept_agnostic) == 3

    assert temporal_nms_1d([], thr) == []


def test_temporal_nms_1d_min_gap_seconds():
    thr = np.full(len(ACTION_CLASSES), 0.5, dtype=np.float32)
    windows = [
        {"round_id": "r1", "fight_id": "f1", "fighter_id": "1", "start_frame": 0, "end_frame": 11, "fps": 30.0, "probabilities": _probs("punch_head", 0.9)},
        # Disjoint frames, but center distance = 12 frames = 0.4s <= min_gap_seconds=0.5s
        {"round_id": "r1", "fight_id": "f1", "fighter_id": "1", "start_frame": 12, "end_frame": 23, "fps": 30.0, "probabilities": _probs("punch_head", 0.7)},
    ]
    assert len(temporal_nms_1d(windows, thr, iou_threshold=0.9, min_gap_seconds=0.0)) == 2
    assert len(temporal_nms_1d(windows, thr, iou_threshold=0.9, min_gap_seconds=0.5)) == 1


def test_match_and_evaluate_events_with_coverage_mask():
    samples = [
        {"sample_id": "a1", "sample_type": "positive_action", "round_id": "r1", "fight_id": "f1", "attacker": "1", "start_frame": 10, "end_frame": 33, "target_labels": ["punch_head"]},
        {"sample_id": "a2", "sample_type": "positive_action", "round_id": "r1", "fight_id": "f1", "attacker": "2", "start_frame": 100, "end_frame": 123, "target_labels": ["kick_leg"]},
        {"sample_id": "n1", "sample_type": "confirmed_no_strike", "round_id": "r1", "fight_id": "f1", "attacker": "1", "start_frame": 34, "end_frame": 200, "target_labels": []},
    ]
    gt = build_ground_truth_events(samples)
    assert len(gt) == 2
    cov = build_covered_intervals(samples)
    assert is_frame_covered(150, cov[("r1", "1")])
    assert not is_frame_covered(500, cov[("r1", "1")])

    preds = [
        # TP for a1
        {"round_id": "r1", "fight_id": "f1", "fighter_id": "1", "label": "punch_head", "start_frame": 12, "end_frame": 35, "center_frame": 23.5, "score": 0.9},
        # Duplicate of a1 -> FP (one-to-one matching)
        {"round_id": "r1", "fight_id": "f1", "fighter_id": "1", "label": "punch_head", "start_frame": 14, "end_frame": 37, "center_frame": 25.5, "score": 0.7},
        # Covered FP
        {"round_id": "r1", "fight_id": "f1", "fighter_id": "1", "label": "punch_head", "start_frame": 140, "end_frame": 163, "center_frame": 151.5, "score": 0.6},
        # Uncovered FP (excluded when covered_intervals is passed)
        {"round_id": "r1", "fight_id": "f1", "fighter_id": "1", "label": "kick_leg", "start_frame": 500, "end_frame": 523, "center_frame": 511.5, "score": 0.8},
    ]

    pred_tp, gt_matched = match_events(preds, gt, iou_threshold=0.1)
    assert pred_tp == [True, False, False, False]
    assert gt_matched == [True, False]

    res_strict = evaluate_event_detections(preds, gt, round_durations_minutes={"r1": 2.0}, iou_threshold=0.1, compute_ap=True)
    assert res_strict["tp"] == 1
    assert res_strict["fp"] == 3
    assert res_strict["fn"] == 1
    assert res_strict["total_fp_per_min"] == pytest.approx(1.5)
    assert res_strict["classes"]["punch_head"]["precision"] == pytest.approx(1.0 / 3.0)
    assert res_strict["classes"]["punch_head"]["recall"] == pytest.approx(1.0)
    assert res_strict["classes"]["punch_head"]["event_ap"] == pytest.approx(1.0)
    assert res_strict["per_fight"]["f1"]["fp_per_min"] == pytest.approx(1.5)

    res_cov = evaluate_event_detections(preds, gt, round_durations_minutes={"r1": 2.0}, covered_intervals=cov, iou_threshold=0.1)
    assert res_cov["tp"] == 1
    assert res_cov["fp"] == 2
    assert res_cov["fn"] == 1
    assert res_cov["total_fp_per_min"] == pytest.approx(1.0)
    assert res_cov["covered_only"] is True


def test_optimize_f1_thresholds_no_boundary_clipping():
    # Class 0: optimal threshold is very low (~0.02, below 0.05)
    # Class 1: optimal threshold is very high (~0.98, above 0.95)
    # Class 5: masked out -> fallback 0.5
    n = 10
    y = np.zeros((n, len(ACTION_CLASSES)), dtype=np.float32)
    p = np.zeros((n, len(ACTION_CLASSES)), dtype=np.float32)
    m = np.ones((n, len(ACTION_CLASSES)), dtype=bool)
    m[:, 5] = False

    y[:, 0] = [0, 0, 0, 0, 0, 0, 0, 1, 1, 1]
    p[:, 0] = [0.001, 0.002, 0.005, 0.008, 0.01, 0.012, 0.015, 0.02, 0.025, 0.03]

    y[:, 1] = [0, 0, 0, 0, 0, 0, 0, 1, 1, 1]
    p[:, 1] = [0.90, 0.92, 0.94, 0.95, 0.96, 0.965, 0.97, 0.98, 0.985, 0.99]

    thr = optimize_f1_thresholds(y, p, m)
    assert thr[0] == pytest.approx(0.02)
    assert thr[1] == pytest.approx(0.98)
    assert thr[5] == pytest.approx(0.5)


def test_average_calibrated_fold_probs_and_explicit_logits_summary():
    z0 = np.array([[4.0, -2.0, 0.0, -1.0, 2.0, -3.0]], dtype=np.float32)
    z1 = np.array([[-2.0, 1.0, 0.5, -1.0, 2.0, -3.0]], dtype=np.float32)
    temps = np.full(len(ACTION_CLASSES), 2.0, dtype=np.float32)
    p_avg = average_calibrated_fold_probs([z0, z1], temperatures=temps)
    p_expected = 0.5 * (apply_temperature_scaling(z0, temps) + apply_temperature_scaling(z1, temps))
    np.testing.assert_allclose(p_avg, p_expected, atol=1e-6)

    a = np.full(len(ACTION_CLASSES), 0.7, dtype=np.float32)
    b = np.full(len(ACTION_CLASSES), -2.5, dtype=np.float32)
    p_platt_avg = average_calibrated_fold_probs([z0, z1], platt_scales=a, platt_biases=b)
    p_platt_exp = 0.5 * (apply_platt_scaling(z0, a, b) + apply_platt_scaling(z1, a, b))
    np.testing.assert_allclose(p_platt_avg, p_platt_exp, atol=1e-6)

    with pytest.raises(ValueError):
        average_calibrated_fold_probs([])

    y = np.array([[1.0, 0.0, 1.0, 0.0, 1.0, 0.0]], dtype=np.float32)
    m = np.ones_like(y, dtype=bool)
    summ = calibration_summary(y, sigmoid(z0), m, logits=z0)
    assert summ["nll"] == pytest.approx(masked_nll(z0, y, m))


def test_compute_event_map_at_iou_threshold_independent():
    gt = [
        {"round_id": "r1", "fight_id": "f1", "fighter_id": "1", "label": "punch_head", "start_frame": 10, "end_frame": 33, "center_frame": 21.5},
        {"round_id": "r1", "fight_id": "f1", "fighter_id": "1", "label": "punch_head", "start_frame": 100, "end_frame": 123, "center_frame": 111.5},
    ]
    windows = [
        {"round_id": "r1", "fight_id": "f1", "fighter_id": "1", "start_frame": 10, "end_frame": 33, "fps": 30.0, "probabilities": _probs("punch_head", 0.9)},
        # Lower-scoring TP that would be missed by a 0.5 threshold but captured by score_floor=0.05
        {"round_id": "r1", "fight_id": "f1", "fighter_id": "1", "start_frame": 100, "end_frame": 123, "fps": 30.0, "probabilities": _probs("punch_head", 0.15)},
    ]
    res_map = compute_event_map_at_iou(windows, gt, score_floor=0.05, nms_iou_threshold=0.3, match_iou_threshold=0.1)
    assert res_map["per_class_event_ap"]["punch_head"] == pytest.approx(1.0)
    assert res_map["primary_macro_event_map"] == pytest.approx(1.0)

    # Compare against operating-point threshold=0.5 (misses second TP -> AP=0.5)
    thr = np.full(len(ACTION_CLASSES), 0.5, dtype=np.float32)
    kept = temporal_nms_1d(windows, thr, iou_threshold=0.3)
    res_op = evaluate_event_detections(kept, gt, round_durations_minutes={"r1": 1.0}, iou_threshold=0.1, compute_ap=True)
    assert res_op["classes"]["punch_head"]["event_ap"] == pytest.approx(0.5)
