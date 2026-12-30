"""Mission 5: OOF probability calibration + continuous 1D temporal NMS event evaluation.

Zero test peeking:
  - Calibration (temperature scaling & Platt scaling) and decision thresholds are
    fit strictly on out-of-fold (OOF) validation folds (folds 0, 1, 2).
  - Leave-one-fold-out (LOFO) cross-calibration is also reported to confirm the
    calibration parameters do not overfit OOF validation.
  - Locked test gate (n=6,951) and full 8-round continuous sliding-window evaluation
    (adesanya_pereira_1 R1-R5 + topuria_holloway R1-R3) are evaluated using only
    frozen OOF parameters (oracle thresholds are labeled strictly as diagnostic).

Outputs:
  - outputs/action-recognition-v6-test-gate/mission5_event_eval.json
  - output/reports/mission5_event_eval.md
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ufc_tracker.action_recognition.contracts import ACTION_CLASSES, PRIMARY_ACTION_CLASSES
from ufc_tracker.action_recognition.event_eval import (
    apply_platt_scaling,
    apply_temperature_scaling,
    average_calibrated_fold_probs,
    build_covered_intervals,
    build_ground_truth_events,
    calibration_summary,
    compute_event_map_at_iou,
    evaluate_event_detections,
    fit_platt_scaling,
    fit_temperature_scaling,
    optimize_f1_thresholds,
    sigmoid,
    sliding_window_samples,
    temporal_nms_1d,
    window_detections_to_events,
)
from ufc_tracker.action_recognition.features import PoseFeatureSpec, _extract_indexed_sequence, _jsonl, _record_index
from ufc_tracker.action_recognition.metrics import multilabel_metrics
from ufc_tracker.action_recognition.models import build_torch_model
from ufc_tracker.action_recognition.training import read_samples

ROOT = Path("c:/Users/Cristian/Documents/UFC TRACKER")
DATASET_PATH = ROOT / "data/processed/datasets/action_recognition_v6/samples.jsonl"
GATE_DIR = ROOT / "outputs/action-recognition-v6-test-gate"
CONFORMER_BASE = ROOT / "outputs/action-recognition-v6-m3-conformer-neg10"
NEG10_BASE = ROOT / "outputs/action-recognition-v6-m3-hardneg-neg10"
OUT_JSON = GATE_DIR / "mission5_event_eval.json"
OUT_MD = ROOT / "output/reports/mission5_event_eval.md"

CONFORMER_DIRS = [
    CONFORMER_BASE / "v6_m3_conformer_neg10",
    CONFORMER_BASE / "v6_m3_conformer_neg10_fold1_fold1",
    CONFORMER_BASE / "v6_m3_conformer_neg10_fold2_fold2",
]
TCN_DIRS = [
    NEG10_BASE / "v6_m3_attentive_tcn_neg10",
    NEG10_BASE / "v6_m3_attentive_tcn_neg10_fold1_fold1",
    NEG10_BASE / "v6_m3_attentive_tcn_neg10_fold2_fold2",
]

STRIDE_SECONDS = 0.2
WINDOW_SECONDS = 0.8
NMS_IOU_THRESHOLD = 0.3
NMS_MIN_GAP_SECONDS = 0.35
MIN_POSE_COVERAGE = 0.0  # Keep consistent with window-level eval; report coverage diagnostics separately


def load_model(ckpt_path: Path, device: torch.device) -> tuple[torch.nn.Module, int]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    fdim = int(ckpt["feature_dim"])
    model = build_torch_model(ckpt["name"], fdim, len(ckpt["classes"]), **ckpt["parameters"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, fdim


def predict_logits(
    models: list[tuple[torch.nn.Module, int]],
    px: np.ndarray,
    pfm: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    """Return mean raw logits across models with shape [N, C]."""
    all_logits = []
    for model, fdim in models:
        chunks = []
        with torch.no_grad():
            for start in range(0, len(px), batch_size):
                bx = torch.from_numpy(px[start:start + batch_size, :, :fdim]).to(device)
                bm = torch.from_numpy(pfm[start:start + batch_size]).to(device)
                chunks.append(model(bx, bm).cpu().numpy())
        all_logits.append(np.concatenate(chunks, axis=0))
    return np.mean(np.stack(all_logits, axis=0), axis=0).astype(np.float32)


def predict_per_model_logits(
    models: list[tuple[torch.nn.Module, int]],
    px: np.ndarray,
    pfm: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> list[np.ndarray]:
    outputs = []
    for model, fdim in models:
        chunks = []
        with torch.no_grad():
            for start in range(0, len(px), batch_size):
                bx = torch.from_numpy(px[start:start + batch_size, :, :fdim]).to(device)
                bm = torch.from_numpy(pfm[start:start + batch_size]).to(device)
                chunks.append(model(bx, bm).cpu().numpy())
        outputs.append(np.concatenate(chunks, axis=0).astype(np.float32))
    return outputs


def load_val_thr(report_path: Path) -> np.ndarray:
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    t = rep.get("metrics", {}).get("thresholds") or rep.get("thresholds")
    return np.asarray([float(t[c]) for c in ACTION_CLASSES], dtype=np.float32)


def collect_oof_data(
    samples: list[dict[str, Any]],
    models_conf: list[tuple[torch.nn.Module, int]],
    models_tcn: list[tuple[torch.nn.Module, int]],
    device: torch.device,
) -> dict[str, Any]:
    """Collect OOF validation logits, probabilities, targets, and masks for folds 0, 1, 2."""
    val_ids_by_fold: dict[int, set[str]] = defaultdict(set)
    for s in samples:
        if s.get("split") == "development" and s.get("development_fold") in (0, 1, 2):
            val_ids_by_fold[int(s["development_fold"])].add(s["sample_id"])

    z_conf_list, z_tcn_list, y_list, m_list, fold_list = [], [], [], [], []
    per_fold_metrics = {}
    for fold in (0, 1, 2):
        cache_dir = NEG10_BASE / f"fold{fold}_features"
        meta = json.loads((cache_dir / "pose_features.json").read_text(encoding="utf-8"))
        sample_ids = meta["sample_ids"]
        val_set = val_ids_by_fold[fold]
        idx = np.asarray([i for i, sid in enumerate(sample_ids) if sid in val_set], dtype=np.int64)
        with np.load(cache_dir / "pose_features.npz", allow_pickle=False) as arr:
            fx = arr["features"][idx]
            fm = arr["frame_mask"][idx, :, 0]
            yt = arr["target"][idx].astype(np.float32)
            mt = arr["target_mask"][idx].astype(bool)

        zc = predict_logits([models_conf[fold]], fx, fm, device)
        zt = predict_logits([models_tcn[fold]], fx, fm, device)
        thr_c = load_val_thr(CONFORMER_DIRS[fold] / "report.json")
        thr_t = load_val_thr(TCN_DIRS[fold] / "report.json")

        met_c = multilabel_metrics(yt, sigmoid(zc), mt, thr_c)
        met_t = multilabel_metrics(yt, sigmoid(zt), mt, thr_t)
        per_fold_metrics[f"fold{fold}"] = {
            "val_samples": int(len(idx)),
            "conformer_f1": float(met_c["primary_macro_f1"]),
            "conformer_ap": float(met_c["primary_macro_average_precision"]),
            "tcn_f1": float(met_t["primary_macro_f1"]),
            "tcn_ap": float(met_t["primary_macro_average_precision"]),
        }
        print(
            f"[OOF fold{fold}] n={len(idx):4d} | conformer F1={met_c['primary_macro_f1']:.4f} AP={met_c['primary_macro_average_precision']:.4f} | "
            f"tcn F1={met_t['primary_macro_f1']:.4f} AP={met_t['primary_macro_average_precision']:.4f}",
            flush=True,
        )
        z_conf_list.append(zc)
        z_tcn_list.append(zt)
        y_list.append(yt)
        m_list.append(mt)
        fold_list.append(np.full(len(idx), fold, dtype=np.int32))

    return {
        "z_conf": np.concatenate(z_conf_list, axis=0),
        "z_tcn": np.concatenate(z_tcn_list, axis=0),
        "y": np.concatenate(y_list, axis=0),
        "m": np.concatenate(m_list, axis=0),
        "folds": np.concatenate(fold_list, axis=0),
        "per_fold": per_fold_metrics,
    }


def evaluate_calibration_suite(
    name: str,
    z_oof: np.ndarray,
    y_oof: np.ndarray,
    m_oof: np.ndarray,
    folds_oof: np.ndarray,
    z_test_list: list[np.ndarray],
    p_test_mean_prob: np.ndarray,
    thr_mean_fold_oof: np.ndarray,
    y_test: np.ndarray,
    m_test: np.ndarray,
    *,
    extra_per_fold_temp_probs: np.ndarray | None = None,
    extra_per_fold_platt_probs: np.ndarray | None = None,
    extra_oof_temp_probs: np.ndarray | None = None,
    extra_oof_platt_probs: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit Temperature & Platt scaling strictly on OOF and evaluate on locked test.

    Uses exact PR-curve F1 thresholds (optimize_f1_thresholds) with zero [0.05, 0.95]
    boundary clipping, and evaluates BOTH mean-logit calibration and per-fold
    calibration before probability averaging (preserving ensemble AP).
    """
    z_test = np.mean(np.stack(z_test_list, axis=0), axis=0).astype(np.float32)
    p_oof_raw = sigmoid(z_oof)
    thr_oof_pooled = optimize_f1_thresholds(y_oof, p_oof_raw, m_oof)

    # Temperature scaling fit on pooled OOF
    temps = fit_temperature_scaling(z_oof, y_oof, m_oof)
    p_oof_temp = apply_temperature_scaling(z_oof, temps) if extra_oof_temp_probs is None else extra_oof_temp_probs
    thr_oof_temp = optimize_f1_thresholds(y_oof, p_oof_temp, m_oof)
    p_test_temp_ml = apply_temperature_scaling(z_test, temps)
    p_test_temp_pf = (
        average_calibrated_fold_probs(z_test_list, temperatures=temps)
        if extra_per_fold_temp_probs is None
        else extra_per_fold_temp_probs
    )

    # Platt scaling fit on pooled OOF
    platt_a, platt_b = fit_platt_scaling(z_oof, y_oof, m_oof)
    p_oof_platt = apply_platt_scaling(z_oof, platt_a, platt_b) if extra_oof_platt_probs is None else extra_oof_platt_probs
    thr_oof_platt = optimize_f1_thresholds(y_oof, p_oof_platt, m_oof)
    p_test_platt_ml = apply_platt_scaling(z_test, platt_a, platt_b)
    p_test_platt_pf = (
        average_calibrated_fold_probs(z_test_list, platt_scales=platt_a, platt_biases=platt_b)
        if extra_per_fold_platt_probs is None
        else extra_per_fold_platt_probs
    )

    # Leave-one-fold-out (LOFO) cross-calibration sanity check (no overfitting on OOF)
    lofo_temp_p = np.zeros_like(p_oof_raw)
    lofo_platt_p = np.zeros_like(p_oof_raw)
    for f in (0, 1, 2):
        tr = folds_oof != f
        va = folds_oof == f
        t_f = fit_temperature_scaling(z_oof[tr], y_oof[tr], m_oof[tr])
        lofo_temp_p[va] = apply_temperature_scaling(z_oof[va], t_f)
        a_f, b_f = fit_platt_scaling(z_oof[tr], y_oof[tr], m_oof[tr])
        lofo_platt_p[va] = apply_platt_scaling(z_oof[va], a_f, b_f)

    # Metrics on locked test (zero test peeking!)
    p_test_mean_logit = sigmoid(z_test)
    oracle_thr = optimize_f1_thresholds(y_test, p_test_mean_prob, m_test)

    met_baseline = multilabel_metrics(y_test, p_test_mean_prob, m_test, thr_mean_fold_oof)
    met_logit_pooled = multilabel_metrics(y_test, p_test_mean_logit, m_test, thr_oof_pooled)
    met_temp_ml = multilabel_metrics(y_test, p_test_temp_ml, m_test, thr_oof_temp)
    met_temp_pf = multilabel_metrics(y_test, p_test_temp_pf, m_test, thr_oof_temp)
    met_platt_ml = multilabel_metrics(y_test, p_test_platt_ml, m_test, thr_oof_platt)
    met_platt_pf = multilabel_metrics(y_test, p_test_platt_pf, m_test, thr_oof_platt)
    met_oracle = multilabel_metrics(y_test, p_test_mean_prob, m_test, oracle_thr)

    cal_oof = {
        "raw": calibration_summary(y_oof, p_oof_raw, m_oof, logits=z_oof),
        "temp_lofo": calibration_summary(y_oof, lofo_temp_p, m_oof),
        "platt_lofo": calibration_summary(y_oof, lofo_platt_p, m_oof),
    }
    cal_test = {
        "raw_mean_prob": calibration_summary(y_test, p_test_mean_prob, m_test),
        "raw_mean_logit": calibration_summary(y_test, p_test_mean_logit, m_test, logits=z_test),
        "temperature_mean_logit": calibration_summary(y_test, p_test_temp_ml, m_test),
        "temperature_per_fold_prob_avg": calibration_summary(y_test, p_test_temp_pf, m_test),
        "platt_mean_logit": calibration_summary(y_test, p_test_platt_ml, m_test),
        "platt_per_fold_prob_avg": calibration_summary(y_test, p_test_platt_pf, m_test),
    }

    # Prior shift diagnostic (pos rate in OOF vs test)
    prior_shift = {}
    for c_idx, c in enumerate(ACTION_CLASSES):
        oof_rate = float(y_oof[m_oof[:, c_idx], c_idx].mean()) if m_oof[:, c_idx].any() else None
        test_rate = float(y_test[m_test[:, c_idx], c_idx].mean()) if m_test[:, c_idx].any() else None
        ratio = (oof_rate / test_rate) if (oof_rate is not None and test_rate and test_rate > 0) else None
        prior_shift[c] = {
            "oof_pos_rate": oof_rate,
            "test_pos_rate": test_rate,
            "oof_to_test_ratio": ratio,
        }

    return {
        "model": name,
        "parameters": {
            "temperatures": {c: float(temps[i]) for i, c in enumerate(ACTION_CLASSES)},
            "platt_scales": {c: float(platt_a[i]) for i, c in enumerate(ACTION_CLASSES)},
            "platt_biases": {c: float(platt_b[i]) for i, c in enumerate(ACTION_CLASSES)},
            "thr_mean_fold_oof": {c: float(thr_mean_fold_oof[i]) for i, c in enumerate(ACTION_CLASSES)},
            "thr_oof_pooled_raw": {c: float(thr_oof_pooled[i]) for i, c in enumerate(ACTION_CLASSES)},
            "thr_oof_temp": {c: float(thr_oof_temp[i]) for i, c in enumerate(ACTION_CLASSES)},
            "thr_oof_platt": {c: float(thr_oof_platt[i]) for i, c in enumerate(ACTION_CLASSES)},
            "thr_oracle_diag": {c: float(oracle_thr[i]) for i, c in enumerate(ACTION_CLASSES)},
        },
        "oof_calibration": cal_oof,
        "test_calibration": cal_test,
        "test_metrics": {
            "baseline_mean_prob_mean_fold_thr": met_baseline,
            "mean_logit_pooled_oof_thr": met_logit_pooled,
            "temperature_mean_logit_oof_thr": met_temp_ml,
            "temperature_per_fold_prob_avg_oof_thr": met_temp_pf,
            "platt_mean_logit_oof_thr": met_platt_ml,
            "platt_per_fold_prob_avg_oof_thr": met_platt_pf,
            "oracle_diag_non_gating": met_oracle,
        },
        "prior_shift_oof_vs_test": prior_shift,
        "_artifacts": {
            "temps": temps,
            "platt_a": platt_a,
            "platt_b": platt_b,
            "thr_mean_fold_oof": thr_mean_fold_oof,
            "thr_oof_pooled": thr_oof_pooled,
            "thr_oof_temp": thr_oof_temp,
            "thr_oof_platt": thr_oof_platt,
        },
    }


def extract_and_score_continuous_rounds(
    test_samples: list[dict[str, Any]],
    models_conf: list[tuple[torch.nn.Module, int]],
    models_tcn: list[tuple[torch.nn.Module, int]],
    device: torch.device,
) -> tuple[list[dict[str, Any]], dict[str, float], list[np.ndarray], list[np.ndarray]]:
    """Run sliding-window extraction + GPU inference over all 8 locked test rounds.

    Returns per-fold single-model logits for both Conformer (3 folds) and TCN (3 folds)
    so per-fold calibration can be applied before probability averaging.
    """
    spec = PoseFeatureSpec(steps=32, context_seconds=0.8, version="biomechanics_v1")
    rounds_meta: dict[str, dict[str, Any]] = {}
    for s in test_samples:
        rid = s["round_id"]
        if rid not in rounds_meta:
            pose_path = s["pose_path"]
            pm = json.loads((ROOT / pose_path).with_name("pose_metrics.json").read_text(encoding="utf-8"))
            rounds_meta[rid] = {
                "round_id": rid,
                "fight_id": s["fight_id"],
                "pose_path": pose_path,
                "frame_count": int(pm["frame_count"]),
                "fps": float(pm["fps"]),
            }

    all_windows: list[dict[str, Any]] = []
    round_durations_minutes: dict[str, float] = {}
    conf_fold_chunks: list[list[np.ndarray]] = [[] for _ in models_conf]
    tcn_fold_chunks: list[list[np.ndarray]] = [[] for _ in models_tcn]

    for rid in sorted(rounds_meta):
        rm = rounds_meta[rid]
        fc, fps = rm["frame_count"], rm["fps"]
        round_durations_minutes[rid] = fc / fps / 60.0
        t_r = time.time()
        win_samples = sliding_window_samples(
            rid, rm["fight_id"], rm["pose_path"], fc, fps,
            window_seconds=WINDOW_SECONDS, stride_seconds=STRIDE_SECONDS,
        )
        index = _record_index(_jsonl(ROOT / rm["pose_path"]))
        seqs = [_extract_indexed_sequence(ws, index, spec) for ws in win_samples]
        fx = np.stack([seq["features"] for seq in seqs], axis=0)
        fm = np.stack([seq["frame_mask"][:, 0] for seq in seqs], axis=0)
        cov = np.asarray([float(seq["pose_coverage"]) for seq in seqs], dtype=np.float32)

        zc_list = predict_per_model_logits(models_conf, fx, fm, device)
        zt_list = predict_per_model_logits(models_tcn, fx, fm, device)
        for i, zc in enumerate(zc_list):
            conf_fold_chunks[i].append(zc)
        for i, zt in enumerate(zt_list):
            tcn_fold_chunks[i].append(zt)

        for ws, c_val in zip(win_samples, cov):
            all_windows.append({
                "round_id": ws["round_id"],
                "fight_id": ws["fight_id"],
                "fighter_id": ws["attacker"],
                "start_frame": ws["start_frame"],
                "end_frame": ws["end_frame"],
                "fps": ws["fps"],
                "pose_coverage": float(c_val),
            })
        print(
            f"[CONTINUOUS] {rid[-28:]:28s} | {fc:5d} frames ({fc/fps/60:.2f}m) | {len(win_samples):4d} windows | {time.time()-t_r:.1f}s",
            flush=True,
        )

    zc_folds = [np.concatenate(chunks, axis=0) for chunks in conf_fold_chunks]
    zt_folds = [np.concatenate(chunks, axis=0) for chunks in tcn_fold_chunks]
    return all_windows, round_durations_minutes, zc_folds, zt_folds


def attach_probs(windows: list[dict[str, Any]], probs: np.ndarray) -> list[dict[str, Any]]:
    return [{**w, "probabilities": probs[i]} for i, w in enumerate(windows)]


def run_event_eval_variant(
    windows: list[dict[str, Any]],
    probs: np.ndarray,
    thresholds: np.ndarray,
    gt_events: list[dict[str, Any]],
    round_durations: dict[str, float],
    covered_intervals: dict[tuple[str, str], list[tuple[int, int]]],
    *,
    use_nms: bool,
    minimum_pose_coverage: float = MIN_POSE_COVERAGE,
    iou_match_thresholds: tuple[float, ...] = (0.1, 0.25, 0.5),
    compute_full_map: bool = False,
) -> dict[str, Any]:
    w_probs = attach_probs(windows, probs)
    if use_nms:
        preds = temporal_nms_1d(
            w_probs, thresholds,
            iou_threshold=NMS_IOU_THRESHOLD,
            min_gap_seconds=NMS_MIN_GAP_SECONDS,
            minimum_pose_coverage=minimum_pose_coverage,
        )
    else:
        preds = window_detections_to_events(w_probs, thresholds, minimum_pose_coverage=minimum_pose_coverage)

    out: dict[str, Any] = {
        "use_nms": use_nms,
        "minimum_pose_coverage": float(minimum_pose_coverage),
        "num_predicted_events": len(preds),
        "strict": {},
        "covered_only": {},
    }
    for iou_t in iou_match_thresholds:
        key = f"iou_{iou_t:.2f}"
        rs = evaluate_event_detections(
            preds, gt_events,
            round_durations_minutes=round_durations,
            covered_intervals=None,
            iou_threshold=iou_t,
            compute_ap=False,
        )
        rc = evaluate_event_detections(
            preds, gt_events,
            round_durations_minutes=round_durations,
            covered_intervals=covered_intervals,
            iou_threshold=iou_t,
            compute_ap=False,
        )
        rs["primary_only_fp_per_min"] = float(sum(rs["classes"][c]["fp_per_min"] for c in PRIMARY_ACTION_CLASSES))
        rc["primary_only_fp_per_min"] = float(sum(rc["classes"][c]["fp_per_min"] for c in PRIMARY_ACTION_CLASSES))
        out["strict"][key] = rs
        out["covered_only"][key] = rc

    if compute_full_map and use_nms:
        map_strict = compute_event_map_at_iou(
            w_probs, gt_events,
            score_floor=0.02,
            nms_iou_threshold=NMS_IOU_THRESHOLD,
            nms_min_gap_seconds=NMS_MIN_GAP_SECONDS,
            minimum_pose_coverage=minimum_pose_coverage,
            covered_intervals=None,
            match_iou_threshold=0.1,
        )
        map_cov = compute_event_map_at_iou(
            w_probs, gt_events,
            score_floor=0.02,
            nms_iou_threshold=NMS_IOU_THRESHOLD,
            nms_min_gap_seconds=NMS_MIN_GAP_SECONDS,
            minimum_pose_coverage=minimum_pose_coverage,
            covered_intervals=covered_intervals,
            match_iou_threshold=0.1,
        )
        out["strict"]["iou_0.10"]["primary_macro_event_map"] = map_strict["primary_macro_event_map"]
        out["covered_only"]["iou_0.10"]["primary_macro_event_map"] = map_cov["primary_macro_event_map"]
        out["full_map_at_0.10"] = {"strict": map_strict, "covered_only": map_cov}
    return out


def format_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# Misión 5 — Calibración OOF y Evaluación Continua por Eventos (NMS 1D Temporal)",
        "",
        f"- **Fecha / duración ejecución:** `{report['elapsed_seconds']:.1f} s` (`device={report['device']}`)",
        f"- **Test fijo:** `adesanya_pereira_1` (R1–R5) + `topuria_holloway` (R1–R3), `n={report['test_samples']}` ventanas, `{report['continuous_config']['total_duration_minutes']:.2f}` min continuos (`{report['continuous_config']['total_windows']}` ventanas deslizantes, `window={report['continuous_config']['window_seconds']}s`, `stride={report['continuous_config']['stride_seconds']}s`).",
        "- **Política anti-leakage:** Calibración (Temperature / Platt) y umbrales ajustados **estrictamente en OOF** (folds 0, 1, 2). *Oracle* se incluye solo como referencia diagnóstica.",
        "",
        "## 1. Calibración OOF en Test Fijo (`n=6,951`)",
        "",
        "| Modelo / Método | Primary AP | Primary F1 | All-Class F1 | NLL (test) | Brier (test) | ECE (test) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for model_key in ("v6_conformer_neg10_3f", "v6_tcn_conformer_neg10_6ckpt"):
        suite = report["calibration"][model_key]
        tm = suite["test_metrics"]
        tc = suite["test_calibration"]
        rows = [
            (f"`{model_key}` raw mean prob (mean fold OOF thr)", tm["baseline_mean_prob_mean_fold_thr"], tc["raw_mean_prob"]),
            (f"`{model_key}` raw mean logit (exact pooled OOF thr)", tm["mean_logit_pooled_oof_thr"], tc["raw_mean_logit"]),
            (f"`{model_key}` Temp scaling (mean logit, exact OOF thr)", tm["temperature_mean_logit_oof_thr"], tc["temperature_mean_logit"]),
            (f"`{model_key}` **Temp scaling (per-fold prob avg, exact OOF thr)**", tm["temperature_per_fold_prob_avg_oof_thr"], tc["temperature_per_fold_prob_avg"]),
            (f"`{model_key}` Platt scaling (mean logit, exact OOF thr)", tm["platt_mean_logit_oof_thr"], tc["platt_mean_logit"]),
            (f"`{model_key}` **Platt scaling (per-fold prob avg, exact OOF thr)**", tm["platt_per_fold_prob_avg_oof_thr"], tc["platt_per_fold_prob_avg"]),
            (f"`{model_key}` *(oracle diag, no gating)*", tm["oracle_diag_non_gating"], tc["raw_mean_prob"]),
        ]
        for label, m, c in rows:
            lines.append(
                f"| {label} | {m['primary_macro_average_precision']:.4f} | **{m['primary_macro_f1']:.4f}** | "
                f"{m['all_class_macro_f1']:.4f} | {c['nll']:.4f} | {c['brier']:.4f} | {c['ece']:.4f} |"
            )

    lines.extend([
        "",
        "### Shift de Prior OOF vs Test (`v6-conformer-neg10`) y Umbrales Exactos (sin clipping `[0.05, 0.95]`)",
        "",
        "| Clase | Tasa pos. OOF | Tasa pos. Test | Ratio OOF/Test | Temp `T` | `thr_temp` | Platt `(a, b)` | `thr_platt` |",
        "|---|---:|---:|---:|---:|---:|---|---:|",
    ])
    conf_suite = report["calibration"]["v6_conformer_neg10_3f"]
    for c in ACTION_CLASSES:
        ps = conf_suite["prior_shift_oof_vs_test"][c]
        temp = conf_suite["parameters"]["temperatures"][c]
        tt = conf_suite["parameters"]["thr_oof_temp"][c]
        pa = conf_suite["parameters"]["platt_scales"][c]
        pb = conf_suite["parameters"]["platt_biases"][c]
        tp = conf_suite["parameters"]["thr_oof_platt"][c]
        ratio_str = f"{ps['oof_to_test_ratio']:.2f}x" if ps["oof_to_test_ratio"] is not None else "—"
        lines.append(
            f"| `{c}` | {ps['oof_pos_rate']:.4f} | {ps['test_pos_rate']:.4f} | {ratio_str} | {temp:.3f} | {tt:.4f} | `({pa:.3f}, {pb:+.3f})` | {tp:.4f} |"
        )

    lines.extend([
        "",
        "## 2. Evaluación Continua de Punta a Punta (8 rondas completas, `IoU >= 0.10`)",
        "",
        "> `Event mAP@0.1` se calcula con **umbral independiente** (`score_floor=0.02` + NMS 1D). `FP/min (prim.)` excluye `other_strike` (`support=1`).",
        "",
        "### Estricta (todos los frames, cota conservadora de FP/min)",
        "",
        "| Variante | Pred. Events | Primary Event F1 | Event mAP@0.1 | P | R | FP/min (total) | FP/min (prim.) | AP1 FP/min | TH FP/min |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    ev_order = [
        ("conformer_raw_no_nms", "Conformer raw **sin NMS**"),
        ("conformer_raw_nms", "Conformer raw **+ NMS 1D**"),
        ("conformer_temp_pf_nms", "Conformer Temp (per-fold) **+ NMS 1D**"),
        ("conformer_platt_pf_nms", "Conformer Platt (per-fold) **+ NMS 1D**"),
        ("combo_raw_nms", "TCN+Conformer (6ckpt) raw **+ NMS 1D**"),
        ("combo_platt_pf_nms", "TCN+Conformer (6ckpt) Platt (per-fold) **+ NMS 1D**"),
    ]
    for key, label in ev_order:
        res = report["continuous_event_eval"][key]["strict"]["iou_0.10"]
        ap = f"{res['primary_macro_event_map']:.4f}" if res.get("primary_macro_event_map") is not None else "—"
        fp_ap = res["per_fight"].get("adesanya_pereira_1", {}).get("fp_per_min", 0.0)
        fp_th = res["per_fight"].get("topuria_holloway", {}).get("fp_per_min", 0.0)
        lines.append(
            f"| {label} | {res['total_predicted_events']} | **{res['primary_macro_event_f1']:.4f}** | {ap} | "
            f"{res['primary_macro_event_precision']:.4f} | {res['primary_macro_event_recall']:.4f} | "
            f"**{res['total_fp_per_min']:.2f}** | {res['primary_only_fp_per_min']:.2f} | {fp_ap:.2f} | {fp_th:.2f} |"
        )

    lines.extend([
        "",
        "### Región Cubierta / Anotada (excluye huecos sin etiqueta)",
        "",
        "| Variante | Pred. Events | Primary Event F1 | Event mAP@0.1 | P | R | FP/min (total) | FP/min (prim.) | AP1 FP/min | TH FP/min |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for key, label in ev_order:
        res = report["continuous_event_eval"][key]["covered_only"]["iou_0.10"]
        ap = f"{res['primary_macro_event_map']:.4f}" if res.get("primary_macro_event_map") is not None else "—"
        fp_ap = res["per_fight"].get("adesanya_pereira_1", {}).get("fp_per_min", 0.0)
        fp_th = res["per_fight"].get("topuria_holloway", {}).get("fp_per_min", 0.0)
        lines.append(
            f"| {label} | {res['total_predicted_events']} | **{res['primary_macro_event_f1']:.4f}** | {ap} | "
            f"{res['primary_macro_event_precision']:.4f} | {res['primary_macro_event_recall']:.4f} | "
            f"**{res['total_fp_per_min']:.2f}** | {res['primary_only_fp_per_min']:.2f} | {fp_ap:.2f} | {fp_th:.2f} |"
        )

    lines.extend([
        "",
        "### Desglose por Clase — `v6-conformer-neg10` Raw + NMS 1D vs Platt (per-fold) + NMS 1D (región cubierta, `IoU>=0.10`)",
        "",
        "| Clase | Soporte GT | Raw+NMS F1 | Raw+NMS FP/min | Platt+NMS F1 | Platt+NMS P | Platt+NMS R | Platt+NMS FP/min |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    r_raw = report["continuous_event_eval"]["conformer_raw_nms"]["covered_only"]["iou_0.10"]["classes"]
    r_platt = report["continuous_event_eval"]["conformer_platt_pf_nms"]["covered_only"]["iou_0.10"]["classes"]
    for c in ACTION_CLASSES:
        cr, cp = r_raw[c], r_platt[c]
        lines.append(
            f"| `{c}` | {cr['support']} | {cr['f1']:.4f} | {cr['fp_per_min']:.2f} | **{cp['f1']:.4f}** | "
            f"{cp['precision']:.3f} | {cp['recall']:.3f} | {cp['fp_per_min']:.2f} |"
        )

    lines.extend([
        "",
        "### Sensibilidad a IoU (`v6-conformer-neg10` Raw + NMS 1D, región cubierta)",
        "",
        "| Criterio | Primary Event F1 | Micro F1 | FP/min |",
        "|---|---:|---:|---:|",
    ])
    for iou_key in ("iou_0.10", "iou_0.25", "iou_0.50"):
        rr = report["continuous_event_eval"]["conformer_raw_nms"]["covered_only"][iou_key]
        lines.append(f"| `{iou_key}` | {rr['primary_macro_event_f1']:.4f} | {rr['micro_f1']:.4f} | {rr['total_fp_per_min']:.2f} |")

    lines.extend([
        "",
        "### Sensibilidad a `minimum_pose_coverage` (`v6-conformer-neg10` Platt per-fold + NMS 1D, `IoU>=0.10`)",
        "",
        "| `min_pose_cov` | Strict Event F1 | Strict FP/min | Covered Event F1 | Covered FP/min |",
        "|---:|---:|---:|---:|---:|",
    ])
    for cov_key, cov_res in report["pose_coverage_sweep"].items():
        rs = cov_res["strict"]
        rc = cov_res["covered_only"]
        lines.append(
            f"| `{cov_key}` | {rs['primary_macro_event_f1']:.4f} | {rs['total_fp_per_min']:.2f} | "
            f"{rc['primary_macro_event_f1']:.4f} | {rc['total_fp_per_min']:.2f} |"
        )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    samples = read_samples(DATASET_PATH)
    test_samples = [s for s in samples if s.get("split") == "test"]
    gt_events = build_ground_truth_events(test_samples)
    covered_intervals = build_covered_intervals(test_samples)
    print(f"Loaded {len(test_samples)} test samples ({len(gt_events)} GT events across 8 rounds)", flush=True)

    models_conf = [load_model(d / "candidate.pt", device) for d in CONFORMER_DIRS]
    models_tcn = [load_model(d / "candidate.pt", device) for d in TCN_DIRS]

    # 1. Collect OOF predictions strictly from validation folds
    oof = collect_oof_data(samples, models_conf, models_tcn, device)

    # 2. Load locked test feature cache and compute logits & mean probs
    with np.load(GATE_DIR / "pose_features.npz", allow_pickle=False) as arr:
        px = arr["features"]
        pfm = arr["frame_mask"][:, :, 0]
    with np.load(GATE_DIR / "test_predictions.npz", allow_pickle=False) as arr:
        y_test = arr["y_test"].astype(np.float32)
        m_test = arr["m_test"].astype(bool)

    z_test_conf_list = predict_per_model_logits(models_conf, px, pfm, device)
    z_test_tcn_list = predict_per_model_logits(models_tcn, px, pfm, device)

    p_test_conf_mean_prob = np.mean(np.stack([sigmoid(z) for z in z_test_conf_list], axis=0), axis=0).astype(np.float32)
    p_test_tcn_mean_prob = np.mean(np.stack([sigmoid(z) for z in z_test_tcn_list], axis=0), axis=0).astype(np.float32)
    p_test_combo_mean_prob = 0.5 * (p_test_conf_mean_prob + p_test_tcn_mean_prob)

    z_oof_combo = 0.5 * (oof["z_conf"] + oof["z_tcn"])
    z_test_combo_list = [0.5 * (zc + zt) for zc, zt in zip(z_test_conf_list, z_test_tcn_list)]
    thr_conf_mean = np.mean(np.stack([load_val_thr(d / "report.json") for d in CONFORMER_DIRS], axis=0), axis=0)
    thr_tcn_mean = np.mean(np.stack([load_val_thr(d / "report.json") for d in TCN_DIRS], axis=0), axis=0)
    thr_combo_mean = 0.5 * (thr_conf_mean + thr_tcn_mean)

    conf_suite = evaluate_calibration_suite(
        "v6_conformer_neg10_3f",
        oof["z_conf"], oof["y"], oof["m"], oof["folds"],
        z_test_conf_list, p_test_conf_mean_prob, thr_conf_mean, y_test, m_test,
    )

    # For TCN+Conformer (6ckpt), calibrate EACH architecture with its own OOF calibrator
    # before averaging all 6 calibrated probabilities (no cross-architecture scale mismatch!).
    t_conf = conf_suite["_artifacts"]["temps"]
    a_conf, b_conf = conf_suite["_artifacts"]["platt_a"], conf_suite["_artifacts"]["platt_b"]
    t_tcn = fit_temperature_scaling(oof["z_tcn"], oof["y"], oof["m"])
    a_tcn, b_tcn = fit_platt_scaling(oof["z_tcn"], oof["y"], oof["m"])

    p_oof_combo_temp_pf = 0.5 * (
        apply_temperature_scaling(oof["z_conf"], t_conf) + apply_temperature_scaling(oof["z_tcn"], t_tcn)
    )
    p_oof_combo_platt_pf = 0.5 * (
        apply_platt_scaling(oof["z_conf"], a_conf, b_conf) + apply_platt_scaling(oof["z_tcn"], a_tcn, b_tcn)
    )
    p_test_combo_temp_pf = 0.5 * (
        average_calibrated_fold_probs(z_test_conf_list, temperatures=t_conf)
        + average_calibrated_fold_probs(z_test_tcn_list, temperatures=t_tcn)
    )
    p_test_combo_platt_pf = 0.5 * (
        average_calibrated_fold_probs(z_test_conf_list, platt_scales=a_conf, platt_biases=b_conf)
        + average_calibrated_fold_probs(z_test_tcn_list, platt_scales=a_tcn, platt_biases=b_tcn)
    )

    combo_suite = evaluate_calibration_suite(
        "v6_tcn_conformer_neg10_6ckpt",
        z_oof_combo, oof["y"], oof["m"], oof["folds"],
        z_test_combo_list, p_test_combo_mean_prob, thr_combo_mean, y_test, m_test,
        extra_per_fold_temp_probs=p_test_combo_temp_pf,
        extra_per_fold_platt_probs=p_test_combo_platt_pf,
        extra_oof_temp_probs=p_oof_combo_temp_pf,
        extra_oof_platt_probs=p_oof_combo_platt_pf,
    )

    print("\n=== LOCKED TEST CALIBRATION SUMMARY (n=6,951, ZERO TEST PEEKING) ===", flush=True)
    for label, s in (("v6-conformer-neg10 (3F)", conf_suite), ("v6-tcn-conformer (6ckpt)", combo_suite)):
        tm = s["test_metrics"]
        tc = s["test_calibration"]
        print(f"  {label}:", flush=True)
        print(f"    raw mean prob (mean fold thr)  | AP={tm['baseline_mean_prob_mean_fold_thr']['primary_macro_average_precision']:.4f} | F1={tm['baseline_mean_prob_mean_fold_thr']['primary_macro_f1']:.4f} | ECE={tc['raw_mean_prob']['ece']:.4f} | NLL={tc['raw_mean_prob']['nll']:.4f}", flush=True)
        print(f"    mean logit (exact OOF thr)     | AP={tm['mean_logit_pooled_oof_thr']['primary_macro_average_precision']:.4f} | F1={tm['mean_logit_pooled_oof_thr']['primary_macro_f1']:.4f} | ECE={tc['raw_mean_logit']['ece']:.4f} | NLL={tc['raw_mean_logit']['nll']:.4f}", flush=True)
        print(f"    temp mean-logit (exact thr)    | AP={tm['temperature_mean_logit_oof_thr']['primary_macro_average_precision']:.4f} | F1={tm['temperature_mean_logit_oof_thr']['primary_macro_f1']:.4f} | ECE={tc['temperature_mean_logit']['ece']:.4f} | NLL={tc['temperature_mean_logit']['nll']:.4f}", flush=True)
        print(f"    temp per-fold avg (exact thr)  | AP={tm['temperature_per_fold_prob_avg_oof_thr']['primary_macro_average_precision']:.4f} | F1={tm['temperature_per_fold_prob_avg_oof_thr']['primary_macro_f1']:.4f} | ECE={tc['temperature_per_fold_prob_avg']['ece']:.4f} | NLL={tc['temperature_per_fold_prob_avg']['nll']:.4f}", flush=True)
        print(f"    platt mean-logit (exact thr)   | AP={tm['platt_mean_logit_oof_thr']['primary_macro_average_precision']:.4f} | F1={tm['platt_mean_logit_oof_thr']['primary_macro_f1']:.4f} | ECE={tc['platt_mean_logit']['ece']:.4f} | NLL={tc['platt_mean_logit']['nll']:.4f}", flush=True)
        print(f"    platt per-fold avg (exact thr) | AP={tm['platt_per_fold_prob_avg_oof_thr']['primary_macro_average_precision']:.4f} | F1={tm['platt_per_fold_prob_avg_oof_thr']['primary_macro_f1']:.4f} | ECE={tc['platt_per_fold_prob_avg']['ece']:.4f} | NLL={tc['platt_per_fold_prob_avg']['nll']:.4f}", flush=True)
        print(f"    oracle diag (non-gating)       | AP={tm['oracle_diag_non_gating']['primary_macro_average_precision']:.4f} | F1={tm['oracle_diag_non_gating']['primary_macro_f1']:.4f}", flush=True)

    # 3. Continuous sliding-window evaluation over all 8 full rounds
    print("\n=== CONTINUOUS 8-ROUND SLIDING-WINDOW INFERENCE ===", flush=True)
    windows, round_durations, zc_folds_cont, zt_folds_cont = extract_and_score_continuous_rounds(
        test_samples, models_conf, models_tcn, device,
    )
    pc_raw_cont = average_calibrated_fold_probs(zc_folds_cont)
    pt_raw_cont = average_calibrated_fold_probs(zt_folds_cont)
    p_combo_raw_cont = 0.5 * (pc_raw_cont + pt_raw_cont)

    ca = conf_suite["_artifacts"]
    ba = combo_suite["_artifacts"]

    pc_temp_pf_cont = average_calibrated_fold_probs(zc_folds_cont, temperatures=t_conf)
    pc_platt_pf_cont = average_calibrated_fold_probs(zc_folds_cont, platt_scales=a_conf, platt_biases=b_conf)
    p_combo_platt_pf_cont = 0.5 * (
        pc_platt_pf_cont + average_calibrated_fold_probs(zt_folds_cont, platt_scales=a_tcn, platt_biases=b_tcn)
    )

    variants = {
        "conformer_raw_no_nms": (pc_raw_cont, ca["thr_mean_fold_oof"], False),
        "conformer_raw_nms": (pc_raw_cont, ca["thr_mean_fold_oof"], True),
        "conformer_temp_pf_nms": (pc_temp_pf_cont, ca["thr_oof_temp"], True),
        "conformer_platt_pf_nms": (pc_platt_pf_cont, ca["thr_oof_platt"], True),
        "combo_raw_nms": (p_combo_raw_cont, ba["thr_mean_fold_oof"], True),
        "combo_platt_pf_nms": (p_combo_platt_pf_cont, ba["thr_oof_platt"], True),
    }

    cont_results = {}
    for v_name, (probs, thr, use_nms) in variants.items():
        res = run_event_eval_variant(
            windows, probs, thr, gt_events, round_durations, covered_intervals,
            use_nms=use_nms, compute_full_map=use_nms,
        )
        cont_results[v_name] = res
        rs = res["strict"]["iou_0.10"]
        rc = res["covered_only"]["iou_0.10"]
        map_s = f"{rs['primary_macro_event_map']:.4f}" if rs.get("primary_macro_event_map") is not None else "  —   "
        map_c = f"{rc['primary_macro_event_map']:.4f}" if rc.get("primary_macro_event_map") is not None else "  —   "
        print(
            f"  {v_name:24s} | preds={rs['total_predicted_events']:5d} | "
            f"STRICT F1={rs['primary_macro_event_f1']:.4f} mAP={map_s} FP/m={rs['total_fp_per_min']:5.2f} (prim {rs['primary_only_fp_per_min']:5.2f}) | "
            f"COV F1={rc['primary_macro_event_f1']:.4f} mAP={map_c} FP/m={rc['total_fp_per_min']:5.2f}",
            flush=True,
        )

    # Pose coverage sweep on conformer_platt_pf_nms
    pose_coverage_sweep = {}
    for min_cov in (0.0, 0.5, 0.65):
        sw = run_event_eval_variant(
            windows, pc_platt_pf_cont, ca["thr_oof_platt"], gt_events, round_durations, covered_intervals,
            use_nms=True, minimum_pose_coverage=min_cov, iou_match_thresholds=(0.1,), compute_full_map=False,
        )
        pose_coverage_sweep[f"{min_cov:.2f}"] = {
            "strict": {
                "primary_macro_event_f1": sw["strict"]["iou_0.10"]["primary_macro_event_f1"],
                "total_fp_per_min": sw["strict"]["iou_0.10"]["total_fp_per_min"],
                "primary_only_fp_per_min": sw["strict"]["iou_0.10"]["primary_only_fp_per_min"],
            },
            "covered_only": {
                "primary_macro_event_f1": sw["covered_only"]["iou_0.10"]["primary_macro_event_f1"],
                "total_fp_per_min": sw["covered_only"]["iou_0.10"]["total_fp_per_min"],
                "primary_only_fp_per_min": sw["covered_only"]["iou_0.10"]["primary_only_fp_per_min"],
            },
        }

    # Strip numpy artifacts before JSON serialization
    conf_suite.pop("_artifacts", None)
    combo_suite.pop("_artifacts", None)

    report = {
        "schema_version": "mission5_event_eval_v2",
        "elapsed_seconds": round(time.time() - t0, 1),
        "device": str(device),
        "test_samples": len(test_samples),
        "total_gt_events": len(gt_events),
        "oof_folds": oof["per_fold"],
        "calibration": {
            "v6_conformer_neg10_3f": conf_suite,
            "v6_tcn_conformer_neg10_6ckpt": combo_suite,
        },
        "continuous_config": {
            "window_seconds": WINDOW_SECONDS,
            "stride_seconds": STRIDE_SECONDS,
            "nms_iou_threshold": NMS_IOU_THRESHOLD,
            "nms_min_gap_seconds": NMS_MIN_GAP_SECONDS,
            "minimum_pose_coverage": MIN_POSE_COVERAGE,
            "total_windows": len(windows),
            "total_duration_minutes": round(float(sum(round_durations.values())), 4),
            "round_durations_minutes": {k: round(v, 4) for k, v in round_durations.items()},
        },
        "continuous_event_eval": cont_results,
        "pose_coverage_sweep": pose_coverage_sweep,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text(format_markdown_report(report), encoding="utf-8")
    print(f"\nSaved JSON: {OUT_JSON}", flush=True)
    print(f"Saved MD  : {OUT_MD}", flush=True)
    print(f"Done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
