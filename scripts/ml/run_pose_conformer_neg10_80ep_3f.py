"""Retrain PoseConformer (steps=32, context_seconds=0.8, legacy_pose_input=true,
augmentation, ASL, negative_to_positive_ratio=10.0) with max_epochs=80 + cosine LR
across all 3 folds (0, 1, 2).

Evaluates on the fixed locked test set (adesanya_pereira_1 + topuria_holloway,
n=6,951, zero test peeking):
  1. v6-conformer-neg10        (3F, 50ep, current production_candidate)
  2. v6-conformer-neg10-80ep   (3F, 80ep + cosine LR)
  3. v6-conformer-neg10-combo6 (6-ckpt: 3F 50ep + 3F 80ep)

Applies strict OOF calibration from Mission 5 (`event_eval.py`):
  - `temp per-fold avg` (best AP & event mAP in Mission 5)
  - `platt mean-logit` (best ECE & NLL in Mission 5)
  - plus raw, `temp mean-logit`, `platt per-fold avg`, and LOFO sanity checks.

Registers ONLY `v6-conformer-neg10-80ep` and `v6-conformer-neg10-combo6` as
`staging` in `configs/models/model_registry.json`. Does NOT modify
`v6-conformer-neg10` or any earlier registry entry.
"""

from __future__ import annotations

import copy
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ufc_tracker.action_recognition.contracts import ACTION_CLASSES
from ufc_tracker.action_recognition.event_eval import (
    apply_platt_scaling,
    apply_temperature_scaling,
    average_calibrated_fold_probs,
    calibration_summary,
    fit_platt_scaling,
    fit_temperature_scaling,
    optimize_f1_thresholds,
    sigmoid,
)
from ufc_tracker.action_recognition.features import PoseFeatureSpec
from ufc_tracker.action_recognition.metrics import multilabel_metrics, optimize_thresholds
from ufc_tracker.action_recognition.models import build_torch_model
from ufc_tracker.action_recognition.training import read_samples, run_temporal_model

ROOT = Path("c:/Users/Cristian/Documents/UFC TRACKER")
DATASET_ROOT = ROOT / "data/processed/datasets/action_recognition_v6"
GATE_DIR = ROOT / "outputs/action-recognition-v6-test-gate"
NEG10_BASE = ROOT / "outputs/action-recognition-v6-m3-hardneg-neg10"
CONF50_BASE = ROOT / "outputs/action-recognition-v6-m3-conformer-neg10"
CONF80_BASE = ROOT / "outputs/action-recognition-v6-m3-conformer-neg10-80ep"
REG_PATH = ROOT / "configs/models/model_registry.json"
OUT_JSON = GATE_DIR / "v6_conformer_neg10_80ep_3f_report.json"

SEED = 20261021
NEG_RATIO = 10.0
MAX_EPOCHS = 80
PATIENCE = 20
LR_SCHEDULER = "cosine"
MIN_LR = 1e-5
ASL_LOSS = {
    "name": "asl",
    "gamma_positive": 0.0,
    "gamma_negative": 2.0,
    "negative_clip": 0.05,
    "use_pos_weight": True,
}
AUG_32 = {
    "mirror_probability": 0.5,
    "jitter_steps": 2,
    "speed_range": [0.85, 1.15],
    "joint_dropout": 0.04,
    "frame_dropout": 0.03,
    "noise_std": 0.005,
}

CONF50_DIRS = [
    CONF50_BASE / "v6_m3_conformer_neg10",
    CONF50_BASE / "v6_m3_conformer_neg10_fold1_fold1",
    CONF50_BASE / "v6_m3_conformer_neg10_fold2_fold2",
]
CONF80_DIRS = [
    CONF80_BASE / "v6_m3_conformer_neg10_80ep_fold0",
    CONF80_BASE / "v6_m3_conformer_neg10_80ep_fold1",
    CONF80_BASE / "v6_m3_conformer_neg10_80ep_fold2",
]


def sha12(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]


def load_model(ckpt_path: Path, device: torch.device) -> tuple[torch.nn.Module, int]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    fdim = int(ckpt["feature_dim"])
    model = build_torch_model(ckpt["name"], fdim, len(ckpt["classes"]), **ckpt["parameters"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, fdim


def predict_logits_single(
    model_and_dim: tuple[torch.nn.Module, int],
    px: np.ndarray,
    pfm: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    model, fdim = model_and_dim
    chunks = []
    with torch.no_grad():
        for start in range(0, len(px), batch_size):
            bx = torch.from_numpy(px[start:start + batch_size, :, :fdim]).to(device)
            bm = torch.from_numpy(pfm[start:start + batch_size]).to(device)
            chunks.append(model(bx, bm).cpu().numpy())
    return np.concatenate(chunks, axis=0).astype(np.float32)


def load_val_thr(report_path: Path) -> np.ndarray:
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    t = rep.get("metrics", {}).get("thresholds") or rep.get("thresholds")
    return np.asarray([float(t[c]) for c in ACTION_CLASSES], dtype=np.float32)


def collect_oof_logits(
    samples: list[dict[str, Any]],
    models_50: list[tuple[torch.nn.Module, int]],
    models_80: list[tuple[torch.nn.Module, int]],
    device: torch.device,
) -> dict[str, Any]:
    val_ids_by_fold: dict[int, set[str]] = defaultdict(set)
    for s in samples:
        if s.get("split") == "development" and s.get("development_fold") in (0, 1, 2):
            val_ids_by_fold[int(s["development_fold"])].add(s["sample_id"])

    z50_list, z80_list, y_list, m_list, fold_list = [], [], [], [], []
    for fold in (0, 1, 2):
        cache_dir = NEG10_BASE / f"fold{fold}_features"
        meta = json.loads((cache_dir / "pose_features.json").read_text(encoding="utf-8"))
        val_set = val_ids_by_fold[fold]
        idx = np.asarray([i for i, sid in enumerate(meta["sample_ids"]) if sid in val_set], dtype=np.int64)
        with np.load(cache_dir / "pose_features.npz", allow_pickle=False) as arr:
            fx = arr["features"][idx]
            fm = arr["frame_mask"][idx, :, 0]
            yt = arr["target"][idx].astype(np.float32)
            mt = arr["target_mask"][idx].astype(bool)

        z50_list.append(predict_logits_single(models_50[fold], fx, fm, device))
        z80_list.append(predict_logits_single(models_80[fold], fx, fm, device))
        y_list.append(yt)
        m_list.append(mt)
        fold_list.append(np.full(len(idx), fold, dtype=np.int32))

    z50 = np.concatenate(z50_list, axis=0)
    z80 = np.concatenate(z80_list, axis=0)
    return {
        "z_conf50": z50,
        "z_conf80": z80,
        "z_combo6": (0.5 * z50 + 0.5 * z80).astype(np.float32),
        "y": np.concatenate(y_list, axis=0),
        "m": np.concatenate(m_list, axis=0),
        "folds": np.concatenate(fold_list, axis=0),
    }


def evaluate_model_suite(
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
    fights: np.ndarray,
    *,
    p_oof_temp_override: np.ndarray | None = None,
    p_oof_platt_override: np.ndarray | None = None,
    p_test_temp_pf_override: np.ndarray | None = None,
    p_test_platt_pf_override: np.ndarray | None = None,
    p_test_temp_ml_override: np.ndarray | None = None,
    p_test_platt_ml_override: np.ndarray | None = None,
) -> dict[str, Any]:
    z_test = np.mean(np.stack(z_test_list, axis=0), axis=0).astype(np.float32)
    p_oof_raw = sigmoid(z_oof)
    thr_oof_pooled_raw = optimize_f1_thresholds(y_oof, p_oof_raw, m_oof)

    temps = fit_temperature_scaling(z_oof, y_oof, m_oof)
    p_oof_temp = apply_temperature_scaling(z_oof, temps) if p_oof_temp_override is None else p_oof_temp_override
    thr_oof_temp = optimize_f1_thresholds(y_oof, p_oof_temp, m_oof)
    p_test_temp_pf = (
        average_calibrated_fold_probs(z_test_list, temperatures=temps)
        if p_test_temp_pf_override is None
        else p_test_temp_pf_override
    )
    p_test_temp_ml = (
        apply_temperature_scaling(z_test, temps)
        if p_test_temp_ml_override is None
        else p_test_temp_ml_override
    )

    platt_a, platt_b = fit_platt_scaling(z_oof, y_oof, m_oof)
    p_oof_platt = apply_platt_scaling(z_oof, platt_a, platt_b) if p_oof_platt_override is None else p_oof_platt_override
    thr_oof_platt = optimize_f1_thresholds(y_oof, p_oof_platt, m_oof)
    p_test_platt_ml = (
        apply_platt_scaling(z_test, platt_a, platt_b)
        if p_test_platt_ml_override is None
        else p_test_platt_ml_override
    )
    p_test_platt_pf = (
        average_calibrated_fold_probs(z_test_list, platt_scales=platt_a, platt_biases=platt_b)
        if p_test_platt_pf_override is None
        else p_test_platt_pf_override
    )

    # LOFO sanity check on OOF
    lofo_temp_p = np.zeros_like(p_oof_raw)
    lofo_platt_p = np.zeros_like(p_oof_raw)
    for f in (0, 1, 2):
        tr = folds_oof != f
        va = folds_oof == f
        t_f = fit_temperature_scaling(z_oof[tr], y_oof[tr], m_oof[tr])
        lofo_temp_p[va] = apply_temperature_scaling(z_oof[va], t_f)
        a_f, b_f = fit_platt_scaling(z_oof[tr], y_oof[tr], m_oof[tr])
        lofo_platt_p[va] = apply_platt_scaling(z_oof[va], a_f, b_f)

    def _pack(probs: np.ndarray, thr: np.ndarray) -> dict[str, Any]:
        met = multilabel_metrics(y_test, probs, m_test, thr)
        cal = calibration_summary(y_test, probs, m_test)
        pf = {}
        for fid in sorted(set(fights.tolist())):
            sel = fights == fid
            pf[fid] = round(float(multilabel_metrics(y_test[sel], probs[sel], m_test[sel], thr)["primary_macro_average_precision"]), 4)
        return {
            "metrics": met,
            "calibration": {
                "nll": cal["nll"],
                "brier": cal["brier"],
                "ece": cal["ece"],
            },
            "per_fight_ap": pf,
        }

    return {
        "model": name,
        "parameters": {
            "temperatures": {c: float(temps[i]) for i, c in enumerate(ACTION_CLASSES)},
            "platt_scales": {c: float(platt_a[i]) for i, c in enumerate(ACTION_CLASSES)},
            "platt_biases": {c: float(platt_b[i]) for i, c in enumerate(ACTION_CLASSES)},
            "thr_mean_fold_oof": {c: float(thr_mean_fold_oof[i]) for i, c in enumerate(ACTION_CLASSES)},
            "thr_oof_pooled_raw": {c: float(thr_oof_pooled_raw[i]) for i, c in enumerate(ACTION_CLASSES)},
            "thr_oof_temp": {c: float(thr_oof_temp[i]) for i, c in enumerate(ACTION_CLASSES)},
            "thr_oof_platt": {c: float(thr_oof_platt[i]) for i, c in enumerate(ACTION_CLASSES)},
        },
        "oof_calibration": {
            "raw": {k: calibration_summary(y_oof, p_oof_raw, m_oof, logits=z_oof)[k] for k in ("nll", "brier", "ece")},
            "temp_lofo": {k: calibration_summary(y_oof, lofo_temp_p, m_oof)[k] for k in ("nll", "brier", "ece")},
            "platt_lofo": {k: calibration_summary(y_oof, lofo_platt_p, m_oof)[k] for k in ("nll", "brier", "ece")},
        },
        "locked_test": {
            "raw_mean_prob_fold_thr": _pack(p_test_mean_prob, thr_mean_fold_oof),
            "raw_mean_prob_pooled_oof_thr": _pack(p_test_mean_prob, thr_oof_pooled_raw),
            "temp_per_fold_avg": _pack(p_test_temp_pf, thr_oof_temp),
            "temp_mean_logit": _pack(p_test_temp_ml, thr_oof_temp),
            "platt_mean_logit": _pack(p_test_platt_ml, thr_oof_platt),
            "platt_per_fold_avg": _pack(p_test_platt_pf, thr_oof_platt),
            "oracle_diag_raw_mean_prob": _pack(p_test_mean_prob, optimize_thresholds(y_test, p_test_mean_prob, m_test)),
        },
    }


def fold_summary(dirs: list[Path]) -> tuple[dict[str, Any], dict[str, float]]:
    info = {}
    for i, d in enumerate(dirs):
        rep = json.loads((d / "report.json").read_text(encoding="utf-8"))
        best = max(rep["history"], key=lambda h: h["selection_score"])
        info[f"fold{i}"] = {
            "checkpoint_sha256_prefix": sha12(d / "candidate.pt"),
            "epochs_completed": int(rep["epochs_completed"]),
            "best_epoch": int(best["epoch"]),
            "val_primary_macro_f1": round(float(rep["metrics"]["primary_macro_f1"]), 4),
            "val_all_class_macro_f1": round(float(rep["metrics"]["all_class_macro_f1"]), 4),
            "val_primary_macro_average_precision": round(float(rep["metrics"]["primary_macro_average_precision"]), 4),
        }
    mean_oof = {
        "primary_macro_f1": round(float(np.mean([v["val_primary_macro_f1"] for v in info.values()])), 4),
        "all_class_macro_f1": round(float(np.mean([v["val_all_class_macro_f1"] for v in info.values()])), 4),
        "primary_macro_average_precision": round(float(np.mean([v["val_primary_macro_average_precision"] for v in info.values()])), 4),
    }
    return info, mean_oof


def main() -> None:
    t0 = time.time()
    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)
    print(f"Using device: {device_str} | max_epochs={MAX_EPOCHS} patience={PATIENCE} lr_scheduler={LR_SCHEDULER} min_lr={MIN_LR}", flush=True)

    samples = read_samples(DATASET_ROOT / "samples.jsonl")
    spec_32 = PoseFeatureSpec(steps=32, context_seconds=0.8, version="biomechanics_v1")

    for fold in (0, 1, 2):
        out_dir = CONF80_DIRS[fold]
        cache_dir = NEG10_BASE / f"fold{fold}_features"
        if not (out_dir / "candidate.pt").is_file():
            t_f = time.time()
            print(f"\n========== TRAINING conformer_32_80ep_cosine FOLD {fold} ==========", flush=True)
            rep = run_temporal_model(
                ROOT, samples, out_dir,
                name="conformer",
                validation_fold=fold,
                negative_ratio=NEG_RATIO,
                seed=SEED,
                spec=spec_32,
                max_epochs=MAX_EPOCHS,
                patience=PATIENCE,
                lr_scheduler=LR_SCHEDULER,
                min_lr=MIN_LR,
                feature_cache_dir=cache_dir,
                loss=ASL_LOSS,
                augmentation=AUG_32,
                compress_biomechanics=False,
                legacy_pose_input=True,
                device=device_str,
                epoch_callback=lambda epoch, score: print(f"  Epoch {epoch:2d}/{MAX_EPOCHS}: primary_macro_f1={score:.4f}", flush=True),
            )
            best = max(rep["history"], key=lambda h: h["selection_score"])
            print(
                f"[conformer_32_80ep F{fold}] Done in {(time.time()-t_f)/60:.1f} min | "
                f"epochs={rep['epochs_completed']} (best={best['epoch']}) | "
                f"val F1={rep['metrics']['primary_macro_f1']:.4f} | "
                f"all={rep['metrics']['all_class_macro_f1']:.4f} | "
                f"AP={rep['metrics']['primary_macro_average_precision']:.4f}",
                flush=True,
            )
        else:
            print(f"[conformer_32_80ep F{fold}] Already exists, skipping.", flush=True)

    # Load all models for OOF calibration & locked test evaluation
    print("\n========== COLLECTING OOF LOGITS & EVALUATING LOCKED TEST (n=6,951) ==========", flush=True)
    models_50 = [load_model(d / "candidate.pt", device) for d in CONF50_DIRS]
    models_80 = [load_model(d / "candidate.pt", device) for d in CONF80_DIRS]

    oof = collect_oof_logits(samples, models_50, models_80, device)
    y_oof, m_oof, folds_oof = oof["y"], oof["m"], oof["folds"]

    with np.load(GATE_DIR / "pose_features.npz", allow_pickle=False) as arr:
        px = arr["features"]
        pfm = arr["frame_mask"][:, :, 0]
    with np.load(GATE_DIR / "test_predictions.npz", allow_pickle=False) as arr:
        y_test = arr["y_test"].astype(np.float32)
        m_test = arr["m_test"].astype(bool)
        fights = arr["fights"]

    z50_test_list = [predict_logits_single(m, px, pfm, device) for m in models_50]
    z80_test_list = [predict_logits_single(m, px, pfm, device) for m in models_80]
    z_combo_test_list = z50_test_list + z80_test_list

    p50_test_mean = np.mean(np.stack([sigmoid(z) for z in z50_test_list], axis=0), axis=0).astype(np.float32)
    p80_test_mean = np.mean(np.stack([sigmoid(z) for z in z80_test_list], axis=0), axis=0).astype(np.float32)
    p_combo_test_mean = (0.5 * p50_test_mean + 0.5 * p80_test_mean).astype(np.float32)

    thr50 = np.mean(np.stack([load_val_thr(d / "report.json") for d in CONF50_DIRS], axis=0), axis=0)
    thr80 = np.mean(np.stack([load_val_thr(d / "report.json") for d in CONF80_DIRS], axis=0), axis=0)
    thr_combo = (0.5 * thr50 + 0.5 * thr80).astype(np.float32)

    eval_50 = evaluate_model_suite(
        "v6_conformer_neg10_50ep_3f",
        oof["z_conf50"], y_oof, m_oof, folds_oof,
        z50_test_list, p50_test_mean, thr50, y_test, m_test, fights,
    )
    eval_80 = evaluate_model_suite(
        "v6_conformer_neg10_80ep_3f",
        oof["z_conf80"], y_oof, m_oof, folds_oof,
        z80_test_list, p80_test_mean, thr80, y_test, m_test, fights,
    )
    eval_combo = evaluate_model_suite(
        "v6_conformer_neg10_combo6",
        oof["z_combo6"], y_oof, m_oof, folds_oof,
        z_combo_test_list, p_combo_test_mean, thr_combo, y_test, m_test, fights,
    )

    # Also compute exact 50/50 blend of each model's own per-fold calibrated probabilities (strict OOF)
    t50 = np.asarray([eval_50["parameters"]["temperatures"][c] for c in ACTION_CLASSES], dtype=np.float32)
    t80 = np.asarray([eval_80["parameters"]["temperatures"][c] for c in ACTION_CLASSES], dtype=np.float32)
    a50 = np.asarray([eval_50["parameters"]["platt_scales"][c] for c in ACTION_CLASSES], dtype=np.float32)
    b50 = np.asarray([eval_50["parameters"]["platt_biases"][c] for c in ACTION_CLASSES], dtype=np.float32)
    a80 = np.asarray([eval_80["parameters"]["platt_scales"][c] for c in ACTION_CLASSES], dtype=np.float32)
    b80 = np.asarray([eval_80["parameters"]["platt_biases"][c] for c in ACTION_CLASSES], dtype=np.float32)

    p_oof_combo_temp = 0.5 * apply_temperature_scaling(oof["z_conf50"], t50) + 0.5 * apply_temperature_scaling(oof["z_conf80"], t80)
    p_oof_combo_platt = 0.5 * apply_platt_scaling(oof["z_conf50"], a50, b50) + 0.5 * apply_platt_scaling(oof["z_conf80"], a80, b80)
    p_test_combo_temp_pf = 0.5 * average_calibrated_fold_probs(z50_test_list, temperatures=t50) + 0.5 * average_calibrated_fold_probs(z80_test_list, temperatures=t80)
    p_test_combo_platt_ml = 0.5 * apply_platt_scaling(np.mean(z50_test_list, axis=0), a50, b50) + 0.5 * apply_platt_scaling(np.mean(z80_test_list, axis=0), a80, b80)
    thr_combo_temp_sep = optimize_f1_thresholds(y_oof, p_oof_combo_temp, m_oof)
    thr_combo_platt_sep = optimize_f1_thresholds(y_oof, p_oof_combo_platt, m_oof)

    eval_combo["locked_test"]["temp_per_fold_avg_per_model_cal"] = {
        "metrics": multilabel_metrics(y_test, p_test_combo_temp_pf, m_test, thr_combo_temp_sep),
        "calibration": {k: calibration_summary(y_test, p_test_combo_temp_pf, m_test)[k] for k in ("nll", "brier", "ece")},
        "per_fight_ap": {
            fid: round(float(multilabel_metrics(y_test[fights == fid], p_test_combo_temp_pf[fights == fid], m_test[fights == fid], thr_combo_temp_sep)["primary_macro_average_precision"]), 4)
            for fid in sorted(set(fights.tolist()))
        },
    }
    eval_combo["locked_test"]["platt_mean_logit_per_model_cal"] = {
        "metrics": multilabel_metrics(y_test, p_test_combo_platt_ml, m_test, thr_combo_platt_sep),
        "calibration": {k: calibration_summary(y_test, p_test_combo_platt_ml, m_test)[k] for k in ("nll", "brier", "ece")},
        "per_fight_ap": {
            fid: round(float(multilabel_metrics(y_test[fights == fid], p_test_combo_platt_ml[fights == fid], m_test[fights == fid], thr_combo_platt_sep)["primary_macro_average_precision"]), 4)
            for fid in sorted(set(fights.tolist()))
        },
    }

    folds50, mean_oof50 = fold_summary(CONF50_DIRS)
    folds80, mean_oof80 = fold_summary(CONF80_DIRS)

    report = {
        "schema_version": "v6_conformer_neg10_80ep_3f_report_v1",
        "elapsed_seconds": round(time.time() - t0, 1),
        "device": device_str,
        "training_config": "configs/models/action_training_v6_m3_conformer_neg10_80ep.yaml",
        "hyperparameters": {
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
            "lr_scheduler": LR_SCHEDULER,
            "min_lr": MIN_LR,
            "negative_to_positive_ratio": NEG_RATIO,
            "seed": SEED,
            "steps": 32,
            "context_seconds": 0.8,
            "legacy_pose_input": True,
        },
        "test_samples": int(len(y_test)),
        "folds_oof": {
            "v6_conformer_neg10_50ep": folds50,
            "v6_conformer_neg10_80ep": folds80,
        },
        "mean_3f_oof": {
            "v6_conformer_neg10_50ep": mean_oof50,
            "v6_conformer_neg10_80ep": mean_oof80,
        },
        "evaluations": {
            "v6_conformer_neg10_50ep_3f": eval_50,
            "v6_conformer_neg10_80ep_3f": eval_80,
            "v6_conformer_neg10_combo6": eval_combo,
        },
    }
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report_sha = sha12(OUT_JSON)

    # Register ONLY as staging; preserve ALL existing entries untouched.
    reg_before = json.loads(REG_PATH.read_text(encoding="utf-8"))
    new_names = {"v6-conformer-neg10-80ep", "v6-conformer-neg10-combo6"}
    preserved = [copy.deepcopy(v) for v in reg_before["versions"] if v.get("version") not in new_names]
    preserved_count = len(preserved)
    reg_after = copy.deepcopy(reg_before)
    reg_after["versions"] = list(preserved)

    m80_raw = eval_80["locked_test"]["raw_mean_prob_fold_thr"]["metrics"]
    m80_orc = eval_80["locked_test"]["oracle_diag_raw_mean_prob"]["metrics"]
    m80_tpf = eval_80["locked_test"]["temp_per_fold_avg"]
    m80_pml = eval_80["locked_test"]["platt_mean_logit"]

    mc_raw = eval_combo["locked_test"]["raw_mean_prob_fold_thr"]["metrics"]
    mc_orc = eval_combo["locked_test"]["oracle_diag_raw_mean_prob"]["metrics"]
    mc_tpf = eval_combo["locked_test"]["temp_per_fold_avg"]
    mc_pml = eval_combo["locked_test"]["platt_mean_logit"]

    reg_after["versions"].append({
        "version": "v6-conformer-neg10-80ep",
        "run_id": "v6_m3_conformer_neg10_80ep_fold0..2",
        "stage": "staging",
        "annotation_methodology": "direct_v1_plus_ns2_r1_plus_mined_hard_no_strike_3872_pose_conformer_asl_neg10_80ep_cosine",
        "dataset_config": "configs/models/action_recognition_v6.yaml",
        "training_config": "configs/models/action_training_v6_m3_conformer_neg10_80ep.yaml",
        "metrics_mean_3_folds": mean_oof80,
        "metrics_locked_test": {
            "test_samples": int(len(y_test)),
            "primary_macro_average_precision": round(float(m80_raw["primary_macro_average_precision"]), 4),
            "primary_macro_f1_oof_thr": round(float(m80_raw["primary_macro_f1"]), 4),
            "all_class_macro_f1_oof_thr": round(float(m80_raw["all_class_macro_f1"]), 4),
            "primary_macro_f1_oracle_diag": round(float(m80_orc["primary_macro_f1"]), 4),
            "per_fight_ap": eval_80["locked_test"]["raw_mean_prob_fold_thr"]["per_fight_ap"],
            "calibrated_oof_temp_per_fold_avg": {
                "primary_macro_average_precision": round(float(m80_tpf["metrics"]["primary_macro_average_precision"]), 4),
                "primary_macro_f1_oof_thr": round(float(m80_tpf["metrics"]["primary_macro_f1"]), 4),
                "nll": round(float(m80_tpf["calibration"]["nll"]), 4),
                "ece": round(float(m80_tpf["calibration"]["ece"]), 4),
            },
            "calibrated_oof_platt_mean_logit": {
                "primary_macro_average_precision": round(float(m80_pml["metrics"]["primary_macro_average_precision"]), 4),
                "primary_macro_f1_oof_thr": round(float(m80_pml["metrics"]["primary_macro_f1"]), 4),
                "nll": round(float(m80_pml["calibration"]["nll"]), 4),
                "ece": round(float(m80_pml["calibration"]["ece"]), 4),
            },
            "report_path": "outputs/action-recognition-v6-test-gate/v6_conformer_neg10_80ep_3f_report.json",
            "report_sha256_prefix": report_sha,
        },
        "folds": folds80,
        "notes": "Re-entrenamiento PoseConformer (steps=32, context=0.8s, legacy_pose_input=true, augmentation, ASL, neg=10.0) con max_epochs=80, patience=20 y CosineAnnealingLR (min_lr=1e-5) en 3 folds. Staging pendiente de revision vs v6-conformer-neg10 (production_candidate).",
    })

    reg_after["versions"].append({
        "version": "v6-conformer-neg10-combo6",
        "run_id": "v6_m3_conformer_neg10_50ep_plus_80ep_6ckpt",
        "stage": "staging",
        "annotation_methodology": "ensemble_mean_3f_pose_conformer_50ep_plus_3f_pose_conformer_80ep_cosine_asl_neg10",
        "dataset_config": "configs/models/action_recognition_v6.yaml",
        "training_config": "configs/models/action_training_v6_m3_conformer_neg10_80ep.yaml",
        "metrics_locked_test": {
            "test_samples": int(len(y_test)),
            "primary_macro_average_precision": round(float(mc_raw["primary_macro_average_precision"]), 4),
            "primary_macro_f1_oof_thr": round(float(mc_raw["primary_macro_f1"]), 4),
            "all_class_macro_f1_oof_thr": round(float(mc_raw["all_class_macro_f1"]), 4),
            "primary_macro_f1_oracle_diag": round(float(mc_orc["primary_macro_f1"]), 4),
            "per_fight_ap": eval_combo["locked_test"]["raw_mean_prob_fold_thr"]["per_fight_ap"],
            "calibrated_oof_temp_per_fold_avg": {
                "primary_macro_average_precision": round(float(mc_tpf["metrics"]["primary_macro_average_precision"]), 4),
                "primary_macro_f1_oof_thr": round(float(mc_tpf["metrics"]["primary_macro_f1"]), 4),
                "nll": round(float(mc_tpf["calibration"]["nll"]), 4),
                "ece": round(float(mc_tpf["calibration"]["ece"]), 4),
            },
            "calibrated_oof_platt_mean_logit": {
                "primary_macro_average_precision": round(float(mc_pml["metrics"]["primary_macro_average_precision"]), 4),
                "primary_macro_f1_oof_thr": round(float(mc_pml["metrics"]["primary_macro_f1"]), 4),
                "nll": round(float(mc_pml["calibration"]["nll"]), 4),
                "ece": round(float(mc_pml["calibration"]["ece"]), 4),
            },
            "report_path": "outputs/action-recognition-v6-test-gate/v6_conformer_neg10_80ep_3f_report.json",
            "report_sha256_prefix": report_sha,
        },
        "notes": "Ensamble de 6 checkpoints PoseConformer (3 folds v6-conformer-neg10 50ep + 3 folds v6-conformer-neg10-80ep cosine), cero test peeking. Staging pendiente de revision vs v6-conformer-neg10 (production_candidate).",
    })

    # Assert existing entries unchanged
    assert reg_after["versions"][:preserved_count] == [v for v in reg_before["versions"] if v.get("version") not in new_names]
    REG_PATH.write_text(json.dumps(reg_after, indent=2), encoding="utf-8")

    # Print side-by-side summary
    print("\n========== OOF FOLD SUMMARY ==========", flush=True)
    for label, finfo, m_oof_sum in [("50ep (prod)", folds50, mean_oof50), ("80ep cosine", folds80, mean_oof80)]:
        print(f"  {label:12s} | mean F1={m_oof_sum['primary_macro_f1']:.4f} | mean all={m_oof_sum['all_class_macro_f1']:.4f} | mean AP={m_oof_sum['primary_macro_average_precision']:.4f}", flush=True)
        for fk, fv in finfo.items():
            print(f"    {fk}: ep={fv['epochs_completed']:2d} (best={fv['best_epoch']:2d}) | F1={fv['val_primary_macro_f1']:.4f} | AP={fv['val_primary_macro_average_precision']:.4f}", flush=True)

    print("\n========== LOCKED TEST SIDE-BY-SIDE (n=6,951, ZERO TEST PEEKING) ==========", flush=True)
    for label, ev in [
        ("v6-conformer-neg10 (50ep prod)", eval_50),
        ("v6-conformer-neg10-80ep (3F)", eval_80),
        ("v6-conformer-neg10-combo6 (6c)", eval_combo),
    ]:
        lt = ev["locked_test"]
        r = lt["raw_mean_prob_fold_thr"]
        tpf = lt["temp_per_fold_avg"]
        pml = lt["platt_mean_logit"]
        orc = lt["oracle_diag_raw_mean_prob"]
        print(f"\n  [{label}]", flush=True)
        print(f"    raw mean-prob (fold thr) | AP={r['metrics']['primary_macro_average_precision']:.4f} | F1={r['metrics']['primary_macro_f1']:.4f} (all={r['metrics']['all_class_macro_f1']:.4f}) | NLL={r['calibration']['nll']:.4f} ECE={r['calibration']['ece']:.4f} | {r['per_fight_ap']}", flush=True)
        print(f"    temp per-fold avg (OOF)  | AP={tpf['metrics']['primary_macro_average_precision']:.4f} | F1={tpf['metrics']['primary_macro_f1']:.4f} (all={tpf['metrics']['all_class_macro_f1']:.4f}) | NLL={tpf['calibration']['nll']:.4f} ECE={tpf['calibration']['ece']:.4f} | {tpf['per_fight_ap']}", flush=True)
        print(f"    platt mean-logit (OOF)   | AP={pml['metrics']['primary_macro_average_precision']:.4f} | F1={pml['metrics']['primary_macro_f1']:.4f} (all={pml['metrics']['all_class_macro_f1']:.4f}) | NLL={pml['calibration']['nll']:.4f} ECE={pml['calibration']['ece']:.4f} | {pml['per_fight_ap']}", flush=True)
        print(f"    oracle diag (raw)        | F1={orc['metrics']['primary_macro_f1']:.4f} (all={orc['metrics']['all_class_macro_f1']:.4f})", flush=True)

    print(f"\n--- Per-class AP & F1 (raw OOF fold thr): 50ep -> 80ep -> combo6 ---", flush=True)
    for c in ACTION_CLASSES:
        p5 = eval_50["locked_test"]["raw_mean_prob_fold_thr"]["metrics"]["classes"][c]
        p8 = eval_80["locked_test"]["raw_mean_prob_fold_thr"]["metrics"]["classes"][c]
        pc = eval_combo["locked_test"]["raw_mean_prob_fold_thr"]["metrics"]["classes"][c]
        print(
            f"  {c:13s} | AP {p5['average_precision']:.4f} -> {p8['average_precision']:.4f} ({p8['average_precision']-p5['average_precision']:+.4f}) -> {pc['average_precision']:.4f} ({pc['average_precision']-p5['average_precision']:+.4f}) | "
            f"F1 {p5['f1']:.4f} -> {p8['f1']:.4f} ({p8['f1']-p5['f1']:+.4f}) -> {pc['f1']:.4f} ({pc['f1']-p5['f1']:+.4f})",
            flush=True,
        )

    print(f"\nSaved {OUT_JSON} (sha12={report_sha}) and registered staging entries in {(time.time()-t0)/60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
