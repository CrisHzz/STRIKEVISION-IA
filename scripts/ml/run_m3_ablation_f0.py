"""Fold 0 ablation for Misión 3 completion:
  1. PoseConformer (steps=32, context_seconds=0.8) vs AttentivePoseTCN v6-neg10
  2. AttentivePoseTCN extended context (steps=48, context_seconds=1.2)
  3. PoseConformer extended context (steps=48, context_seconds=1.2)
  4. Multi-scale combinations (0.8s + 1.2s) with zero test peeking

Evaluates all variants side-by-side on the fixed locked test set
(adesanya_pereira_1 + topuria_holloway, n=6,951) using strictly OOF val thresholds.
Does NOT modify model_registry.json or any dataset directory.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from ufc_tracker.action_recognition.contracts import ACTION_CLASSES
from ufc_tracker.action_recognition.features import PoseFeatureSpec, build_pose_feature_cache
from ufc_tracker.action_recognition.metrics import multilabel_metrics, optimize_thresholds
from ufc_tracker.action_recognition.models import build_torch_model
from ufc_tracker.action_recognition.training import read_samples, run_temporal_model

ROOT = Path("c:/Users/Cristian/Documents/UFC TRACKER")
DATASET_ROOT = ROOT / "data/processed/datasets/action_recognition_v6"
GATE_DIR = ROOT / "outputs/action-recognition-v6-test-gate"
NEG10_BASE = ROOT / "outputs/action-recognition-v6-m3-hardneg-neg10"
CONFORMER_BASE = ROOT / "outputs/action-recognition-v6-m3-conformer-neg10"
CTX12_BASE = ROOT / "outputs/action-recognition-v6-m3-ctx12-neg10"

SEED = 20261021
NEG_RATIO = 10.0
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
AUG_48 = {
    "mirror_probability": 0.5,
    "jitter_steps": 3,
    "speed_range": [0.85, 1.15],
    "joint_dropout": 0.04,
    "frame_dropout": 0.03,
    "noise_std": 0.005,
}


def sha12(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]


def predict_ckpt(ckpt_path: Path, px: np.ndarray, pfm: np.ndarray, batch_size: int = 512) -> np.ndarray:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    fdim = int(ckpt["feature_dim"])
    model = build_torch_model(ckpt["name"], fdim, len(ckpt["classes"]), **ckpt["parameters"])
    model.load_state_dict(ckpt["state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    preds = []
    with torch.no_grad():
        for start in range(0, len(px), batch_size):
            bx = torch.from_numpy(px[start:start + batch_size, :, :fdim]).to(device)
            bm = torch.from_numpy(pfm[start:start + batch_size]).to(device)
            preds.append(torch.sigmoid(model(bx, bm)).cpu().numpy())
    return np.concatenate(preds, axis=0)


def load_val_thr(report_path: Path) -> np.ndarray:
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    t = rep.get("metrics", {}).get("thresholds") or rep.get("thresholds")
    return np.asarray([float(t[c]) for c in ACTION_CLASSES], dtype=np.float32)


def ensure_ctx12_test_cache(spec_48: PoseFeatureSpec) -> tuple[np.ndarray, np.ndarray]:
    cache_path = GATE_DIR / "pose_features_ctx12.npz"
    if not cache_path.is_file():
        t_c = time.time()
        print("\n[Cache] Building locked-test features for steps=48, context_seconds=1.2 ...", flush=True)
        all_samples = read_samples(DATASET_ROOT / "samples.jsonl")
        # Preserve exact ordering from existing pose_features.json metadata
        meta_32 = json.loads((GATE_DIR / "pose_features.json").read_text(encoding="utf-8"))
        id_map = {s["sample_id"]: s for s in all_samples}
        if "sample_ids" in meta_32:
            test_samples = [id_map[sid] for sid in meta_32["sample_ids"]]
        else:
            test_samples = sorted(
                [s for s in all_samples if s["split"] == "test" and s.get("pose_usable", True)],
                key=lambda s: s["sample_id"],
            )
        build_pose_feature_cache(ROOT, test_samples, cache_path, spec_48)
        print(f"[Cache] Built ctx12 test cache ({len(test_samples)} samples) in {time.time()-t_c:.1f}s", flush=True)
    with np.load(cache_path, allow_pickle=False) as arr:
        return arr["features"], arr["frame_mask"][:, :, 0]


def main() -> None:
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}", flush=True)

    samples = read_samples(DATASET_ROOT / "samples.jsonl")
    spec_32 = PoseFeatureSpec(steps=32, context_seconds=0.8, version="biomechanics_v1")
    spec_48 = PoseFeatureSpec(steps=48, context_seconds=1.2, version="biomechanics_v1")

    runs = [
        (
            "conformer_32_f0",
            CONFORMER_BASE / "v6_m3_conformer_neg10",
            NEG10_BASE / "fold0_features",
            "conformer",
            spec_32,
            AUG_32,
        ),
        (
            "attentive_tcn_48_f0",
            CTX12_BASE / "v6_m3_attentive_tcn_ctx12_neg10",
            CTX12_BASE / "fold0_features",
            "attentive_tcn",
            spec_48,
            AUG_48,
        ),
        (
            "conformer_48_f0",
            CTX12_BASE / "v6_m3_conformer_ctx12_neg10",
            CTX12_BASE / "fold0_features",
            "conformer",
            spec_48,
            AUG_48,
        ),
    ]

    val_summaries = {}
    for label, out_dir, cache_dir, model_name, spec, aug in runs:
        if not (out_dir / "candidate.pt").is_file():
            t_r = time.time()
            print(f"\n========== TRAINING {label} ({model_name}, steps={spec.steps}, ctx={spec.context_seconds}s) ==========", flush=True)
            rep = run_temporal_model(
                ROOT, samples, out_dir,
                name=model_name,
                validation_fold=0,
                negative_ratio=NEG_RATIO,
                seed=SEED,
                spec=spec,
                max_epochs=50,
                patience=12,
                feature_cache_dir=cache_dir,
                loss=ASL_LOSS,
                augmentation=aug,
                compress_biomechanics=False,
                legacy_pose_input=True,
                device=device,
                epoch_callback=lambda epoch, score: print(f"  Epoch {epoch:2d}: primary_macro_f1={score:.4f}", flush=True),
            )
            print(
                f"[{label}] Done in {(time.time()-t_r)/60:.1f} min | val F1={rep['metrics']['primary_macro_f1']:.4f} | "
                f"all={rep['metrics']['all_class_macro_f1']:.4f} | AP={rep['metrics']['primary_macro_average_precision']:.4f}",
                flush=True,
            )
        else:
            print(f"[{label}] Already exists, skipping training.", flush=True)
        rep = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
        val_summaries[label] = {
            "checkpoint_sha256_prefix": sha12(out_dir / "candidate.pt"),
            "epochs_completed": rep["epochs_completed"],
            "val_primary_macro_f1": round(float(rep["metrics"]["primary_macro_f1"]), 4),
            "val_all_class_macro_f1": round(float(rep["metrics"]["all_class_macro_f1"]), 4),
            "val_primary_macro_average_precision": round(float(rep["metrics"]["primary_macro_average_precision"]), 4),
        }

    # Locked test evaluation (zero test peeking)
    with np.load(GATE_DIR / "pose_features.npz", allow_pickle=False) as arr:
        px32 = arr["features"]
        pfm32 = arr["frame_mask"][:, :, 0]
    px48, pfm48 = ensure_ctx12_test_cache(spec_48)

    with np.load(GATE_DIR / "test_predictions.npz", allow_pickle=False) as arr:
        y = arr["y_test"].astype(np.float32)
        m = arr["m_test"].astype(bool)
        fights = arr["fights"]

    models_info = {
        "v6_neg10_f0_ref": (NEG10_BASE / "v6_m3_attentive_tcn_neg10", px32, pfm32),
        "conformer_32_f0": (CONFORMER_BASE / "v6_m3_conformer_neg10", px32, pfm32),
        "attentive_tcn_48_f0": (CTX12_BASE / "v6_m3_attentive_tcn_ctx12_neg10", px48, pfm48),
        "conformer_48_f0": (CTX12_BASE / "v6_m3_conformer_ctx12_neg10", px48, pfm48),
    }

    preds = {}
    thrs = {}
    for key, (d, px, pfm) in models_info.items():
        preds[key] = predict_ckpt(d / "candidate.pt", px, pfm)
        thrs[key] = load_val_thr(d / "report.json")

    combos = {
        "combo_tcn32_conf32_f0": ("v6_neg10_f0_ref", "conformer_32_f0"),
        "combo_tcn32_tcn48_multiscale_f0": ("v6_neg10_f0_ref", "attentive_tcn_48_f0"),
        "combo_tcn32_conf48_multiscale_f0": ("v6_neg10_f0_ref", "conformer_48_f0"),
        "combo_conf32_conf48_multiscale_f0": ("conformer_32_f0", "conformer_48_f0"),
    }

    results = {}
    oracle_results = {}
    per_fight = {}

    for key in list(models_info.keys()):
        p, t = preds[key], thrs[key]
        results[key] = multilabel_metrics(y, p, m, t)
        oracle_results[key] = multilabel_metrics(y, p, m, optimize_thresholds(y, p, m))
        per_fight[key] = {
            fid: round(float(multilabel_metrics(y[fights == fid], p[fights == fid], m[fights == fid], t)["primary_macro_average_precision"]), 4)
            for fid in sorted(set(fights.tolist()))
        }

    for cname, (k1, k2) in combos.items():
        p = 0.5 * preds[k1] + 0.5 * preds[k2]
        t = 0.5 * thrs[k1] + 0.5 * thrs[k2]
        results[cname] = multilabel_metrics(y, p, m, t)
        oracle_results[cname] = multilabel_metrics(y, p, m, optimize_thresholds(y, p, m))
        per_fight[cname] = {
            fid: round(float(multilabel_metrics(y[fights == fid], p[fights == fid], m[fights == fid], t)["primary_macro_average_precision"]), 4)
            for fid in sorted(set(fights.tolist()))
        }

    report = {
        "schema_version": "m3_ablation_f0_report_v1",
        "elapsed_seconds": round(time.time() - t0, 1),
        "test_samples": int(len(y)),
        "val_fold0_summaries": val_summaries,
        "locked_test_oof_thr": results,
        "locked_test_oracle_diag": oracle_results,
        "per_fight_ap": per_fight,
    }
    out_path = GATE_DIR / "m3_ablation_f0_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n========== FOLD 0 VALIDATION SUMMARY ==========", flush=True)
    for k, v in val_summaries.items():
        print(f"  {k:28s} | val F1={v['val_primary_macro_f1']:.4f} | all={v['val_all_class_macro_f1']:.4f} | AP={v['val_primary_macro_average_precision']:.4f} (ep={v['epochs_completed']})", flush=True)

    print("\n========== LOCKED TEST GATE FOLD 0 (n=6,951, ZERO TEST PEEKING) ==========", flush=True)
    for k in results:
        r = results[k]
        o = oracle_results[k]
        pf = per_fight[k]
        print(
            f"  {k:34s} | AP={r['primary_macro_average_precision']:.4f} | F1(OOF)={r['primary_macro_f1']:.4f} "
            f"| F1(orc)={o['primary_macro_f1']:.4f} | ade={pf.get('adesanya_pereira_1', 0):.4f} top={pf.get('topuria_holloway', 0):.4f}",
            flush=True,
        )
    print(f"\nSaved {out_path} ({(time.time()-t0)/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
