"""Train v6-neg6 (Folds 1 & 2) + neg=10.0 (Fold 0) and evaluate on locked test set.

Evaluates strictly with ZERO test tuning:
  - v6-neg6 3-fold mean vs v6-alpha-night (neg=2.0) 3-fold mean on n=6,951 locked test
  - Fold 0 curve: neg=2.0 -> 4.0 -> 6.0 -> 10.0
Registers v6-neg6 as staging in model_registry.json (does not change production_candidate).
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from ufc_tracker.action_recognition.contracts import ACTION_CLASSES
from ufc_tracker.action_recognition.metrics import multilabel_metrics, optimize_thresholds
from ufc_tracker.action_recognition.models import build_torch_model
from ufc_tracker.action_recognition.training import run_pose_experiment

ROOT = Path("c:/Users/Cristian/Documents/UFC TRACKER")
GATE_DIR = ROOT / "outputs/action-recognition-v6-test-gate"
NEG6_BASE = ROOT / "outputs/action-recognition-v6-m3-hardneg-neg6"
NEG10_BASE = ROOT / "outputs/action-recognition-v6-m3-hardneg-neg10"
NEG2_BASE = ROOT / "outputs/action-recognition-v6-m3-hardneg"
REG_PATH = ROOT / "configs/models/model_registry.json"


def sha12(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]


def predict_fold(ckpt_path: Path, px: np.ndarray, pfm: np.ndarray) -> np.ndarray:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    fdim = int(ckpt["feature_dim"])
    model = build_torch_model(ckpt["name"], fdim, len(ckpt["classes"]), **ckpt["parameters"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.from_numpy(px[:, :, :fdim]), torch.from_numpy(pfm))).numpy()


def load_val_thr(report_path: Path) -> np.ndarray:
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    t = rep.get("metrics", {}).get("thresholds") or rep.get("thresholds")
    return np.asarray([float(t[c]) for c in ACTION_CLASSES], dtype=np.float32)


def main() -> None:
    t0 = time.time()
    cfg_neg6 = Path("configs/models/action_training_v6_m3_hardneg_neg6.yaml")
    cfg_neg10 = Path("configs/models/action_training_v6_m3_hardneg_neg10.yaml")

    # 1) Train neg=6.0 on Fold 1 and Fold 2 (Fold 0 already saved untouched)
    for fold in (1, 2):
        run_name = f"v6_m3_attentive_tcn_neg6_fold{fold}"
        out_dir = NEG6_BASE / f"{run_name}_fold{fold}"
        if not (out_dir / "candidate.pt").is_file():
            t_f = time.time()
            print(f"\n========== TRAINING neg=6.0 FOLD {fold} ({run_name}) ==========", flush=True)
            r = run_pose_experiment(cfg_neg6, run_name, root=ROOT, fold=fold)
            print(
                f"[neg=6.0 F{fold}] Done in {(time.time()-t_f)/60:.1f} min | val F1={r['metrics']['primary_macro_f1']:.4f} | "
                f"all={r['metrics']['all_class_macro_f1']:.4f} | AP={r['metrics']['primary_macro_average_precision']:.4f}",
                flush=True,
            )
        else:
            print(f"[neg=6.0 F{fold}] Already exists, skipping.", flush=True)

    # 2) Train neg=10.0 on Fold 0
    neg10_dir = NEG10_BASE / "v6_m3_attentive_tcn_neg10"
    if not (neg10_dir / "candidate.pt").is_file():
        t_10 = time.time()
        print("\n========== TRAINING neg=10.0 FOLD 0 ==========", flush=True)
        r10 = run_pose_experiment(cfg_neg10, "v6_m3_attentive_tcn_neg10", root=ROOT, fold=0)
        print(
            f"[neg=10.0 F0] Done in {(time.time()-t_10)/60:.1f} min | val F1={r10['metrics']['primary_macro_f1']:.4f} | "
            f"all={r10['metrics']['all_class_macro_f1']:.4f} | AP={r10['metrics']['primary_macro_average_precision']:.4f}",
            flush=True,
        )

    # 3) Evaluate apples-to-apples on locked test set (n=6,951)
    with np.load(GATE_DIR / "pose_features.npz", allow_pickle=False) as arr:
        px = arr["features"]
        pfm = arr["frame_mask"][:, :, 0]
    with np.load(GATE_DIR / "test_predictions.npz", allow_pickle=False) as arr:
        y = arr["y_test"].astype(np.float32)
        m = arr["m_test"].astype(bool)
        fights = arr["fights"]
        v6_neg2_3f_p = arr["pose_p"]

    neg6_dirs = [
        NEG6_BASE / "v6_m3_attentive_tcn_neg6",
        NEG6_BASE / "v6_m3_attentive_tcn_neg6_fold1_fold1",
        NEG6_BASE / "v6_m3_attentive_tcn_neg6_fold2_fold2",
    ]
    neg6_preds = [predict_fold(d / "candidate.pt", px, pfm) for d in neg6_dirs]
    neg6_3f_p = np.mean(np.stack(neg6_preds, axis=0), axis=0)
    neg6_thr_oof = np.mean(np.stack([load_val_thr(d / "report.json") for d in neg6_dirs], axis=0), axis=0)

    neg2_dirs = [
        NEG2_BASE / "v6_m3_attentive_tcn",
        NEG2_BASE / "v6_m3_attentive_tcn_fold1",
        NEG2_BASE / "v6_m3_attentive_tcn_fold2",
    ]
    neg2_thr_oof = np.mean(np.stack([load_val_thr(d / "report.json") for d in neg2_dirs], axis=0), axis=0)

    met_neg2_3f = multilabel_metrics(y, v6_neg2_3f_p, m, neg2_thr_oof)
    met_neg6_3f = multilabel_metrics(y, neg6_3f_p, m, neg6_thr_oof)
    met_neg6_3f_orc = multilabel_metrics(y, neg6_3f_p, m, optimize_thresholds(y, neg6_3f_p, m))

    neg10_f0_p = predict_fold(neg10_dir / "candidate.pt", px, pfm)
    neg10_thr_f0 = load_val_thr(neg10_dir / "report.json")
    met_neg10_f0 = multilabel_metrics(y, neg10_f0_p, m, neg10_thr_f0)
    met_neg10_f0_orc = multilabel_metrics(y, neg10_f0_p, m, optimize_thresholds(y, neg10_f0_p, m))

    per_fight = {}
    for fid in sorted(set(fights.tolist())):
        sel = fights == fid
        per_fight[fid] = {
            "samples": int(sel.sum()),
            "v6_alpha_night_neg2_ap": round(float(multilabel_metrics(y[sel], v6_neg2_3f_p[sel], m[sel], neg2_thr_oof)["primary_macro_average_precision"]), 4),
            "v6_neg6_3f_ap": round(float(multilabel_metrics(y[sel], neg6_3f_p[sel], m[sel], neg6_thr_oof)["primary_macro_average_precision"]), 4),
            "neg10_f0_ap": round(float(multilabel_metrics(y[sel], neg10_f0_p[sel], m[sel], neg10_thr_f0)["primary_macro_average_precision"]), 4),
        }

    # Fold OOF summary of v6-neg6
    neg6_folds_info = {}
    for i, d in enumerate(neg6_dirs):
        rep = json.loads((d / "report.json").read_text(encoding="utf-8"))
        neg6_folds_info[f"fold{i}"] = {
            "checkpoint_sha256_prefix": sha12(d / "candidate.pt"),
            "val_primary_macro_f1": round(float(rep["metrics"]["primary_macro_f1"]), 4),
            "val_all_class_macro_f1": round(float(rep["metrics"]["all_class_macro_f1"]), 4),
            "val_primary_macro_average_precision": round(float(rep["metrics"]["primary_macro_average_precision"]), 4),
        }

    mean_oof_neg6 = {
        "primary_macro_f1": round(float(np.mean([v["val_primary_macro_f1"] for v in neg6_folds_info.values()])), 4),
        "all_class_macro_f1": round(float(np.mean([v["val_all_class_macro_f1"] for v in neg6_folds_info.values()])), 4),
        "primary_macro_average_precision": round(float(np.mean([v["val_primary_macro_average_precision"] for v in neg6_folds_info.values()])), 4),
    }

    report = {
        "schema_version": "v6_neg6_3f_and_neg10_f0_v1",
        "elapsed_seconds": round(time.time() - t0, 1),
        "test_samples": int(len(y)),
        "v6_alpha_night_neg2_3f_oof_thr": met_neg2_3f,
        "v6_neg6_3f_oof_thr": met_neg6_3f,
        "v6_neg6_3f_oracle_diag": met_neg6_3f_orc,
        "neg10_f0_val_thr": met_neg10_f0,
        "neg10_f0_oracle_diag": met_neg10_f0_orc,
        "v6_neg6_folds_oof": neg6_folds_info,
        "v6_neg6_mean_3f_oof": mean_oof_neg6,
        "per_fight_ap": per_fight,
    }
    out_path = GATE_DIR / "v6_neg6_3f_and_neg10_f0.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Register v6-neg6 as staging (without modifying production_candidate)
    reg = json.loads(REG_PATH.read_text(encoding="utf-8"))
    reg["versions"] = [v for v in reg["versions"] if v.get("version") != "v6-neg6"]
    reg["versions"].append({
        "version": "v6-neg6",
        "run_id": "v6_m3_attentive_tcn_neg6_fold0..2",
        "stage": "staging",
        "annotation_methodology": "direct_v1_plus_ns2_r1_plus_mined_hard_no_strike_3872_attentive_tcn_asl_neg6",
        "dataset_config": "configs/models/action_recognition_v6.yaml",
        "training_config": "configs/models/action_training_v6_m3_hardneg_neg6.yaml",
        "metrics_mean_3_folds": mean_oof_neg6,
        "metrics_locked_test": {
            "test_samples": int(len(y)),
            "primary_macro_average_precision": round(float(met_neg6_3f["primary_macro_average_precision"]), 4),
            "primary_macro_f1_oof_thr": round(float(met_neg6_3f["primary_macro_f1"]), 4),
            "all_class_macro_f1_oof_thr": round(float(met_neg6_3f["all_class_macro_f1"]), 4),
            "primary_macro_f1_oracle_diag": round(float(met_neg6_3f_orc["primary_macro_f1"]), 4),
            "per_fight_ap": {k: v["v6_neg6_3f_ap"] for k, v in per_fight.items()},
            "report_path": "outputs/action-recognition-v6-test-gate/v6_neg6_3f_and_neg10_f0.json",
            "report_sha256_prefix": sha12(out_path),
        },
        "folds": neg6_folds_info,
        "notes": "AttentivePoseTCN + augmentation + ASL con negative_to_positive_ratio=6.0 en 3 folds. Pendiente revisión para promover sobre v6-alpha-night.",
    })
    REG_PATH.write_text(json.dumps(reg, indent=2), encoding="utf-8")

    print("\n========== LOCKED TEST GATE: 3-FOLD ENSEMBLES (n=6,951) ==========", flush=True)
    print(f"  v6-alpha-night (neg=2.0, 3F) | AP={met_neg2_3f['primary_macro_average_precision']:.4f} | F1(OOF thr)={met_neg2_3f['primary_macro_f1']:.4f}", flush=True)
    print(f"  v6-neg6        (neg=6.0, 3F) | AP={met_neg6_3f['primary_macro_average_precision']:.4f} | F1(OOF thr)={met_neg6_3f['primary_macro_f1']:.4f} (all={met_neg6_3f['all_class_macro_f1']:.4f}) | F1(oracle)={met_neg6_3f_orc['primary_macro_f1']:.4f}", flush=True)
    print(f"  neg=10.0       (F0 only)     | AP={met_neg10_f0['primary_macro_average_precision']:.4f} | F1(val thr)={met_neg10_f0['primary_macro_f1']:.4f} | F1(oracle)={met_neg10_f0_orc['primary_macro_f1']:.4f}", flush=True)
    print("\n--- Per-class AP & F1 (OOF thr): neg=2.0 3F -> neg=6.0 3F ---", flush=True)
    for c in ACTION_CLASSES:
        p2 = met_neg2_3f["classes"][c]
        p6 = met_neg6_3f["classes"][c]
        print(
            f"  {c:13s} | AP {p2['average_precision']:.4f}->{p6['average_precision']:.4f} ({p6['average_precision']-p2['average_precision']:+.4f}) | "
            f"F1 {p2['f1']:.4f}->{p6['f1']:.4f} ({p6['f1']-p2['f1']:+.4f}) [P={p6['precision']:.3f} R={p6['recall']:.3f}]",
            flush=True,
        )
    print("\n--- Per-fight AP ---", flush=True)
    for fid, d in per_fight.items():
        print(f"  {fid:20s} | neg2_3F={d['v6_alpha_night_neg2_ap']:.4f} -> neg6_3F={d['v6_neg6_3f_ap']:.4f} | neg10_F0={d['neg10_f0_ap']:.4f}", flush=True)
    print(f"\nSaved {out_path} and registered v6-neg6 as staging in model_registry.json ({(time.time()-t0)/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
