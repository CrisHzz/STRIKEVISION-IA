"""Train v6.1-neg10 Folds 0, 1 & 2 and evaluate 3-fold ensemble on locked test.

Evaluates strictly with ZERO test tuning:
  - v6-neg10 (3F mean, current production_candidate)
  - v6.1-neg10 (3F mean, artifact-filtered hard_no_strike)
Registers v6.1-neg10 as staging in model_registry.json (does NOT touch v6-neg10, v6-neg6, v6-alpha-night, or v5).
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
V6_NEG10_BASE = ROOT / "outputs/action-recognition-v6-m3-hardneg-neg10"
V6_1_NEG10_BASE = ROOT / "outputs/action-recognition-v6-1-neg10"
V6_1_DS_REPORT = ROOT / "data/processed/datasets/action_recognition_v6_1/report.json"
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
    cfg_v6_1 = Path("configs/models/action_training_v6_1_neg10.yaml")

    v6_1_dirs: list[Path] = []
    for fold in (0, 1, 2):
        run_name = f"v6_1_attentive_tcn_neg10_fold{fold}"
        out_dir = V6_1_NEG10_BASE / (run_name if fold == 0 else f"{run_name}_fold{fold}")
        v6_1_dirs.append(out_dir)
        if not (out_dir / "candidate.pt").is_file():
            t_f = time.time()
            print(f"\n========== TRAINING v6.1 neg=10.0 FOLD {fold} ({run_name}) ==========", flush=True)
            r = run_pose_experiment(cfg_v6_1, run_name, root=ROOT, fold=fold)
            print(
                f"[v6.1 neg=10.0 F{fold}] Done in {(time.time()-t_f)/60:.1f} min | "
                f"val F1={r['metrics']['primary_macro_f1']:.4f} | "
                f"all={r['metrics']['all_class_macro_f1']:.4f} | "
                f"AP={r['metrics']['primary_macro_average_precision']:.4f}",
                flush=True,
            )
        else:
            print(f"[v6.1 neg=10.0 F{fold}] Already exists, skipping.", flush=True)

    # Evaluate on locked test set (n=6,951) with zero test peeking
    with np.load(GATE_DIR / "pose_features.npz", allow_pickle=False) as arr:
        px = arr["features"]
        pfm = arr["frame_mask"][:, :, 0]
    with np.load(GATE_DIR / "test_predictions.npz", allow_pickle=False) as arr:
        y = arr["y_test"].astype(np.float32)
        m = arr["m_test"].astype(bool)
        fights = arr["fights"]

    v6_dirs = [
        V6_NEG10_BASE / "v6_m3_attentive_tcn_neg10",
        V6_NEG10_BASE / "v6_m3_attentive_tcn_neg10_fold1_fold1",
        V6_NEG10_BASE / "v6_m3_attentive_tcn_neg10_fold2_fold2",
    ]

    v6_p = np.mean(np.stack([predict_fold(d / "candidate.pt", px, pfm) for d in v6_dirs], axis=0), axis=0)
    v6_1_p = np.mean(np.stack([predict_fold(d / "candidate.pt", px, pfm) for d in v6_1_dirs], axis=0), axis=0)

    thr_v6 = np.mean(np.stack([load_val_thr(d / "report.json") for d in v6_dirs], axis=0), axis=0)
    thr_v6_1 = np.mean(np.stack([load_val_thr(d / "report.json") for d in v6_1_dirs], axis=0), axis=0)

    met_v6 = multilabel_metrics(y, v6_p, m, thr_v6)
    met_v6_orc = multilabel_metrics(y, v6_p, m, optimize_thresholds(y, v6_p, m))
    met_v6_1 = multilabel_metrics(y, v6_1_p, m, thr_v6_1)
    met_v6_1_orc = multilabel_metrics(y, v6_1_p, m, optimize_thresholds(y, v6_1_p, m))

    per_fight = {}
    for fid in sorted(set(fights.tolist())):
        sel = fights == fid
        per_fight[fid] = {
            "samples": int(sel.sum()),
            "v6_neg10_3f_ap": round(float(multilabel_metrics(y[sel], v6_p[sel], m[sel], thr_v6)["primary_macro_average_precision"]), 4),
            "v6_1_neg10_3f_ap": round(float(multilabel_metrics(y[sel], v6_1_p[sel], m[sel], thr_v6_1)["primary_macro_average_precision"]), 4),
        }

    v6_1_folds_info = {}
    for i, d in enumerate(v6_1_dirs):
        rep = json.loads((d / "report.json").read_text(encoding="utf-8"))
        v6_1_folds_info[f"fold{i}"] = {
            "checkpoint_sha256_prefix": sha12(d / "candidate.pt"),
            "val_primary_macro_f1": round(float(rep["metrics"]["primary_macro_f1"]), 4),
            "val_all_class_macro_f1": round(float(rep["metrics"]["all_class_macro_f1"]), 4),
            "val_primary_macro_average_precision": round(float(rep["metrics"]["primary_macro_average_precision"]), 4),
        }
    mean_oof_v6_1 = {
        "primary_macro_f1": round(float(np.mean([v["val_primary_macro_f1"] for v in v6_1_folds_info.values()])), 4),
        "all_class_macro_f1": round(float(np.mean([v["val_all_class_macro_f1"] for v in v6_1_folds_info.values()])), 4),
        "primary_macro_average_precision": round(float(np.mean([v["val_primary_macro_average_precision"] for v in v6_1_folds_info.values()])), 4),
    }

    ds_rep = json.loads(V6_1_DS_REPORT.read_text(encoding="utf-8")) if V6_1_DS_REPORT.is_file() else {}
    mined_count = ds_rep.get("mined_hard_no_strike_samples", 0)

    report = {
        "schema_version": "v6_1_neg10_3f_report_v1",
        "elapsed_seconds": round(time.time() - t0, 1),
        "test_samples": int(len(y)),
        "v6_1_mined_hard_no_strike_samples": mined_count,
        "v6_neg10_3f_oof_thr": met_v6,
        "v6_neg10_3f_oracle_diag": met_v6_orc,
        "v6_1_neg10_3f_oof_thr": met_v6_1,
        "v6_1_neg10_3f_oracle_diag": met_v6_1_orc,
        "v6_1_neg10_folds_oof": v6_1_folds_info,
        "v6_1_neg10_mean_3f_oof": mean_oof_v6_1,
        "per_fight_ap": per_fight,
    }
    out_path = GATE_DIR / "v6_1_neg10_3f_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Register v6.1-neg10 as staging ONLY — do NOT modify v6-neg10, v6-neg6, v6-alpha-night, or v5
    reg = json.loads(REG_PATH.read_text(encoding="utf-8"))
    reg["versions"] = [v for v in reg["versions"] if v.get("version") != "v6.1-neg10"]
    reg["versions"].append({
        "version": "v6.1-neg10",
        "run_id": "v6_1_attentive_tcn_neg10_fold0..2",
        "stage": "staging",
        "annotation_methodology": f"direct_v1_plus_ns2_r1_plus_clean_filtered_hard_no_strike_{mined_count}_attentive_tcn_asl_neg10",
        "dataset_config": "configs/models/action_recognition_v6_1.yaml",
        "training_config": "configs/models/action_training_v6_1_neg10.yaml",
        "metrics_mean_3_folds": mean_oof_v6_1,
        "metrics_locked_test": {
            "test_samples": int(len(y)),
            "primary_macro_average_precision": round(float(met_v6_1["primary_macro_average_precision"]), 4),
            "primary_macro_f1_oof_thr": round(float(met_v6_1["primary_macro_f1"]), 4),
            "all_class_macro_f1_oof_thr": round(float(met_v6_1["all_class_macro_f1"]), 4),
            "primary_macro_f1_oracle_diag": round(float(met_v6_1_orc["primary_macro_f1"]), 4),
            "per_fight_ap": {k: v["v6_1_neg10_3f_ap"] for k, v in per_fight.items()},
            "report_path": "outputs/action-recognition-v6-test-gate/v6_1_neg10_3f_report.json",
            "report_sha256_prefix": sha12(out_path),
        },
        "folds": v6_1_folds_info,
        "notes": (
            f"AttentivePoseTCN + augmentation + ASL (neg_ratio=10.0) sobre v6.1 "
            f"(hard_no_strike re-minado con filtros de cortes/teleports/bordes/wrong_person, n={mined_count}). "
            "Evaluado en test fijo (n=6,951) con cero test peeking. Staging pendiente de revision vs v6-neg10."
        ),
    })
    REG_PATH.write_text(json.dumps(reg, indent=2), encoding="utf-8")

    print("\n========== LOCKED TEST GATE (n=6,951) ==========", flush=True)
    print(
        f"  v6-neg10    (3F) | AP={met_v6['primary_macro_average_precision']:.4f} | "
        f"F1(OOF)={met_v6['primary_macro_f1']:.4f} (all={met_v6['all_class_macro_f1']:.4f}) | "
        f"F1(oracle)={met_v6_orc['primary_macro_f1']:.4f}",
        flush=True,
    )
    print(
        f"  v6.1-neg10  (3F) | AP={met_v6_1['primary_macro_average_precision']:.4f} | "
        f"F1(OOF)={met_v6_1['primary_macro_f1']:.4f} (all={met_v6_1['all_class_macro_f1']:.4f}) | "
        f"F1(oracle)={met_v6_1_orc['primary_macro_f1']:.4f}",
        flush=True,
    )
    print("\n--- Per-class AP & F1 (OOF thr): v6-neg10 3F -> v6.1-neg10 3F ---", flush=True)
    for c in ACTION_CLASSES:
        p6 = met_v6["classes"][c]
        p61 = met_v6_1["classes"][c]
        print(
            f"  {c:13s} | AP {p6['average_precision']:.4f}->{p61['average_precision']:.4f} ({p61['average_precision']-p6['average_precision']:+.4f}) | "
            f"F1 {p6['f1']:.4f}->{p61['f1']:.4f} ({p61['f1']-p6['f1']:+.4f}) [P={p61['precision']:.3f} R={p61['recall']:.3f}]",
            flush=True,
        )
    print("\n--- Per-fight AP ---", flush=True)
    for fid, d in per_fight.items():
        print(f"  {fid:20s} | v6_neg10_3F={d['v6_neg10_3f_ap']:.4f} | v6_1_neg10_3F={d['v6_1_neg10_3f_ap']:.4f}", flush=True)
    print(f"\nSaved {out_path} and registered v6.1-neg10 as staging ({(time.time()-t0)/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
