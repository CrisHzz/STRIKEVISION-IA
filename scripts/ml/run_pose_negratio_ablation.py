"""Fold-0 ablation of negative_to_positive_ratio (2.0 vs 4.0 vs 6.0) on v6-alpha-night.

Trains AttentivePoseTCN + augmentation + ASL with exact same hyperparameters
except negative_to_positive_ratio, then evaluates all 3 models apples-to-apples on:
  1. Standard Fold 0 validation report (2:1 for neg=2, 4:1 for neg=4, 6:1 for neg=6)
  2. Locked test set (adesanya_pereira_1 + topuria_holloway, n=6,951) using each
     model's own Fold-0 validation thresholds (zero test peeking).
"""

from __future__ import annotations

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


def eval_on_locked_test(ckpt_path: Path, report_path: Path, px: np.ndarray, pfm: np.ndarray, y: np.ndarray, m: np.ndarray) -> dict:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    fdim = int(ckpt["feature_dim"])
    model = build_torch_model(ckpt["name"], fdim, len(ckpt["classes"]), **ckpt["parameters"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(torch.from_numpy(px[:, :, :fdim]), torch.from_numpy(pfm))).numpy()

    rep = json.loads(report_path.read_text(encoding="utf-8"))
    val_thr_d = rep.get("metrics", {}).get("thresholds") or rep.get("thresholds")
    val_thr = np.asarray([float(val_thr_d[c]) for c in ACTION_CLASSES], dtype=np.float32)

    met_val_thr = multilabel_metrics(y, probs, m, val_thr)
    met_oracle = multilabel_metrics(y, probs, m, optimize_thresholds(y, probs, m))
    return {
        "val_metrics": rep.get("metrics", {}),
        "test_val_thr": met_val_thr,
        "test_oracle_diag": met_oracle,
    }


def main() -> None:
    t0 = time.time()
    # Run neg=4.0 and neg=6.0 on Fold 0
    jobs = [
        ("neg=4.0", Path("configs/models/action_training_v6_m3_hardneg_neg4.yaml"), "v6_m3_attentive_tcn_neg4",
         ROOT / "outputs/action-recognition-v6-m3-hardneg-neg4/v6_m3_attentive_tcn_neg4"),
        ("neg=6.0", Path("configs/models/action_training_v6_m3_hardneg_neg6.yaml"), "v6_m3_attentive_tcn_neg6",
         ROOT / "outputs/action-recognition-v6-m3-hardneg-neg6/v6_m3_attentive_tcn_neg6"),
    ]
    for label, cfg, run_name, out_dir in jobs:
        t_j = time.time()
        print(f"\n========== TRAINING {label} ({run_name}) ==========", flush=True)
        r = run_pose_experiment(cfg, run_name, root=ROOT, fold=0)
        print(
            f"[{label}] Done in {(time.time()-t_j)/60:.1f} min | val F1={r['metrics']['primary_macro_f1']:.4f} | "
            f"all={r['metrics']['all_class_macro_f1']:.4f} | AP={r['metrics']['primary_macro_average_precision']:.4f}",
            flush=True,
        )

    # Evaluate baseline (neg=2.0 Fold 0), neg=4.0, and neg=6.0 on exact same locked test set
    with np.load(GATE_DIR / "pose_features.npz", allow_pickle=False) as arr:
        px = arr["features"]
        pfm = arr["frame_mask"][:, :, 0]
    with np.load(GATE_DIR / "test_predictions.npz", allow_pickle=False) as arr:
        y = arr["y_test"].astype(np.float32)
        m = arr["m_test"].astype(bool)

    entries = [
        ("neg=2.0 (v6-alpha-night F0)", ROOT / "outputs/action-recognition-v6-m3-hardneg/v6_m3_attentive_tcn"),
        ("neg=4.0 (F0)", jobs[0][3]),
        ("neg=6.0 (F0)", jobs[1][3]),
    ]

    summary = {}
    print("\n========== LOCKED TEST COMPARISON (FOLD 0 ONLY, n=6,951) ==========", flush=True)
    for label, d in entries:
        res = eval_on_locked_test(d / "candidate.pt", d / "report.json", px, pfm, y, m)
        summary[label] = res
        mt = res["test_val_thr"]
        mo = res["test_oracle_diag"]
        print(
            f"  {label:28s} | Test AP={mt['primary_macro_average_precision']:.4f} | "
            f"F1(val thr)={mt['primary_macro_f1']:.4f} (all={mt['all_class_macro_f1']:.4f}) | "
            f"F1(oracle)={mo['primary_macro_f1']:.4f}",
            flush=True,
        )
        for c in ACTION_CLASSES:
            mc = mt["classes"][c]
            print(f"    {c:13s} | AP={mc['average_precision']:.4f} | F1={mc['f1']:.4f} (P={mc['precision']:.3f} R={mc['recall']:.3f})", flush=True)

    out_path = GATE_DIR / "negratio_ablation_fold0.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
