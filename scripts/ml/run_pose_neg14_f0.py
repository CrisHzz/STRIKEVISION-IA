"""Fold-0 test of negative_to_positive_ratio=14.0 (real fight ratio) on locked test set."""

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
NEG14_DIR = ROOT / "outputs/action-recognition-v6-m3-hardneg-neg14/v6_m3_attentive_tcn_neg14"


def sha12(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]


def eval_dir(label: str, d: Path, px: np.ndarray, pfm: np.ndarray, y: np.ndarray, m: np.ndarray, fights: np.ndarray) -> dict:
    ckpt = torch.load(d / "candidate.pt", map_location="cpu", weights_only=False)
    fdim = int(ckpt["feature_dim"])
    model = build_torch_model(ckpt["name"], fdim, len(ckpt["classes"]), **ckpt["parameters"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(torch.from_numpy(px[:, :, :fdim]), torch.from_numpy(pfm))).numpy()

    rep = json.loads((d / "report.json").read_text(encoding="utf-8"))
    t = rep.get("metrics", {}).get("thresholds") or rep.get("thresholds")
    thr = np.asarray([float(t[c]) for c in ACTION_CLASSES], dtype=np.float32)

    met = multilabel_metrics(y, probs, m, thr)
    met_orc = multilabel_metrics(y, probs, m, optimize_thresholds(y, probs, m))
    per_fight = {
        fid: round(float(multilabel_metrics(y[fights == fid], probs[fights == fid], m[fights == fid], thr)["primary_macro_average_precision"]), 4)
        for fid in sorted(set(fights.tolist()))
    }
    return {
        "label": label,
        "val_metrics": rep.get("metrics", {}),
        "test_val_thr": met,
        "test_oracle_diag": met_orc,
        "per_fight_ap": per_fight,
    }


def main() -> None:
    t0 = time.time()
    cfg = Path("configs/models/action_training_v6_m3_hardneg_neg14.yaml")
    if not (NEG14_DIR / "candidate.pt").is_file():
        print("========== TRAINING neg=14.0 FOLD 0 ==========", flush=True)
        r = run_pose_experiment(cfg, "v6_m3_attentive_tcn_neg14", root=ROOT, fold=0)
        print(
            f"[neg=14.0 F0] Done in {(time.time()-t0)/60:.1f} min | val F1={r['metrics']['primary_macro_f1']:.4f} | "
            f"all={r['metrics']['all_class_macro_f1']:.4f} | AP={r['metrics']['primary_macro_average_precision']:.4f}",
            flush=True,
        )

    with np.load(GATE_DIR / "pose_features.npz", allow_pickle=False) as arr:
        px = arr["features"]
        pfm = arr["frame_mask"][:, :, 0]
    with np.load(GATE_DIR / "test_predictions.npz", allow_pickle=False) as arr:
        y = arr["y_test"].astype(np.float32)
        m = arr["m_test"].astype(bool)
        fights = arr["fights"]

    compare = [
        ("neg=6.0  (F0)", ROOT / "outputs/action-recognition-v6-m3-hardneg-neg6/v6_m3_attentive_tcn_neg6"),
        ("neg=10.0 (F0)", ROOT / "outputs/action-recognition-v6-m3-hardneg-neg10/v6_m3_attentive_tcn_neg10"),
        ("neg=14.0 (F0)", NEG14_DIR),
    ]
    results = {}
    print("\n========== FOLD 0 LOCKED TEST CURVE (n=6,951) ==========", flush=True)
    for label, d in compare:
        res = eval_dir(label, d, px, pfm, y, m, fights)
        results[label] = res
        mt = res["test_val_thr"]
        mo = res["test_oracle_diag"]
        print(
            f"  {label:14s} | AP={mt['primary_macro_average_precision']:.4f} | "
            f"F1(val thr)={mt['primary_macro_f1']:.4f} (all={mt['all_class_macro_f1']:.4f}) | "
            f"F1(oracle)={mo['primary_macro_f1']:.4f} | "
            f"ap1={res['per_fight_ap']['adesanya_pereira_1']:.4f} th={res['per_fight_ap']['topuria_holloway']:.4f}",
            flush=True,
        )

    print("\n--- Per-class AP & F1 (val thr): neg=10.0 F0 -> neg=14.0 F0 ---", flush=True)
    m10 = results["neg=10.0 (F0)"]["test_val_thr"]["classes"]
    m14 = results["neg=14.0 (F0)"]["test_val_thr"]["classes"]
    for c in ACTION_CLASSES:
        print(
            f"  {c:13s} | AP {m10[c]['average_precision']:.4f}->{m14[c]['average_precision']:.4f} ({m14[c]['average_precision']-m10[c]['average_precision']:+.4f}) | "
            f"F1 {m10[c]['f1']:.4f}->{m14[c]['f1']:.4f} ({m14[c]['f1']-m10[c]['f1']:+.4f}) [P={m14[c]['precision']:.3f} R={m14[c]['recall']:.3f}]",
            flush=True,
        )

    out_path = GATE_DIR / "neg14_f0_comparison.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} (sha12={sha12(out_path)}) in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
