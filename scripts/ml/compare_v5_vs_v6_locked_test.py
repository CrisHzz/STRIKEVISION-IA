"""Head-to-head locked test-gate comparison: v5 vs v6-alpha-night (3-fold means).

Uses the already-cached pose_features.npz and test_predictions.npz from
outputs/action-recognition-v6-test-gate/ (zero video decoding, ~10 seconds).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ufc_tracker.action_recognition.contracts import ACTION_CLASSES
from ufc_tracker.action_recognition.metrics import multilabel_metrics, optimize_thresholds
from ufc_tracker.action_recognition.models import build_torch_model

ROOT = Path("c:/Users/Cristian/Documents/UFC TRACKER")
GATE_DIR = ROOT / "outputs/action-recognition-v6-test-gate"
V5_BASE = ROOT / "outputs/action-recognition-v4"
V5_DIRS = [
    V5_BASE / "tcn-v4-vh1-and-vh2-all-classes-fold0",
    V5_BASE / "tcn-v4-vh1-and-vh2-all-classes-fold1",
    V5_BASE / "tcn-v4-vh1-and-vh2-all-classes-fold2",
]


def sha12(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]


def load_v5_oof_thresholds() -> np.ndarray | None:
    thrs = []
    for d in V5_DIRS:
        rp = d / "report.json"
        if not rp.is_file():
            return None
        r = json.loads(rp.read_text(encoding="utf-8"))
        t = r.get("metrics", {}).get("thresholds") or r.get("thresholds")
        if not t:
            return None
        thrs.append([float(t[c]) for c in ACTION_CLASSES])
    return np.mean(np.asarray(thrs, dtype=np.float32), axis=0)


def main() -> None:
    with np.load(GATE_DIR / "pose_features.npz", allow_pickle=False) as arr:
        px = arr["features"]
        pfm = arr["frame_mask"][:, :, 0]
    with np.load(GATE_DIR / "test_predictions.npz", allow_pickle=False) as arr:
        y = arr["y_test"].astype(np.float32)
        m = arr["m_test"].astype(bool)
        fights = arr["fights"]
        v6_p = arr["pose_p"]

    v5_folds = []
    for d in V5_DIRS:
        ckpt = torch.load(d / "candidate.pt", map_location="cpu", weights_only=False)
        fdim = int(ckpt["feature_dim"])
        model = build_torch_model(ckpt["name"], fdim, len(ckpt["classes"]), **ckpt["parameters"])
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        with torch.no_grad():
            probs = torch.sigmoid(model(torch.from_numpy(px[:, :, :fdim]), torch.from_numpy(pfm))).numpy()
        v5_folds.append(probs)
    v5_p = np.mean(np.stack(v5_folds, axis=0), axis=0)

    # Load OOF thresholds for both models (zero test peeking)
    v5_thr = load_v5_oof_thresholds()
    oof_v6 = json.loads((ROOT / "outputs/action-recognition-v6-x3d-ft-fast/oof_validation_report.json").read_text(encoding="utf-8"))
    v6_thr = np.mean(
        np.asarray([[float(f["pose_only"]["thresholds"][c]) for c in ACTION_CLASSES] for f in oof_v6["folds"]], dtype=np.float32),
        axis=0,
    )

    v5_oof_met = multilabel_metrics(y, v5_p, m, v5_thr) if v5_thr is not None else None
    v6_oof_met = multilabel_metrics(y, v6_p, m, v6_thr)
    v5_oracle = multilabel_metrics(y, v5_p, m, optimize_thresholds(y, v5_p, m))
    v6_oracle = multilabel_metrics(y, v6_p, m, optimize_thresholds(y, v6_p, m))

    per_fight = {}
    for fid in sorted(set(fights.tolist())):
        sel = fights == fid
        per_fight[fid] = {
            "samples": int(sel.sum()),
            "v5_oof_thr": multilabel_metrics(y[sel], v5_p[sel], m[sel], v5_thr) if v5_thr is not None else None,
            "v6_oof_thr": multilabel_metrics(y[sel], v6_p[sel], m[sel], v6_thr),
            "v5_oracle": multilabel_metrics(y[sel], v5_p[sel], m[sel], optimize_thresholds(y[sel], v5_p[sel], m[sel])),
            "v6_oracle": multilabel_metrics(y[sel], v6_p[sel], m[sel], optimize_thresholds(y[sel], v6_p[sel], m[sel])),
        }

    report = {
        "schema_version": "v5_vs_v6_locked_test_v1",
        "test_samples": int(len(y)),
        "v5_oof_thresholds": {c: round(float(v5_thr[i]), 4) for i, c in enumerate(ACTION_CLASSES)} if v5_thr is not None else None,
        "v6_oof_thresholds": {c: round(float(v6_thr[i]), 4) for i, c in enumerate(ACTION_CLASSES)},
        "v5_3f_oof_thr": v5_oof_met,
        "v6_alpha_night_3f_oof_thr": v6_oof_met,
        "v5_3f_oracle_diag": v5_oracle,
        "v6_alpha_night_3f_oracle_diag": v6_oracle,
        "per_fight": per_fight,
    }
    out_path = GATE_DIR / "v5_vs_v6_locked_test.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== LOCKED TEST GATE: v5 vs v6-alpha-night (n=6,951) ===")
    print(f"  v5 (3F mean)             | AP={v5_oracle['primary_macro_average_precision']:.4f} | F1(OOF thr)={v5_oof_met['primary_macro_f1'] if v5_oof_met else 'N/A'} | F1(oracle diag)={v5_oracle['primary_macro_f1']:.4f}")
    print(f"  v6-alpha-night (3F mean) | AP={v6_oracle['primary_macro_average_precision']:.4f} | F1(OOF thr)={v6_oof_met['primary_macro_f1']:.4f} | F1(oracle diag)={v6_oracle['primary_macro_f1']:.4f}")
    print("\n--- Per-class AP & F1 (oracle diag & OOF thr) ---")
    for c in ACTION_CLASSES:
        p5 = v5_oracle["classes"][c]
        p6 = v6_oracle["classes"][c]
        f5o = v5_oof_met["classes"][c]["f1"] if v5_oof_met else float("nan")
        f6o = v6_oof_met["classes"][c]["f1"]
        print(
            f"  {c:13s} (sup={p6['support']:3d}) | AP {p5['average_precision']:.4f}->{p6['average_precision']:.4f} ({p6['average_precision']-p5['average_precision']:+.4f}) | "
            f"F1(OOF) {f5o:.4f}->{f6o:.4f} ({f6o-f5o:+.4f}) | F1(orc) {p5['f1']:.4f}->{p6['f1']:.4f} ({p6['f1']-p5['f1']:+.4f})"
        )
    print("\n--- Per-fight AP ---")
    for fid, d in per_fight.items():
        ap5 = d["v5_oracle"]["primary_macro_average_precision"]
        ap6 = d["v6_oracle"]["primary_macro_average_precision"]
        print(f"  {fid:20s} (n={d['samples']:4d}) | AP {ap5:.4f}->{ap6:.4f} ({ap6-ap5:+.4f})")
    print(f"\nSaved {out_path} (sha12={sha12(out_path)})")


if __name__ == "__main__":
    main()
