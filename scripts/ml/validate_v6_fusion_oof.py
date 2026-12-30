"""Out-of-fold validation of v6-alpha-night-fusion across Folds 0, 1, and 2.

Reuses the cached 12,550 X3D-S interaction-crop embeddings from Fold 0 so ZERO
video decoding is needed. Trains a fresh leak-free RGB probe per fold and evaluates:
  1. Pose-only (v6-alpha-night)
  2. Fusion with frozen Fold-0 alphas (kick_leg=0.10)
  3. Fusion with strict conservative alphas (kick_leg=0.00)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ufc_tracker.action_recognition.contracts import ACTION_CLASSES
from ufc_tracker.action_recognition.metrics import multilabel_metrics, optimize_thresholds
from ufc_tracker.action_recognition.models import build_torch_model
from ufc_tracker.action_recognition.training import read_samples, select_pose_samples

ROOT = Path("c:/Users/Cristian/Documents/UFC TRACKER")
EMB_PATH = ROOT / "outputs/action-recognition-v6-fusion/fold0/x3d_interaction_embeddings.npz"
POSE_BASE = ROOT / "outputs/action-recognition-v6-m3-hardneg"
OUT_PATH = ROOT / "outputs/action-recognition-v6-fusion/oof_validation_report.json"

FROZEN_F0_ALPHAS = {
    "punch_head": 0.35,
    "punch_body": 0.00,
    "kick_leg": 0.10,
    "kick_body": 0.00,
    "kick_head": 0.50,
    "other_strike": 0.50,
}

STRICT_ALPHAS = {
    "punch_head": 0.35,
    "punch_body": 0.00,
    "kick_leg": 0.00,
    "kick_body": 0.00,
    "kick_head": 0.50,
    "other_strike": 0.50,
}


def load_rgb_cache() -> tuple[dict[str, np.ndarray], int]:
    meta = json.loads(EMB_PATH.with_suffix(".json").read_text(encoding="utf-8"))
    with np.load(EMB_PATH, allow_pickle=False) as arr:
        vecs = arr["embeddings"]
    return {sid: vecs[i] for i, sid in enumerate(meta["sample_ids"])}, int(vecs.shape[1])


def align(samples: list[dict], by_id: dict[str, np.ndarray], dim: int) -> tuple[np.ndarray, np.ndarray]:
    out = np.zeros((len(samples), dim), dtype=np.float32)
    pres = np.zeros(len(samples), dtype=np.float32)
    for i, s in enumerate(samples):
        v = by_id.get(s["sample_id"])
        if v is not None:
            out[i] = v
            pres[i] = 1.0
    return out, pres


def apply_blend(pose_p: np.ndarray, rgb_p: np.ndarray, present: np.ndarray, alphas: dict[str, float]) -> np.ndarray:
    out = pose_p.copy()
    mask = present > 0
    for ci, c in enumerate(ACTION_CLASSES):
        a = alphas[c]
        if a > 0:
            out[:, ci] = np.where(mask, (1.0 - a) * pose_p[:, ci] + a * rgb_p[:, ci], pose_p[:, ci])
    return out


def eval_fold(fold: int, samples: list[dict], by_id: dict[str, np.ndarray], rgb_dim: int, device: torch.device) -> dict:
    run_dir = POSE_BASE / ("v6_m3_attentive_tcn" if fold == 0 else f"v6_m3_attentive_tcn_fold{fold}")
    npz_path = POSE_BASE / f"fold{fold}_features/pose_features.npz"

    train = select_pose_samples(samples, split="train", validation_fold=fold, negative_ratio=2.0, seed=20261021)
    val = select_pose_samples(samples, split="validation", validation_fold=fold, negative_ratio=2.0, seed=20261022)
    all_s = train + val
    split = len(train)

    rgb_all, pres_all = align(all_s, by_id, rgb_dim)

    # Load pose logits for this fold
    ckpt = torch.load(run_dir / "candidate.pt", map_location="cpu", weights_only=False)
    pmodel = build_torch_model(ckpt["name"], int(ckpt["feature_dim"]), len(ckpt["classes"]), **ckpt["parameters"])
    pmodel.load_state_dict(ckpt["state_dict"])
    pmodel.eval()
    with np.load(npz_path, allow_pickle=False) as arr:
        x = torch.from_numpy(arr["features"][..., :int(ckpt["feature_dim"])])
        fm = torch.from_numpy(arr["frame_mask"][..., 0])
        y_all = arr["target"].astype(np.float32)
        m_all = arr["target_mask"].astype(bool)
    pl_list = []
    with torch.no_grad():
        for i in range(0, len(x), 256):
            pl_list.append(pmodel(x[i:i + 256], fm[i:i + 256]).numpy())
    pose_val_p = 1.0 / (1.0 + np.exp(-np.concatenate(pl_list, axis=0)[split:].astype(np.float32)))

    pose_thr = optimize_thresholds(y_all[split:], pose_val_p, m_all[split:])
    pose_met = multilabel_metrics(y_all[split:], pose_val_p, m_all[split:], pose_thr)

    # Train fresh leak-free RGB probe strictly on this fold's training set
    tr_idx = np.where(pres_all[:split] > 0)[0]
    mean = rgb_all[tr_idx].mean(axis=0, keepdims=True)
    std = rgb_all[tr_idx].std(axis=0, keepdims=True) + 1e-6
    rgb_norm = (rgb_all - mean) / std

    torch.manual_seed(20261021 + fold)
    head = nn.Sequential(nn.Dropout(0.5), nn.Linear(rgb_dim, len(ACTION_CLASSES))).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.1)
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(rgb_norm[tr_idx]),
            torch.from_numpy(y_all[tr_idx]),
            torch.from_numpy(m_all[tr_idx].astype(np.float32)),
        ),
        batch_size=128,
        shuffle=True,
    )
    pos_w = []
    for c in range(len(ACTION_CLASSES)):
        known = m_all[tr_idx, c]
        pos = y_all[tr_idx][known, c].sum()
        neg = known.sum() - pos
        pos_w.append(min(20.0, float(neg / max(pos, 1.0))))
    pos_w_t = torch.tensor(pos_w, device=device, dtype=torch.float32)

    best_ap = -1.0
    best_rgb_val_p = None
    val_rgb_t = torch.from_numpy(rgb_norm[split:]).to(device)
    for _ep in range(1, 21):
        head.train()
        for bx, by, bm in loader:
            bx, by, bm = bx.to(device), by.to(device), bm.to(device)
            opt.zero_grad()
            bce = nn.functional.binary_cross_entropy_with_logits(head(bx), by, pos_weight=pos_w_t, reduction="none")
            loss = (bce * bm).sum() / bm.sum().clamp(min=1.0)
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            vp = torch.sigmoid(head(val_rgb_t)).cpu().numpy()
        thr = optimize_thresholds(y_all[split:], vp, m_all[split:])
        met = multilabel_metrics(y_all[split:], vp, m_all[split:], thr)
        ap = float(met["primary_macro_average_precision"] or 0.0)
        if ap > best_ap:
            best_ap = ap
            best_rgb_val_p = vp.copy()

    f0_blend = apply_blend(pose_val_p, best_rgb_val_p, pres_all[split:], FROZEN_F0_ALPHAS)
    f0_thr = optimize_thresholds(y_all[split:], f0_blend, m_all[split:])
    f0_met = multilabel_metrics(y_all[split:], f0_blend, m_all[split:], f0_thr)

    strict_blend = apply_blend(pose_val_p, best_rgb_val_p, pres_all[split:], STRICT_ALPHAS)
    strict_thr = optimize_thresholds(y_all[split:], strict_blend, m_all[split:])
    strict_met = multilabel_metrics(y_all[split:], strict_blend, m_all[split:], strict_thr)

    print(
        f"Fold {fold} (RGB cov train={int(pres_all[:split].sum())}/{split} val={int(pres_all[split:].sum())}/{len(val)}):\n"
        f"  Pose-only : primary={pose_met['primary_macro_f1']:.4f} all={pose_met['all_class_macro_f1']:.4f} AP={pose_met['primary_macro_average_precision']:.4f}\n"
        f"  Frozen-F0 : primary={f0_met['primary_macro_f1']:.4f} all={f0_met['all_class_macro_f1']:.4f} AP={f0_met['primary_macro_average_precision']:.4f}\n"
        f"  Strict    : primary={strict_met['primary_macro_f1']:.4f} all={strict_met['all_class_macro_f1']:.4f} AP={strict_met['primary_macro_average_precision']:.4f}"
    )
    return {
        "fold": fold,
        "rgb_coverage_train": int(pres_all[:split].sum()),
        "rgb_coverage_val": int(pres_all[split:].sum()),
        "val_samples": len(val),
        "pose_only": pose_met,
        "fusion_frozen_f0": f0_met,
        "fusion_strict": strict_met,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    by_id, rgb_dim = load_rgb_cache()
    samples = read_samples(ROOT / "data/processed/datasets/action_recognition_v6/samples.jsonl")

    results = [eval_fold(f, samples, by_id, rgb_dim, device) for f in (0, 1, 2)]

    print("\n=== 3-FOLD MEAN COMPARISON (OOF) ===")
    for variant in ("pose_only", "fusion_frozen_f0", "fusion_strict"):
        pm = np.mean([r[variant]["primary_macro_f1"] for r in results])
        am = np.mean([r[variant]["all_class_macro_f1"] for r in results])
        ap = np.mean([r[variant]["primary_macro_average_precision"] for r in results])
        print(f"  {variant:18s} | primary_macro_f1={pm:.4f} | all_class_macro_f1={am:.4f} | primary_AP={ap:.4f}")

    print("\n=== PER-CLASS 3-FOLD MEAN F1 & AP (pose_only vs fusion_strict) ===")
    for c in ACTION_CLASSES:
        pf1 = np.mean([r["pose_only"]["classes"][c]["f1"] for r in results])
        sf1 = np.mean([r["fusion_strict"]["classes"][c]["f1"] for r in results])
        pap = np.mean([r["pose_only"]["classes"][c]["average_precision"] for r in results])
        sap = np.mean([r["fusion_strict"]["classes"][c]["average_precision"] for r in results])
        print(f"  {c:13s} | F1 {pf1:.4f}->{sf1:.4f} ({sf1-pf1:+.4f}) | AP {pap:.4f}->{sap:.4f} ({sap-pap:+.4f})")

    OUT_PATH.write_text(json.dumps({"folds": results, "frozen_f0_alphas": FROZEN_F0_ALPHAS, "strict_alphas": STRICT_ALPHAS}, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_PATH}")


if __name__ == "__main__":
    main()
