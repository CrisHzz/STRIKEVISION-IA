"""Build, evaluate, and register v6-alpha-night-fusion (Fold 0 conservative AP-gated Pose+RGB)."""

from __future__ import annotations

import hashlib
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
POSE_DIR = ROOT / "outputs/action-recognition-v6-m3-hardneg/v6_m3_attentive_tcn"
POSE_NPZ = ROOT / "outputs/action-recognition-v6-m3-hardneg/fold0_features/pose_features.npz"
OUT_DIR = ROOT / "outputs/action-recognition-v6-fusion/v6_alpha_night_fusion_fold0"
REG_PATH = ROOT / "configs/models/model_registry.json"


def sha12(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    samples = read_samples(ROOT / "data/processed/datasets/action_recognition_v6/samples.jsonl")
    train = select_pose_samples(samples, split="train", validation_fold=0, negative_ratio=2.0, seed=20261021)
    val = select_pose_samples(samples, split="validation", validation_fold=0, negative_ratio=2.0, seed=20261022)
    all_samples = train + val
    split = len(train)

    # Align cached X3D-S interaction embeddings
    meta = json.loads(EMB_PATH.with_suffix(".json").read_text(encoding="utf-8"))
    with np.load(EMB_PATH, allow_pickle=False) as arr:
        vecs = arr["embeddings"]
    by_id = {sid: vecs[i] for i, sid in enumerate(meta["sample_ids"])}
    rgb = np.zeros((len(all_samples), vecs.shape[1]), dtype=np.float32)
    present = np.zeros(len(all_samples), dtype=np.float32)
    for i, s in enumerate(all_samples):
        v = by_id.get(s["sample_id"])
        if v is not None:
            rgb[i] = v
            present[i] = 1.0

    # Load v6-alpha-night Fold 0 pose probabilities
    ckpt = torch.load(POSE_DIR / "candidate.pt", map_location="cpu", weights_only=False)
    pmodel = build_torch_model(ckpt["name"], int(ckpt["feature_dim"]), len(ckpt["classes"]), **ckpt["parameters"])
    pmodel.load_state_dict(ckpt["state_dict"])
    pmodel.eval()
    with np.load(POSE_NPZ, allow_pickle=False) as arr:
        x = torch.from_numpy(arr["features"][..., :int(ckpt["feature_dim"])])
        fm = torch.from_numpy(arr["frame_mask"][..., 0])
        y_all = arr["target"].astype(np.float32)
        m_all = arr["target_mask"].astype(bool)
    pose_logits_list = []
    with torch.no_grad():
        for i in range(0, len(x), 256):
            pose_logits_list.append(pmodel(x[i:i + 256], fm[i:i + 256]).numpy())
    pose_logits = np.concatenate(pose_logits_list, axis=0).astype(np.float32)
    pose_val_probs = 1.0 / (1.0 + np.exp(-pose_logits[split:]))

    # Pose-only baseline metrics (exact v6-alpha-night Fold 0)
    pose_thr = optimize_thresholds(y_all[split:], pose_val_probs, m_all[split:])
    pose_met = multilabel_metrics(y_all[split:], pose_val_probs, m_all[split:], pose_thr)

    # Train regularized X3D-S RGB probe on samples with rgb_present == 1
    tr_idx = np.where(present[:split] > 0)[0]
    mean = rgb[tr_idx].mean(axis=0, keepdims=True)
    std = rgb[tr_idx].std(axis=0, keepdims=True) + 1e-6
    rgb_norm = (rgb - mean) / std

    torch.manual_seed(20261021)
    rgb_head = nn.Sequential(nn.Dropout(0.5), nn.Linear(rgb.shape[1], len(ACTION_CLASSES))).to(device)
    opt = torch.optim.AdamW(rgb_head.parameters(), lr=1e-3, weight_decay=0.1)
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
    best_state = None
    best_rgb_val_logits = None
    val_rgb_t = torch.from_numpy(rgb_norm[split:]).to(device)
    for ep in range(1, 21):
        rgb_head.train()
        for bx, by, bm in loader:
            bx, by, bm = bx.to(device), by.to(device), bm.to(device)
            opt.zero_grad()
            bce = nn.functional.binary_cross_entropy_with_logits(rgb_head(bx), by, pos_weight=pos_w_t, reduction="none")
            loss = (bce * bm).sum() / bm.sum().clamp(min=1.0)
            loss.backward()
            opt.step()
        rgb_head.eval()
        with torch.no_grad():
            vl = rgb_head(val_rgb_t).cpu().numpy()
        vp = 1.0 / (1.0 + np.exp(-vl))
        thr = optimize_thresholds(y_all[split:], vp, m_all[split:])
        met = multilabel_metrics(y_all[split:], vp, m_all[split:], thr)
        ap = float(met["primary_macro_average_precision"] or 0.0)
        if ap > best_ap:
            best_ap = ap
            best_state = {k: v.detach().cpu().clone() for k, v in rgb_head.state_dict().items()}
            best_rgb_val_logits = vl.copy()
            rgb_met = met

    rgb_val_probs = 1.0 / (1.0 + np.exp(-best_rgb_val_logits))
    p_present = present[split:, None]

    # Conservative AP-gated per-class alpha selection (require AP gain over pose-only)
    alphas: dict[str, float] = {}
    fused_val_probs = pose_val_probs.copy()
    alpha_grid = (0.0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5)
    for ci, cls in enumerate(ACTION_CLASSES):
        base_ap = float(pose_met["classes"][cls]["average_precision"] or 0.0)
        best_a = 0.0
        best_cls_ap = base_ap
        best_col = pose_val_probs[:, ci]
        for a in alpha_grid[1:]:
            col = np.where(
                p_present[:, 0] > 0,
                (1.0 - a) * pose_val_probs[:, ci] + a * rgb_val_probs[:, ci],
                pose_val_probs[:, ci],
            )
            tmp = pose_val_probs.copy()
            tmp[:, ci] = col
            thr = optimize_thresholds(y_all[split:], tmp, m_all[split:])
            m_tmp = multilabel_metrics(y_all[split:], tmp, m_all[split:], thr)
            ap_c = float(m_tmp["classes"][cls]["average_precision"] or 0.0)
            if ap_c > best_cls_ap + 1e-4:
                best_cls_ap = ap_c
                best_a = a
                best_col = col
        alphas[cls] = best_a
        fused_val_probs[:, ci] = best_col

    fused_thr = optimize_thresholds(y_all[split:], fused_val_probs, m_all[split:])
    fused_met = multilabel_metrics(y_all[split:], fused_val_probs, m_all[split:], fused_thr)

    # Save artifacts
    torch.save({
        "schema": "v6_alpha_night_fusion_rgb_probe_v1",
        "state_dict": best_state,
        "mean": mean,
        "std": std,
        "classes": ACTION_CLASSES,
        "per_class_alpha": alphas,
        "thresholds": fused_thr.tolist(),
    }, OUT_DIR / "rgb_probe.pt")

    report = {
        "schema_version": "v6_alpha_night_fusion_v1",
        "fold": 0,
        "device": str(device),
        "train_samples": split,
        "validation_samples": len(val),
        "rgb_coverage_train": int(present[:split].sum()),
        "rgb_coverage_val": int(present[split:].sum()),
        "selection_rule": "conservative_ap_gated_per_class_alpha",
        "per_class_alpha": alphas,
        "pose_only_metrics": pose_met,
        "rgb_only_metrics": rgb_met,
        "fusion_metrics": fused_met,
    }
    report_path = OUT_DIR / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Register v6-alpha-night-fusion in model_registry.json (keep v5 and v6-alpha-night untouched)
    reg = json.loads(REG_PATH.read_text(encoding="utf-8"))
    reg["versions"] = [v for v in reg["versions"] if v.get("version") != "v6-alpha-night-fusion"]
    reg["versions"].append({
        "version": "v6-alpha-night-fusion",
        "run_id": "v6_alpha_night_fusion_fold0",
        "stage": "staging",
        "annotation_methodology": "v6_alpha_night_pose_plus_x3ds_interaction_rgb_ap_gated_fusion",
        "dataset_config": "configs/models/action_recognition_v6.yaml",
        "pose_base_version": "v6-alpha-night",
        "per_class_alpha": alphas,
        "rgb_coverage_fold0": {
            "train": f"{int(present[:split].sum())}/{split}",
            "val": f"{int(present[split:].sum())}/{len(val)}",
        },
        "metrics_fold0": {
            "primary_macro_f1": round(fused_met["primary_macro_f1"], 4),
            "all_class_macro_f1": round(fused_met["all_class_macro_f1"], 4),
            "primary_macro_average_precision": round(fused_met["primary_macro_average_precision"], 4),
            "per_class_f1": {c: round(fused_met["classes"][c]["f1"], 4) for c in ACTION_CLASSES},
            "per_class_ap": {c: round(fused_met["classes"][c]["average_precision"], 4) for c in ACTION_CLASSES},
        },
        "checkpoint_sha256_prefix": sha12(OUT_DIR / "rgb_probe.pt"),
        "report_sha256_prefix": sha12(report_path),
        "notes": (
            "Fusión residual Pose+RGB (X3D-S interaction crop congelado, α activado solo donde mejora AP "
            "sobre v6-alpha-night Fold 0; pendiente validar OOF en Folds 1 y 2 antes de promover)."
        ),
    })
    reg["updated_at"] = "2026-12-24"
    REG_PATH.write_text(json.dumps(reg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Print comparison
    print("=== v6-alpha-night vs v6-alpha-night-fusion (Fold 0) ===")
    for k in ("primary_macro_f1", "all_class_macro_f1", "primary_macro_average_precision"):
        print(f"  {k:32s} {pose_met[k]:.4f} -> {fused_met[k]:.4f} ({fused_met[k]-pose_met[k]:+.4f})")
    print("\nPer-class (alpha chosen by AP gain):")
    for c in ACTION_CLASSES:
        cp, cf = pose_met["classes"][c], fused_met["classes"][c]
        print(
            f"  {c:13s} alpha={alphas[c]:.2f} | "
            f"F1 {cp['f1']:.4f}->{cf['f1']:.4f} ({cf['f1']-cp['f1']:+.4f}) | "
            f"P {cp['precision']:.3f}->{cf['precision']:.3f} | "
            f"R {cp['recall']:.3f}->{cf['recall']:.3f} | "
            f"AP {cp['average_precision']:.4f}->{cf['average_precision']:.4f} ({cf['average_precision']-cp['average_precision']:+.4f})"
        )


if __name__ == "__main__":
    main()
