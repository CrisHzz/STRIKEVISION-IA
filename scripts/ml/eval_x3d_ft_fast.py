"""Evaluate saved x3d_ft_best.pt against v6-alpha-night and v6-alpha-night-fusion on Fold 0."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ufc_tracker.action_recognition.contracts import ACTION_CLASSES
from ufc_tracker.action_recognition.metrics import multilabel_metrics, optimize_thresholds
from ufc_tracker.action_recognition.models import build_torch_model
from ufc_tracker.action_recognition.training import read_samples, select_pose_samples
from ufc_tracker.strike.model import build_model

ROOT = Path("c:/Users/Cristian/Documents/UFC TRACKER")
OUT_DIR = ROOT / "outputs/action-recognition-v6-x3d-ft-fast/fold0"
CACHE_DIR = OUT_DIR / "crop_cache"
POSE_DIR = ROOT / "outputs/action-recognition-v6-m3-hardneg/v6_m3_attentive_tcn"
POSE_NPZ = ROOT / "outputs/action-recognition-v6-m3-hardneg/fold0_features/pose_features.npz"
FROZEN_REPORT = ROOT / "outputs/action-recognition-v6-fusion/v6_alpha_night_fusion_fold0/report.json"


def sha12(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]


def to_model_tensor(batch_u8: torch.Tensor, device: torch.device) -> torch.Tensor:
    x = batch_u8.to(device=device, dtype=torch.float32).permute(0, 4, 1, 2, 3) / 255.0
    mean = torch.tensor([0.45, 0.45, 0.45], device=device, dtype=torch.float32).view(1, 3, 1, 1, 1)
    std = torch.tensor([0.225, 0.225, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1, 1)
    return (x - mean) / std


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    samples = read_samples(ROOT / "data/processed/datasets/action_recognition_v6/samples.jsonl")
    train_full = select_pose_samples(samples, split="train", validation_fold=0, negative_ratio=2.0, seed=20261021)
    val_full = select_pose_samples(samples, split="validation", validation_fold=0, negative_ratio=2.0, seed=20261022)
    split = len(train_full)
    val_ids = {s["sample_id"] for s in val_full}

    # Load only validation clips from resumable crop_cache
    val_clips: list[np.ndarray] = []
    val_sids: list[str] = []
    for npz in sorted(CACHE_DIR.glob("*.npz")):
        with np.load(npz, allow_pickle=False) as arr:
            sids = [str(x) for x in arr["sample_ids"].tolist()]
            clips = arr["clips"]
            for i, sid in enumerate(sids):
                if sid in val_ids:
                    val_clips.append(clips[i])
                    val_sids.append(sid)
    print(f"Loaded {len(val_sids)}/{len(val_full)} cached val crops.", flush=True)
    va_u8 = np.stack(val_clips, axis=0)

    # Restore fine-tuned X3D-S (blocks.4 + head)
    cfg = yaml.safe_load((ROOT / "configs/models/strike_x3d_s.yaml").read_text(encoding="utf-8"))
    ext = cfg["extractor"]
    base = build_model(ROOT / ext["weights_path"], ext["weights_sha256"])
    emb_dim = int(base.embedding_dim) if hasattr(base, "embedding_dim") else 2048
    head = nn.Sequential(nn.Dropout(0.4), nn.Linear(emb_dim, len(ACTION_CLASSES)))
    ft_state = torch.load(OUT_DIR / "x3d_ft_best.pt", map_location="cpu", weights_only=False)
    bb_sd = base.backbone.state_dict()
    bb_sd.update(ft_state["backbone_block4"])
    base.backbone.load_state_dict(bb_sd)
    head.load_state_dict(ft_state["head"])
    base = base.to(device).eval()
    head = head.to(device).eval()

    va_loader = DataLoader(TensorDataset(torch.from_numpy(va_u8)), batch_size=16, shuffle=False)
    preds = []
    with torch.no_grad():
        for (bc,) in va_loader:
            x = to_model_tensor(bc, device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = head(base.embeddings(x))
            preds.append(torch.sigmoid(logits.float()).cpu().numpy())
    ft_probs = np.concatenate(preds, axis=0)
    ft_by_id = {val_sids[i]: ft_probs[i] for i in range(len(val_sids))}

    # Load v6-alpha-night Fold 0 pose probabilities (FIXED 265 -> 206 slice)
    ckpt = torch.load(POSE_DIR / "candidate.pt", map_location="cpu", weights_only=False)
    pmodel = build_torch_model(ckpt["name"], int(ckpt["feature_dim"]), len(ckpt["classes"]), **ckpt["parameters"])
    pmodel.load_state_dict(ckpt["state_dict"])
    pmodel.eval()
    with np.load(POSE_NPZ, allow_pickle=False) as arr:
        px = torch.from_numpy(arr["features"][split:, :, :int(ckpt["feature_dim"])])
        pfm = torch.from_numpy(arr["frame_mask"][split:, :, 0])
        py_va = arr["target"][split:].astype(np.float32)
        pm_va = arr["target_mask"][split:].astype(bool)
    with torch.no_grad():
        pose_val_p = torch.sigmoid(pmodel(px, pfm)).numpy()

    # Covered-only RGB FT metrics
    cov_idx = [i for i, s in enumerate(val_full) if s["sample_id"] in ft_by_id]
    cov_rgb_p = np.stack([ft_by_id[val_full[i]["sample_id"]] for i in cov_idx], axis=0)
    cov_thr = optimize_thresholds(py_va[cov_idx], cov_rgb_p, pm_va[cov_idx])
    rgb_ft_met = multilabel_metrics(py_va[cov_idx], cov_rgb_p, pm_va[cov_idx], cov_thr)

    # Full 1,149 val arrays (fallback to Pose where RGB missing)
    rgb_full_p = np.zeros_like(pose_val_p)
    pres_full = np.zeros(len(val_full), dtype=bool)
    for i, s in enumerate(val_full):
        v = ft_by_id.get(s["sample_id"])
        if v is not None:
            rgb_full_p[i] = v
            pres_full[i] = True

    pose_thr = optimize_thresholds(py_va, pose_val_p, pm_va)
    pose_met = multilabel_metrics(py_va, pose_val_p, pm_va, pose_thr)
    frozen_report = json.loads(FROZEN_REPORT.read_text(encoding="utf-8"))
    frozen_met = frozen_report["fusion_metrics"]
    frozen_rgb_met = frozen_report["rgb_only_metrics"]

    print("\n=== STANDALONE RGB: Frozen X3D-S vs Fine-tuned X3D-S (849 covered val) ===")
    print(f"  Frozen RGB : primary={frozen_rgb_met['primary_macro_f1']:.4f} all={frozen_rgb_met['all_class_macro_f1']:.4f} AP={frozen_rgb_met['primary_macro_average_precision']:.4f}")
    print(f"  FT RGB     : primary={rgb_ft_met['primary_macro_f1']:.4f} all={rgb_ft_met['all_class_macro_f1']:.4f} AP={rgb_ft_met['primary_macro_average_precision']:.4f}")
    for c in ACTION_CLASSES:
        cf, ct = frozen_rgb_met["classes"][c], rgb_ft_met["classes"][c]
        print(f"    {c:13s} F1 {cf['f1']:.4f}->{ct['f1']:.4f} ({ct['f1']-cf['f1']:+.4f}) | AP {cf['average_precision']:.4f}->{ct['average_precision']:.4f} ({ct['average_precision']-cf['average_precision']:+.4f})")

    print("\n=== UNIFORM BLEND SWEEP: Pose + Fine-tuned X3D-S (full 1,149 val) ===")
    for a in (0.0, 0.15, 0.25, 0.35, 0.45, 0.55):
        bl = np.where(pres_full[:, None], (1.0 - a) * pose_val_p + a * rgb_full_p, pose_val_p)
        thr = optimize_thresholds(py_va, bl, pm_va)
        met = multilabel_metrics(py_va, bl, pm_va, thr)
        print(f"  alpha={a:.2f} | primary={met['primary_macro_f1']:.4f} | all={met['all_class_macro_f1']:.4f} | AP={met['primary_macro_average_precision']:.4f} | ph={met['classes']['punch_head']['f1']:.4f} pb={met['classes']['punch_body']['f1']:.4f} kl={met['classes']['kick_leg']['f1']:.4f} kb={met['classes']['kick_body']['f1']:.4f} kh={met['classes']['kick_head']['f1']:.4f}")

    # Conservative AP-gated per-class fusion (only activate alpha > 0 where AP improves over pose-only)
    alphas: dict[str, float] = {}
    fused_p = pose_val_p.copy()
    for ci, cls in enumerate(ACTION_CLASSES):
        base_ap = float(pose_met["classes"][cls]["average_precision"] or 0.0)
        best_a, best_ap_c, best_col = 0.0, base_ap, pose_val_p[:, ci]
        for a in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60):
            col = np.where(pres_full, (1.0 - a) * pose_val_p[:, ci] + a * rgb_full_p[:, ci], pose_val_p[:, ci])
            tmp = pose_val_p.copy()
            tmp[:, ci] = col
            thr = optimize_thresholds(py_va, tmp, pm_va)
            m_tmp = multilabel_metrics(py_va, tmp, pm_va, thr)
            ap_c = float(m_tmp["classes"][cls]["average_precision"] or 0.0)
            if ap_c > best_ap_c + 1e-4:
                best_ap_c, best_a, best_col = ap_c, a, col
        alphas[cls] = best_a
        fused_p[:, ci] = best_col

    ft_thr = optimize_thresholds(py_va, fused_p, pm_va)
    ft_fused_met = multilabel_metrics(py_va, fused_p, pm_va, ft_thr)

    print("\n=== SIDE-BY-SIDE FOLD 0 (full 1,149 val) ===")
    print(f"  v6-alpha-night (pose)   : primary={pose_met['primary_macro_f1']:.4f} | all={pose_met['all_class_macro_f1']:.4f} | AP={pose_met['primary_macro_average_precision']:.4f}")
    print(f"  v6-alpha-night-fusion   : primary={frozen_met['primary_macro_f1']:.4f} | all={frozen_met['all_class_macro_f1']:.4f} | AP={frozen_met['primary_macro_average_precision']:.4f}")
    print(f"  v6-x3d-ft-fast (AP-gate): primary={ft_fused_met['primary_macro_f1']:.4f} | all={ft_fused_met['all_class_macro_f1']:.4f} | AP={ft_fused_met['primary_macro_average_precision']:.4f}")
    print("\nPer-class (Pose -> Frozen Fusion -> FT Fusion):")
    for c in ACTION_CLASSES:
        cp, cf, ct = pose_met["classes"][c], frozen_met["classes"][c], ft_fused_met["classes"][c]
        print(
            f"  {c:13s} a={alphas[c]:.2f} | "
            f"F1 {cp['f1']:.4f} -> {cf['f1']:.4f} -> {ct['f1']:.4f} ({ct['f1']-cf['f1']:+.4f} vs frz) | "
            f"P={ct['precision']:.3f} R={ct['recall']:.3f} | "
            f"AP {cp['average_precision']:.4f} -> {cf['average_precision']:.4f} -> {ct['average_precision']:.4f}"
        )

    report = {
        "schema_version": "x3d_ft_fast_v1",
        "fold": 0,
        "val_covered_rgb": len(cov_idx),
        "val_total": len(val_full),
        "per_class_alpha": alphas,
        "thresholds": ft_thr.tolist(),
        "rgb_only_frozen_metrics": frozen_rgb_met,
        "rgb_only_ft_metrics": rgb_ft_met,
        "pose_only_metrics": pose_met,
        "frozen_fusion_metrics": frozen_met,
        "ft_fusion_metrics": ft_fused_met,
        "checkpoint_sha256_prefix": sha12(OUT_DIR / "x3d_ft_best.pt"),
    }
    report_path = OUT_DIR / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {report_path} (ckpt sha12={report['checkpoint_sha256_prefix']})", flush=True)


if __name__ == "__main__":
    main()
