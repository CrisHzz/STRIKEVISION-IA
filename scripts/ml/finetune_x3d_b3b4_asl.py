"""Task 2: Fine-tune X3D-S (blocks.3 + blocks.4 + head) on RTX 3060 using cached crops.

Zero OpenCV video decoding: loads all 4,509 cached uint8 clips from crop_cache/.
Adds on-GPU random horizontal flip augmentation + Asymmetric Loss (ASL) + differential
learning rates with cosine schedule. Evaluates standalone RGB and AP-gated Pose+RGB fusion.
"""

from __future__ import annotations

import hashlib
import json
import time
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
CACHE_DIR = ROOT / "outputs/action-recognition-v6-x3d-ft-fast/fold0/crop_cache"
OUT_DIR = ROOT / "outputs/action-recognition-v6-x3d-b3b4-asl/fold0"
POSE_DIR = ROOT / "outputs/action-recognition-v6-m3-hardneg/v6_m3_attentive_tcn"
POSE_NPZ = ROOT / "outputs/action-recognition-v6-m3-hardneg/fold0_features/pose_features.npz"
REG_PATH = ROOT / "configs/models/model_registry.json"


def sha12(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]


def to_model_tensor(batch_u8: torch.Tensor, device: torch.device, *, hflip: bool = False) -> torch.Tensor:
    # (B, T, H, W, C) uint8 -> (B, C, T, H, W) float32 normalized
    x = batch_u8.to(device=device, dtype=torch.float32).permute(0, 4, 1, 2, 3) / 255.0
    if hflip:
        flip_mask = (torch.rand(x.shape[0], device=device) < 0.5).view(-1, 1, 1, 1, 1)
        x = torch.where(flip_mask, torch.flip(x, dims=[4]), x)
    mean = torch.tensor([0.45, 0.45, 0.45], device=device, dtype=torch.float32).view(1, 3, 1, 1, 1)
    std = torch.tensor([0.225, 0.225, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1, 1)
    return (x - mean) / std


def asymmetric_loss_with_pos_weight(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    pos_weight: torch.Tensor,
    *,
    gamma_pos: float = 0.0,
    gamma_neg: float = 2.0,
    clip: float = 0.05,
) -> torch.Tensor:
    probs = torch.sigmoid(logits.float())
    xs_pos = probs
    xs_neg = (1.0 - probs + clip).clamp(max=1.0)
    los_pos = pos_weight * targets * torch.log(xs_pos.clamp(min=1e-7))
    los_neg = (1.0 - targets) * torch.log(xs_neg.clamp(min=1e-7))
    pt = xs_pos * targets + xs_neg * (1.0 - targets)
    gamma = gamma_pos * targets + gamma_neg * (1.0 - targets)
    w = torch.pow((1.0 - pt).clamp(min=0.0), gamma)
    loss = -(los_pos + los_neg) * w
    valid = mask.to(dtype=loss.dtype)
    return (loss * valid).sum() / valid.sum().clamp(min=1.0)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(20261021)
    print(f"[X3D b3+b4 ASL] device={device}", flush=True)

    samples = read_samples(ROOT / "data/processed/datasets/action_recognition_v6/samples.jsonl")
    train_full = select_pose_samples(samples, split="train", validation_fold=0, negative_ratio=2.0, seed=20261021)
    val_full = select_pose_samples(samples, split="validation", validation_fold=0, negative_ratio=2.0, seed=20261022)
    split = len(train_full)
    by_sid = {s["sample_id"]: s for s in train_full + val_full}
    val_ids = {s["sample_id"] for s in val_full}

    # Load ALL cached clips directly from crop_cache/ (ZERO video decoding)
    t0 = time.time()
    tr_clips, tr_ids, va_clips, va_ids = [], [], [], []
    for npz in sorted(CACHE_DIR.glob("*.npz")):
        with np.load(npz, allow_pickle=False) as arr:
            sids = [str(x) for x in arr["sample_ids"].tolist()]
            clips = arr["clips"]
            for i, sid in enumerate(sids):
                if sid not in by_sid:
                    continue
                if sid in val_ids:
                    va_clips.append(clips[i])
                    va_ids.append(sid)
                else:
                    tr_clips.append(clips[i])
                    tr_ids.append(sid)
    tr_u8 = np.stack(tr_clips, axis=0)
    va_u8 = np.stack(va_clips, axis=0)
    y_tr = np.asarray([by_sid[sid]["target"] for sid in tr_ids], dtype=np.float32)
    m_tr = np.asarray([by_sid[sid]["target_mask"] for sid in tr_ids], dtype=np.float32)
    y_va = np.asarray([by_sid[sid]["target"] for sid in va_ids], dtype=np.float32)
    m_va = np.asarray([by_sid[sid]["target_mask"] for sid in va_ids], dtype=bool)
    print(f"[X3D b3+b4 ASL] Loaded cached train={len(tr_ids)}, val={len(va_ids)} in {time.time()-t0:.1f}s", flush=True)

    # Load X3D-S backbone, unfreeze blocks.3 + blocks.4
    cfg = yaml.safe_load((ROOT / "configs/models/strike_x3d_s.yaml").read_text(encoding="utf-8"))
    ext = cfg["extractor"]
    base = build_model(ROOT / ext["weights_path"], ext["weights_sha256"])
    backbone = base.backbone
    for p in backbone.parameters():
        p.requires_grad = False
    b3_params, b4_params = [], []
    for name, p in backbone.named_parameters():
        if name.startswith("blocks.3"):
            p.requires_grad = True
            b3_params.append(p)
        elif name.startswith("blocks.4"):
            p.requires_grad = True
            b4_params.append(p)
    emb_dim = int(base.embedding_dim) if hasattr(base, "embedding_dim") else 2048
    head = nn.Sequential(nn.Dropout(0.45), nn.Linear(emb_dim, len(ACTION_CLASSES))).to(device)
    base = base.to(device)

    pos_w = []
    for c in range(len(ACTION_CLASSES)):
        known = m_tr[:, c] > 0
        pos = y_tr[known, c].sum()
        neg = known.sum() - pos
        pos_w.append(min(15.0, float(neg / max(pos, 1.0))))
    pos_w_t = torch.tensor(pos_w, device=device, dtype=torch.float32)

    print(
        f"[X3D b3+b4 ASL] Trainable params: b3={sum(p.numel() for p in b3_params):,}, "
        f"b4={sum(p.numel() for p in b4_params):,}, head={sum(p.numel() for p in head.parameters()):,}",
        flush=True,
    )
    opt = torch.optim.AdamW([
        {"params": b3_params, "lr": 5e-5, "weight_decay": 0.05},
        {"params": b4_params, "lr": 1.5e-4, "weight_decay": 0.05},
        {"params": head.parameters(), "lr": 1e-3, "weight_decay": 0.05},
    ])
    epochs = 14
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(tr_u8), torch.from_numpy(y_tr), torch.from_numpy(m_tr)),
        batch_size=12,
        shuffle=True,
    )
    va_loader = DataLoader(TensorDataset(torch.from_numpy(va_u8)), batch_size=16, shuffle=False)

    best_score = -1.0
    best_probs = None
    best_met = None
    best_state = None
    stale = 0
    history = []

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        base.train()
        head.train()
        losses = []
        for bc, by, bm in tr_loader:
            x = to_model_tensor(bc, device, hflip=True)
            by, bm = by.to(device), bm.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = head(base.embeddings(x))
                loss = asymmetric_loss_with_pos_weight(logits, by, bm, pos_w_t)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss.item()))
        sched.step()

        base.eval()
        head.eval()
        preds = []
        with torch.no_grad():
            for (bc,) in va_loader:
                x = to_model_tensor(bc, device, hflip=False)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    logits = head(base.embeddings(x))
                preds.append(torch.sigmoid(logits.float()).cpu().numpy())
        va_probs = np.concatenate(preds, axis=0)
        thr = optimize_thresholds(y_va, va_probs, m_va)
        met = multilabel_metrics(y_va, va_probs, m_va, thr)
        f1 = float(met["primary_macro_f1"] or 0.0)
        ap = float(met["primary_macro_average_precision"] or 0.0)
        # Select on balanced score emphasizing AP (less threshold noise) + F1
        score = 0.5 * f1 + 0.5 * ap
        print(f"  [FT b3+b4] Ep {ep:02d} ({time.time()-t_ep:.1f}s) | loss={np.mean(losses):.4f} | RGB F1={f1:.4f} | all={met['all_class_macro_f1']:.4f} | AP={ap:.4f}", flush=True)
        history.append({"epoch": ep, "loss": float(np.mean(losses)), "primary_macro_f1": f1, "all_class_macro_f1": met["all_class_macro_f1"], "primary_AP": ap, "score": score})
        if score > best_score:
            best_score = score
            best_probs = va_probs.copy()
            best_met = met
            best_state = {
                "backbone_b3b4": {k: v.detach().cpu().clone() for k, v in backbone.state_dict().items() if k.startswith(("blocks.3", "blocks.4"))},
                "head": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
            }
            stale = 0
        else:
            stale += 1
            if stale >= 4:
                break

    ckpt_path = OUT_DIR / "x3d_b3b4_best.pt"
    torch.save(best_state, ckpt_path)

    # Evaluate AP-gated fusion vs Pose-only on full 1,149 Fold 0 val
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
        pose_p = torch.sigmoid(pmodel(px, pfm)).numpy()

    ft_by_id = {va_ids[i]: best_probs[i] for i in range(len(va_ids))}
    rgb_full_p = np.zeros_like(pose_p)
    pres_full = np.zeros(len(val_full), dtype=bool)
    for i, s in enumerate(val_full):
        v = ft_by_id.get(s["sample_id"])
        if v is not None:
            rgb_full_p[i] = v
            pres_full[i] = True

    pose_thr = optimize_thresholds(py_va, pose_p, pm_va)
    pose_met = multilabel_metrics(py_va, pose_p, pm_va, pose_thr)

    from sklearn.metrics import average_precision_score
    alphas: dict[str, float] = {}
    fused_p = pose_p.copy()
    for ci, cls in enumerate(ACTION_CLASSES):
        base_ap = float(pose_met["classes"][cls]["average_precision"] or 0.0)
        best_a, best_ap_c, best_col = 0.0, base_ap, pose_p[:, ci]
        known = pm_va[:, ci]
        for a in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60):
            col = np.where(pres_full, (1.0 - a) * pose_p[:, ci] + a * rgb_full_p[:, ci], pose_p[:, ci])
            ap_c = float(average_precision_score(py_va[known, ci], col[known]))
            if ap_c > best_ap_c + 1e-4:
                best_ap_c, best_a, best_col = ap_c, a, col
        alphas[cls] = best_a
        fused_p[:, ci] = best_col

    fused_thr = optimize_thresholds(py_va, fused_p, pm_va)
    fused_met = multilabel_metrics(py_va, fused_p, pm_va, fused_thr)

    print("\n=== STANDALONE RGB b3+b4 ASL (849 covered val) ===")
    print(f"  RGB b3+b4 : primary={best_met['primary_macro_f1']:.4f} all={best_met['all_class_macro_f1']:.4f} AP={best_met['primary_macro_average_precision']:.4f}")
    for c in ACTION_CLASSES:
        cc = best_met["classes"][c]
        print(f"    {c:13s} F1={cc['f1']:.4f} P={cc['precision']:.3f} R={cc['recall']:.3f} AP={cc['average_precision']:.4f}")

    print("\n=== FOLD 0 FUSION (full 1,149 val) ===")
    print(f"  v6-alpha-night (pose) : primary={pose_met['primary_macro_f1']:.4f} | all={pose_met['all_class_macro_f1']:.4f} | AP={pose_met['primary_macro_average_precision']:.4f}")
    print(f"  v6-x3d-b3b4-asl       : primary={fused_met['primary_macro_f1']:.4f} | all={fused_met['all_class_macro_f1']:.4f} | AP={fused_met['primary_macro_average_precision']:.4f}")
    for c in ACTION_CLASSES:
        cp, cf = pose_met["classes"][c], fused_met["classes"][c]
        print(f"  {c:13s} a={alphas[c]:.2f} | F1 {cp['f1']:.4f}->{cf['f1']:.4f} ({cf['f1']-cp['f1']:+.4f}) | AP {cp['average_precision']:.4f}->{cf['average_precision']:.4f} ({cf['average_precision']-cp['average_precision']:+.4f})")

    report = {
        "schema_version": "x3d_b3b4_asl_v1",
        "fold": 0,
        "train_clips": len(tr_ids),
        "val_covered_rgb": len(va_ids),
        "val_total": len(val_full),
        "per_class_alpha": alphas,
        "thresholds": fused_thr.tolist(),
        "rgb_only_metrics": best_met,
        "pose_only_metrics": pose_met,
        "fusion_metrics": fused_met,
        "history": history,
        "checkpoint_sha256_prefix": sha12(ckpt_path),
    }
    report_path = OUT_DIR / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Register v6-x3d-b3b4-asl as staging (keep all prior entries untouched)
    reg = json.loads(REG_PATH.read_text(encoding="utf-8"))
    reg["versions"] = [v for v in reg["versions"] if v.get("version") != "v6-x3d-b3b4-asl"]
    reg["versions"].append({
        "version": "v6-x3d-b3b4-asl",
        "run_id": "v6_x3d_b3b4_asl_fold0",
        "stage": "staging",
        "annotation_methodology": "v6_alpha_night_pose_plus_x3ds_blocks3_4_asl_hflip_ap_gated",
        "per_class_alpha": alphas,
        "metrics_fold0": {
            "primary_macro_f1": round(fused_met["primary_macro_f1"], 4),
            "all_class_macro_f1": round(fused_met["all_class_macro_f1"], 4),
            "primary_macro_average_precision": round(fused_met["primary_macro_average_precision"], 4),
            "per_class_f1": {c: round(fused_met["classes"][c]["f1"], 4) for c in ACTION_CLASSES},
            "per_class_ap": {c: round(fused_met["classes"][c]["average_precision"], 4) for c in ACTION_CLASSES},
        },
        "rgb_only_metrics_covered_val": {
            "primary_macro_f1": round(best_met["primary_macro_f1"], 4),
            "all_class_macro_f1": round(best_met["all_class_macro_f1"], 4),
            "primary_macro_average_precision": round(best_met["primary_macro_average_precision"], 4),
        },
        "checkpoint_sha256_prefix": sha12(ckpt_path),
        "report_sha256_prefix": sha12(report_path),
        "notes": "Fine-tuning de X3D-S blocks.3+4 con flip horizontal RGB + ASL + cosine LR en RTX 3060 sobre crop_cache (0 decodificación).",
    })
    reg["updated_at"] = "2026-12-25"
    REG_PATH.write_text(json.dumps(reg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved {report_path} and registered v6-x3d-b3b4-asl in model_registry.json")


if __name__ == "__main__":
    main()
