"""Triple ensemble evaluation: Pose (v6-alpha-night) + Frozen X3D-S + Fine-tuned X3D-S (Fold 0)."""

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
OUT_DIR = ROOT / "outputs/action-recognition-v6-triple/fold0"
POSE_DIR = ROOT / "outputs/action-recognition-v6-m3-hardneg/v6_m3_attentive_tcn"
POSE_NPZ = ROOT / "outputs/action-recognition-v6-m3-hardneg/fold0_features/pose_features.npz"
FROZEN_EMB = ROOT / "outputs/action-recognition-v6-fusion/fold0/x3d_interaction_embeddings.npz"
FROZEN_PROBE = ROOT / "outputs/action-recognition-v6-fusion/v6_alpha_night_fusion_fold0/rgb_probe.pt"
FT_CKPT = ROOT / "outputs/action-recognition-v6-x3d-ft-fast/fold0/x3d_ft_best.pt"
CACHE_DIR = ROOT / "outputs/action-recognition-v6-x3d-ft-fast/fold0/crop_cache"
REG_PATH = ROOT / "configs/models/model_registry.json"


def sha12(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]


def to_model_tensor(batch_u8: torch.Tensor, device: torch.device) -> torch.Tensor:
    x = batch_u8.to(device=device, dtype=torch.float32).permute(0, 4, 1, 2, 3) / 255.0
    mean = torch.tensor([0.45, 0.45, 0.45], device=device, dtype=torch.float32).view(1, 3, 1, 1, 1)
    std = torch.tensor([0.225, 0.225, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1, 1)
    return (x - mean) / std


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    samples = read_samples(ROOT / "data/processed/datasets/action_recognition_v6/samples.jsonl")
    train_full = select_pose_samples(samples, split="train", validation_fold=0, negative_ratio=2.0, seed=20261021)
    val_full = select_pose_samples(samples, split="validation", validation_fold=0, negative_ratio=2.0, seed=20261022)
    split = len(train_full)
    val_ids = {s["sample_id"] for s in val_full}

    # 1. Pose-only probabilities (v6-alpha-night Fold 0)
    ckpt = torch.load(POSE_DIR / "candidate.pt", map_location="cpu", weights_only=False)
    pmodel = build_torch_model(ckpt["name"], int(ckpt["feature_dim"]), len(ckpt["classes"]), **ckpt["parameters"])
    pmodel.load_state_dict(ckpt["state_dict"])
    pmodel.eval()
    with np.load(POSE_NPZ, allow_pickle=False) as arr:
        px = torch.from_numpy(arr["features"][split:, :, :int(ckpt["feature_dim"])])
        pfm = torch.from_numpy(arr["frame_mask"][split:, :, 0])
        y_va = arr["target"][split:].astype(np.float32)
        m_va = arr["target_mask"][split:].astype(bool)
    with torch.no_grad():
        pose_p = torch.sigmoid(pmodel(px, pfm)).numpy()

    # 2. Frozen X3D-S probe probabilities
    probe_sd = torch.load(FROZEN_PROBE, map_location="cpu", weights_only=False)
    emb_meta = json.loads(FROZEN_EMB.with_suffix(".json").read_text(encoding="utf-8"))
    with np.load(FROZEN_EMB, allow_pickle=False) as arr:
        emb_vecs = arr["embeddings"]
    emb_by_id = {sid: emb_vecs[i] for i, sid in enumerate(emb_meta["sample_ids"])}
    mean, std = probe_sd["mean"], probe_sd["std"]
    head_frz = nn.Sequential(nn.Dropout(0.5), nn.Linear(emb_vecs.shape[1], len(ACTION_CLASSES)))
    head_frz.load_state_dict(probe_sd["state_dict"])
    head_frz.eval()

    frz_p = np.zeros_like(pose_p)
    pres_frz = np.zeros(len(val_full), dtype=bool)
    with torch.no_grad():
        for i, s in enumerate(val_full):
            v = emb_by_id.get(s["sample_id"])
            if v is not None:
                vn = (v[None, :] - mean) / std
                frz_p[i] = torch.sigmoid(head_frz(torch.from_numpy(vn.astype(np.float32)))).numpy()[0]
                pres_frz[i] = True

    # 3. Fine-tuned X3D-S probabilities from cached val crops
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
    va_u8 = np.stack(val_clips, axis=0)
    cfg = yaml.safe_load((ROOT / "configs/models/strike_x3d_s.yaml").read_text(encoding="utf-8"))
    ext = cfg["extractor"]
    base = build_model(ROOT / ext["weights_path"], ext["weights_sha256"])
    emb_dim = int(base.embedding_dim) if hasattr(base, "embedding_dim") else 2048
    head_ft = nn.Sequential(nn.Dropout(0.4), nn.Linear(emb_dim, len(ACTION_CLASSES)))
    ft_state = torch.load(FT_CKPT, map_location="cpu", weights_only=False)
    bb_sd = base.backbone.state_dict()
    bb_sd.update(ft_state["backbone_block4"])
    base.backbone.load_state_dict(bb_sd)
    head_ft.load_state_dict(ft_state["head"])
    base = base.to(device).eval()
    head_ft = head_ft.to(device).eval()

    va_loader = DataLoader(TensorDataset(torch.from_numpy(va_u8)), batch_size=16, shuffle=False)
    preds = []
    with torch.no_grad():
        for (bc,) in va_loader:
            x = to_model_tensor(bc, device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = head_ft(base.embeddings(x))
            preds.append(torch.sigmoid(logits.float()).cpu().numpy())
    ft_probs_arr = np.concatenate(preds, axis=0)
    ft_by_id = {val_sids[i]: ft_probs_arr[i] for i in range(len(val_sids))}

    ft_p = np.zeros_like(pose_p)
    pres_ft = np.zeros(len(val_full), dtype=bool)
    for i, s in enumerate(val_full):
        v = ft_by_id.get(s["sample_id"])
        if v is not None:
            ft_p[i] = v
            pres_ft[i] = True

    pres = pres_frz & pres_ft
    print(f"RGB coverage (both Frozen & FT): {int(pres.sum())}/{len(val_full)}", flush=True)

    pose_thr = optimize_thresholds(y_va, pose_p, m_va)
    pose_met = multilabel_metrics(y_va, pose_p, m_va, pose_thr)

    # Conservative AP-gated simplex grid search per class (step 0.10)
    weights: dict[str, dict[str, float]] = {}
    ens_p = pose_p.copy()
    grid = np.linspace(0.0, 1.0, 11)
    for ci, cls in enumerate(ACTION_CLASSES):
        base_ap = float(pose_met["classes"][cls]["average_precision"] or 0.0)
        best_w = (1.0, 0.0, 0.0)
        best_ap_c = base_ap
        best_col = pose_p[:, ci]
        for wf in grid:
            for wt in grid:
                wp = 1.0 - wf - wt
                if wp < -1e-9 or wp < 0.30:  # keep Pose anchor >= 0.30 to stay regularized
                    continue
                wp = max(0.0, wp)
                if wf == 0.0 and wt == 0.0:
                    continue
                col = np.where(pres, wp * pose_p[:, ci] + wf * frz_p[:, ci] + wt * ft_p[:, ci], pose_p[:, ci])
                # Fast single-class AP via sklearn average_precision_score
                known = m_va[:, ci]
                from sklearn.metrics import average_precision_score
                ap_c = float(average_precision_score(y_va[known, ci], col[known]))
                if ap_c > best_ap_c + 1e-4:
                    best_ap_c = ap_c
                    best_w = (round(float(wp), 2), round(float(wf), 2), round(float(wt), 2))
                    best_col = col
        weights[cls] = {"pose": best_w[0], "frozen_rgb": best_w[1], "ft_rgb": best_w[2]}
        ens_p[:, ci] = best_col

    ens_thr = optimize_thresholds(y_va, ens_p, m_va)
    ens_met = multilabel_metrics(y_va, ens_p, m_va, ens_thr)

    frz_rep = json.loads((ROOT / "outputs/action-recognition-v6-fusion/v6_alpha_night_fusion_fold0/report.json").read_text(encoding="utf-8"))["fusion_metrics"]
    ft_rep = json.loads((ROOT / "outputs/action-recognition-v6-x3d-ft-fast/fold0/report.json").read_text(encoding="utf-8"))["ft_fusion_metrics"]

    print("\n=== FOLD 0 COMPARISON (full 1,149 val) ===")
    print(f"  v6-alpha-night (pose)   : primary={pose_met['primary_macro_f1']:.4f} | all={pose_met['all_class_macro_f1']:.4f} | AP={pose_met['primary_macro_average_precision']:.4f}")
    print(f"  v6-alpha-night-fusion   : primary={frz_rep['primary_macro_f1']:.4f} | all={frz_rep['all_class_macro_f1']:.4f} | AP={frz_rep['primary_macro_average_precision']:.4f}")
    print(f"  v6-x3d-ft-fast          : primary={ft_rep['primary_macro_f1']:.4f} | all={ft_rep['all_class_macro_f1']:.4f} | AP={ft_rep['primary_macro_average_precision']:.4f}")
    print(f"  v6-triple-f0 (ensemble) : primary={ens_met['primary_macro_f1']:.4f} | all={ens_met['all_class_macro_f1']:.4f} | AP={ens_met['primary_macro_average_precision']:.4f}")

    print("\nPer-class weights & F1 / AP:")
    for c in ACTION_CLASSES:
        w = weights[c]
        cp, cf, ct, ce = pose_met["classes"][c], frz_rep["classes"][c], ft_rep["classes"][c], ens_met["classes"][c]
        print(
            f"  {c:13s} w=({w['pose']:.2f},{w['frozen_rgb']:.2f},{w['ft_rgb']:.2f}) | "
            f"F1 {cp['f1']:.4f} / {cf['f1']:.4f} / {ct['f1']:.4f} -> {ce['f1']:.4f} | "
            f"P={ce['precision']:.3f} R={ce['recall']:.3f} | "
            f"AP {ce['average_precision']:.4f}"
        )

    report = {
        "schema_version": "v6_triple_ensemble_v1",
        "fold": 0,
        "rgb_coverage_both": int(pres.sum()),
        "val_total": len(val_full),
        "weights": weights,
        "thresholds": ens_thr.tolist(),
        "pose_only_metrics": pose_met,
        "frozen_fusion_metrics": frz_rep,
        "ft_fusion_metrics": ft_rep,
        "triple_metrics": ens_met,
    }
    report_path = OUT_DIR / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Register v6-triple-f0 as staging (never overwrite prior versions)
    reg = json.loads(REG_PATH.read_text(encoding="utf-8"))
    reg["versions"] = [v for v in reg["versions"] if v.get("version") != "v6-triple-f0"]
    reg["versions"].append({
        "version": "v6-triple-f0",
        "run_id": "v6_triple_pose_frozen_ft_fold0",
        "stage": "staging",
        "annotation_methodology": "triple_ensemble_v6_alpha_night_pose_plus_frozen_x3ds_plus_ft_x3ds_ap_gated",
        "weights_per_class": weights,
        "metrics_fold0": {
            "primary_macro_f1": round(ens_met["primary_macro_f1"], 4),
            "all_class_macro_f1": round(ens_met["all_class_macro_f1"], 4),
            "primary_macro_average_precision": round(ens_met["primary_macro_average_precision"], 4),
            "per_class_f1": {c: round(ens_met["classes"][c]["f1"], 4) for c in ACTION_CLASSES},
            "per_class_ap": {c: round(ens_met["classes"][c]["average_precision"], 4) for c in ACTION_CLASSES},
        },
        "report_path": report_path.relative_to(ROOT).as_posix(),
        "report_sha256_prefix": sha12(report_path),
        "notes": (
            "Ensamble triple AP-gated en Fold 0 (Pose v6-alpha-night + Frozen X3D-S + Fine-tuned X3D-S). "
            "Pesos elegidos en Fold 0; pendiente validación OOF en Folds 1 y 2 y gate en test fijo antes de promover."
        ),
    })
    reg["updated_at"] = "2026-12-25"
    REG_PATH.write_text(json.dumps(reg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved {report_path} and registered v6-triple-f0 in model_registry.json")


if __name__ == "__main__":
    main()
