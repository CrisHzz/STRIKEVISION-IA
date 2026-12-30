"""Extract X3D-S interaction-crop embeddings on GPU and train GatedPoseRGBFusion (Mission 4)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ufc_tracker.action_recognition.contracts import ACTION_CLASSES
from ufc_tracker.action_recognition.features import PoseFeatureSpec
from ufc_tracker.action_recognition.fusion import GatedPoseRGBFusion, train_gated_fusion
from ufc_tracker.action_recognition.metrics import multilabel_metrics, optimize_thresholds
from ufc_tracker.action_recognition.models import build_torch_model
from ufc_tracker.action_recognition.rgb import build_x3d_embeddings
from ufc_tracker.action_recognition.training import read_samples, select_pose_samples


def _load_pose_logits(
    ckpt_path: Path,
    features_npz: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (logits, target, target_mask) from a trained temporal pose checkpoint."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_torch_model(
        ckpt["name"],
        int(ckpt["feature_dim"]),
        len(ckpt["classes"]),
        **ckpt["parameters"],
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    with np.load(features_npz, allow_pickle=False) as arr:
        x = torch.from_numpy(arr["features"][..., :int(ckpt["feature_dim"])])
        m = torch.from_numpy(arr["frame_mask"][..., 0])
        y = arr["target"]
        tm = arr["target_mask"]
    logits_list = []
    with torch.no_grad():
        for i in range(0, len(x), 256):
            logits_list.append(model(x[i:i + 256], m[i:i + 256]).numpy())
    return np.concatenate(logits_list, axis=0).astype(np.float32), y.astype(np.float32), tm.astype(bool)


def _align_rgb_embeddings(
    samples: list[dict[str, Any]],
    emb_path: Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Align cached X3D embeddings to `samples` order, returning (rgb_emb, rgb_present)."""
    meta = json.loads(emb_path.with_suffix(".json").read_text(encoding="utf-8"))
    with np.load(emb_path, allow_pickle=False) as arr:
        vectors = arr["embeddings"]
    emb_dim = int(vectors.shape[1])
    by_id = {sid: vectors[idx] for idx, sid in enumerate(meta["sample_ids"])}
    out = np.zeros((len(samples), emb_dim), dtype=np.float32)
    present = np.zeros(len(samples), dtype=np.float32)
    for i, s in enumerate(samples):
        vec = by_id.get(s["sample_id"])
        if vec is not None:
            out[i] = vec
            present[i] = 1.0
    return out, present


def main() -> None:
    parser = argparse.ArgumentParser(description="Mission 4: Pose + X3D-S interaction RGB fusion.")
    parser.add_argument("--dataset-root", type=Path, default=Path("data/processed/datasets/action_recognition_v6"))
    parser.add_argument("--pose-run-dir", type=Path, default=Path("outputs/action-recognition-v6-m3-hardneg/v6_m3_attentive_tcn"))
    parser.add_argument("--feature-cache-npz", type=Path, default=Path("outputs/action-recognition-v6-m3-hardneg/fold0_features/pose_features.npz"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/action-recognition-v6-fusion/fold0"))
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--negative-ratio", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=20261021)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-train-rgb", type=int, default=0, help="0 = all train samples")
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()

    root = Path(".").resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Mission 4] Using device: {device} (batch_size={args.batch_size})", flush=True)

    samples = read_samples(root / args.dataset_root / "samples.jsonl")
    train = select_pose_samples(samples, split="train", validation_fold=args.fold, negative_ratio=args.negative_ratio, seed=args.seed)
    val = select_pose_samples(samples, split="validation", validation_fold=args.fold, negative_ratio=args.negative_ratio, seed=args.seed + 1)
    all_samples = train + val
    split = len(train)
    print(f"[Mission 4] train={len(train)} val={len(val)} total={len(all_samples)}", flush=True)

    # 1. Extract or reuse X3D-S interaction-crop embeddings
    emb_path = args.output_dir / "x3d_interaction_embeddings.npz"
    if not emb_path.is_file():
        t0 = time.time()
        spec = PoseFeatureSpec(steps=32, context_seconds=0.8)
        rgb_targets = val + (train[:args.max_train_rgb] if args.max_train_rgb > 0 else train)
        print(f"[Mission 4] Extracting X3D-S interaction embeddings for {len(rgb_targets)} clips...", flush=True)
        meta = build_x3d_embeddings(root, rgb_targets, emb_path, spec, batch_size=args.batch_size, interaction_crop=True)
        print(f"[Mission 4] Extracted {meta['embedded_samples']}/{meta['requested_samples']} clips in {time.time()-t0:.1f}s", flush=True)
    else:
        print(f"[Mission 4] Reusing cached RGB embeddings: {emb_path}", flush=True)

    rgb_all, present_all = _align_rgb_embeddings(all_samples, emb_path)
    print(f"[Mission 4] RGB coverage: train={int(present_all[:split].sum())}/{split} val={int(present_all[split:].sum())}/{len(val)}", flush=True)

    # 2. Load trained pose logits from v6_m3_attentive_tcn
    pose_npz = args.feature_cache_npz if args.feature_cache_npz.is_file() else (args.pose_run_dir / "pose_features.npz")
    pose_logits, y_all, mask_all = _load_pose_logits(root / args.pose_run_dir / "candidate.pt", root / pose_npz)
    assert len(pose_logits) == len(all_samples), f"Pose logits {len(pose_logits)} != samples {len(all_samples)}"

    # Baseline pose-only metrics on this split
    pose_val_probs = 1.0 / (1.0 + np.exp(-pose_logits[split:]))
    pose_thr = optimize_thresholds(y_all[split:], pose_val_probs, mask_all[split:])
    pose_metrics = multilabel_metrics(y_all[split:], pose_val_probs, mask_all[split:], pose_thr)
    print(f"[Pose-only] primary_macro_f1={pose_metrics['primary_macro_f1']:.4f} all={pose_metrics['all_class_macro_f1']:.4f} AP={pose_metrics['primary_macro_average_precision']:.4f}", flush=True)

    # 3. Train GatedPoseRGBFusion
    model, train_info = train_gated_fusion(
        pose_logits[:split], rgb_all[:split], present_all[:split], y_all[:split], mask_all[:split],
        pose_logits[split:], rgb_all[split:], present_all[split:], y_all[split:], mask_all[split:],
        hidden_dim=128, dropout=0.25, lr=1e-3, weight_decay=1e-2, batch_size=64, epochs=args.epochs, seed=args.seed,
    )
    model.eval()
    with torch.no_grad():
        fused_logits = model(
            torch.from_numpy(pose_logits[split:]).to(device),
            torch.from_numpy(rgb_all[split:]).to(device),
            torch.from_numpy(present_all[split:]).to(device),
        ).cpu().numpy()
    fused_probs = 1.0 / (1.0 + np.exp(-fused_logits))
    fused_thr = optimize_thresholds(y_all[split:], fused_probs, mask_all[split:])
    fused_metrics = multilabel_metrics(y_all[split:], fused_probs, mask_all[split:], fused_thr)
    print(f"[Pose+RGB ] primary_macro_f1={fused_metrics['primary_macro_f1']:.4f} all={fused_metrics['all_class_macro_f1']:.4f} AP={fused_metrics['primary_macro_average_precision']:.4f}", flush=True)

    torch.save({"state_dict": model.state_dict(), "pose_dim": int(pose_logits.shape[1]), "rgb_dim": int(rgb_all.shape[1]), "classes": ACTION_CLASSES, "thresholds": fused_thr.tolist()}, args.output_dir / "fusion.pt")
    report = {
        "schema_version": "pose_rgb_fusion_v1",
        "fold": args.fold,
        "device": str(device),
        "train_samples": split,
        "validation_samples": len(val),
        "rgb_coverage_train": int(present_all[:split].sum()),
        "rgb_coverage_val": int(present_all[split:].sum()),
        "pose_only_metrics": pose_metrics,
        "fusion_metrics": fused_metrics,
        "history": train_info["history"],
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Mission 4] Saved report to {args.output_dir / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
