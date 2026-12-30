"""Build action_recognition_v7 (+3,142 new train actions) and train v7-conformer-neg10-80ep (3F).

Never modifies action_recognition_v6/, action_recognition_v6_1/, or v6-conformer-neg10-80ep.
Keeps the locked test set (adesanya_pereira_1 + topuria_holloway, n=6,951) 100% untouched.
yan_sandhagen R2 is excluded from training (belongs to development_fold=2).
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml

from ufc_tracker.action_recognition.contracts import ACTION_CLASSES
from ufc_tracker.action_recognition.metrics import multilabel_metrics, optimize_thresholds
from ufc_tracker.action_recognition.models import build_torch_model
from ufc_tracker.action_recognition.training import run_pose_experiment

ROOT = Path("c:/Users/Cristian/Documents/UFC TRACKER")
V6_DS = ROOT / "data/processed/datasets/action_recognition_v6"
V7_DS = ROOT / "data/processed/datasets/action_recognition_v7"
ANN_DIR = ROOT / "data/annotations/action_strikes_direct_v1"
V7_CFG = ROOT / "configs/models/action_training_v7_conformer_neg10_80ep.yaml"
V7_OUT = ROOT / "outputs/action-recognition-v7-conformer-neg10-80ep"
V6_OUT = ROOT / "outputs/action-recognition-v6-m3-conformer-neg10-80ep"
GATE_DIR = ROOT / "outputs/action-recognition-v6-test-gate"
REG_PATH = ROOT / "configs/models/model_registry.json"

NEW_TRAIN_ROUNDS = [
    ("nunes_shevchenko_2", "nunes_shevchenko_2__nunes_vs_shevchenko_2__passive_women_round2"),
    ("nunes_shevchenko_2", "nunes_shevchenko_2__nunes_vs_shevchenko_2__passive_women_round3"),
    ("nunes_shevchenko_2", "nunes_shevchenko_2__nunes_vs_shevchenko_2__passive_women_round4"),
    ("nunes_shevchenko_2", "nunes_shevchenko_2__nunes_vs_shevchenko_2__passive_women_round5"),
    ("fiziev_green", "fiziev_green__rafael_fiziev_vs_bobby_green__low_kicks_men_round1"),
    ("fiziev_green", "fiziev_green__rafael_fiziev_vs_bobby_green__low_kicks_men_round2"),
    ("fiziev_green", "fiziev_green__rafael_fiziev_vs_bobby_green__low_kicks_men_round3"),
    ("omalley_zahabi", "omalley_zahabi__sean_omalley_vs_aieman_zahabi__low_kicks_men_round1"),
    ("omalley_zahabi", "omalley_zahabi__sean_omalley_vs_aieman_zahabi__low_kicks_men_round2"),
    ("aldo_stephens", "jose_aldo_vs_jeremy_stephens_ufc_calgary__f9OgQLtROAg__round1"),
    ("aldo_munhoz", "jose_aldo_vs_pedro_munhoz_ufc_265__c7RFEWzjOD4__round1"),
    ("aldo_munhoz", "jose_aldo_vs_pedro_munhoz_ufc_265__c7RFEWzjOD4__round2"),
    ("aldo_munhoz", "jose_aldo_vs_pedro_munhoz_ufc_265__c7RFEWzjOD4__round3"),
    ("holloway_pettis", "max_holloway_vs_anthony_pettis_ufc_206__MJa3hd3JqJc__round1"),
    ("holloway_pettis", "max_holloway_vs_anthony_pettis_ufc_206__MJa3hd3JqJc__round2"),
    ("holloway_pettis", "max_holloway_vs_anthony_pettis_ufc_206__MJa3hd3JqJc__round3"),
]


def sha12(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]


def find_pose_path(round_id: str) -> Path:
    for base in (ROOT / "data/processed/poses_direct_actions", ROOT / "data/processed/poses"):
        matches = list(base.rglob(f"{round_id}/pose.jsonl"))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"pose.jsonl not found for {round_id}")


def find_video_path(round_id: str) -> Path:
    matches = list((ROOT / "data/splits").rglob(f"{round_id}.mp4"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"video not found for {round_id}")


def build_v7_dataset() -> dict:
    V7_DS.mkdir(parents=True, exist_ok=True)
    v6_samples = [json.loads(line) for line in (V6_DS / "samples.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    v6_report = json.loads((V6_DS / "report.json").read_text(encoding="utf-8"))
    existing_ids = {s["sample_id"] for s in v6_samples}
    cls_to_idx = {c: i for i, c in enumerate(ACTION_CLASSES)}

    extra_samples = []
    added_by_fight = Counter()
    for fight_id, round_id in NEW_TRAIN_ROUNDS:
        ann_path = ANN_DIR / f"{round_id}.json"
        if not ann_path.is_file():
            raise FileNotFoundError(f"Missing annotation JSON: {ann_path}")
        ann = json.loads(ann_path.read_text(encoding="utf-8"))
        pose_path = find_pose_path(round_id)
        video_path = find_video_path(round_id)
        fps = float(ann.get("fps", 30.0))

        # Map fighter name -> canonical slot ('1' / '2') deterministically
        fighters = sorted({str(a["fighter"]) for a in ann.get("actions", [])})
        fmap = {f: str(i + 1) for i, f in enumerate(fighters[:2])}

        for a in ann.get("actions", []):
            lbl = str(a["label"])
            if lbl not in cls_to_idx:
                continue
            sid = f"v7:{round_id}:{a['action_id']}"
            if sid in existing_ids:
                continue
            sf, ef = int(a["start_frame"]), int(a["end_frame"])
            target = [0] * len(ACTION_CLASSES)
            target[cls_to_idx[lbl]] = 1
            extra_samples.append({
                "sample_id": sid,
                "sample_type": "positive_action",
                "fight_id": fight_id,
                "video_id": round_id,
                "video_path": video_path.relative_to(ROOT).as_posix(),
                "pose_path": pose_path.relative_to(ROOT).as_posix(),
                "fps": fps,
                "start_frame": sf,
                "end_frame": ef,
                "start_seconds": sf / max(fps, 1e-6),
                "end_seconds": ef / max(fps, 1e-6),
                "attacker": fmap.get(str(a["fighter"]), "1"),
                "target_labels": [lbl],
                "target": target,
                "target_mask": [1] * len(ACTION_CLASSES),
                "source_action_ids": [a["action_id"]],
                "split": "development",
                "development_fold": None,
                "pose_usable": True,
            })
            added_by_fight[fight_id] += 1

    all_samples = v6_samples + extra_samples
    (V7_DS / "samples.jsonl").write_text("\n".join(json.dumps(s) for s in all_samples) + "\n", encoding="utf-8")
    if (V6_DS / "audit_records.jsonl").is_file():
        (V7_DS / "audit_records.jsonl").write_bytes((V6_DS / "audit_records.jsonl").read_bytes())

    cls_counts = Counter()
    for s in all_samples:
        if s.get("sample_type") == "positive_action":
            for lbl in s.get("target_labels", []):
                cls_counts[lbl] += 1

    rep = dict(v6_report)
    rep["generated_at"] = datetime.now(timezone.utc).isoformat()
    rep["rounds"] = int(v6_report["rounds"]) + len(NEW_TRAIN_ROUNDS)
    rep["supervised_samples"] = len(all_samples)
    rep["positive_samples"] = sum(1 for s in all_samples if s.get("sample_type") == "positive_action")
    rep["confirmed_no_strike_samples"] = sum(1 for s in all_samples if s.get("sample_type") == "confirmed_no_strike")
    rep["v7_added_positive_samples"] = len(extra_samples)
    rep["v7_added_by_fight"] = dict(added_by_fight)
    rep["class_counts"] = {c: cls_counts[c] for c in ACTION_CLASSES}
    rep["samples_sha256"] = hashlib.sha256((V7_DS / "samples.jsonl").read_bytes()).hexdigest()
    (V7_DS / "report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"[v7 Dataset] Built {len(all_samples)} samples (+{len(extra_samples)} new positives: {dict(added_by_fight)})", flush=True)
    return rep


def write_v7_config() -> None:
    cfg = {
        "schema_version": "pose_experiment_v1",
        "dataset_root": "data/processed/datasets/action_recognition_v7",
        "output_root": "outputs/action-recognition-v7-conformer-neg10-80ep",
        "seed": 20261021,
        "negative_to_positive_ratio": 10.0,
        "feature_extraction": {"steps": 32, "context_seconds": 0.8, "version": "biomechanics_v1"},
        "training": {"max_epochs": 80, "patience": 20, "lr_scheduler": "cosine", "min_lr": 1e-5},
        "runs": {
            f"v7_conformer_neg10_80ep_fold{f}": {
                "name": "conformer",
                "compress_biomechanics": False,
                "legacy_pose_input": True,
                "loss": {"name": "asl", "gamma_positive": 0.0, "gamma_negative": 2.0, "negative_clip": 0.05, "use_pos_weight": True},
                "augmentation": {
                    "mirror_probability": 0.5,
                    "jitter_steps": 2,
                    "speed_range": [0.85, 1.15],
                    "joint_dropout": 0.04,
                    "frame_dropout": 0.03,
                    "noise_std": 0.005,
                },
            }
            for f in (0, 1, 2)
        },
    }
    V7_CFG.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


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
    v7_rep = build_v7_dataset()
    write_v7_config()

    v7_dirs = []
    for fold in (0, 1, 2):
        run_name = f"v7_conformer_neg10_80ep_fold{fold}"
        out_dir = V7_OUT / (run_name if fold == 0 else f"{run_name}_fold{fold}")
        v7_dirs.append(out_dir)
        if not (out_dir / "candidate.pt").is_file():
            t_f = time.time()
            print(f"\n========== TRAINING v7-conformer-neg10-80ep FOLD {fold} ==========", flush=True)
            r = run_pose_experiment(V7_CFG, run_name, root=ROOT, fold=fold)
            print(
                f"[v7 F{fold}] Done in {(time.time()-t_f)/60:.1f} min | val F1={r['metrics']['primary_macro_f1']:.4f} | "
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

    v6_dirs = [
        V6_OUT / "v6_m3_conformer_neg10_80ep_fold0",
        V6_OUT / "v6_m3_conformer_neg10_80ep_fold1",
        V6_OUT / "v6_m3_conformer_neg10_80ep_fold2",
    ]

    v6_p = np.mean(np.stack([predict_fold(d / "candidate.pt", px, pfm) for d in v6_dirs], axis=0), axis=0)
    v7_p = np.mean(np.stack([predict_fold(d / "candidate.pt", px, pfm) for d in v7_dirs], axis=0), axis=0)
    combo_p = 0.5 * v6_p + 0.5 * v7_p

    thr6 = np.mean(np.stack([load_val_thr(d / "report.json") for d in v6_dirs], axis=0), axis=0)
    thr7 = np.mean(np.stack([load_val_thr(d / "report.json") for d in v7_dirs], axis=0), axis=0)
    thr_c = 0.5 * thr6 + 0.5 * thr7

    met6 = multilabel_metrics(y, v6_p, m, thr6)
    met7 = multilabel_metrics(y, v7_p, m, thr7)
    met7_orc = multilabel_metrics(y, v7_p, m, optimize_thresholds(y, v7_p, m))
    met_c = multilabel_metrics(y, combo_p, m, thr_c)

    out_path = GATE_DIR / "v7_conformer_neg10_80ep_3f_report.json"
    out_path.write_text(
        json.dumps(
            {
                "schema_version": "v7_conformer_neg10_80ep_3f_report_v1",
                "elapsed_seconds": round(time.time() - t0, 1),
                "v7_added_positives": v7_rep["v7_added_positive_samples"],
                "v7_class_counts": v7_rep["class_counts"],
                "v6_conformer_80ep_3f": met6,
                "v7_conformer_80ep_3f": met7,
                "v7_conformer_80ep_3f_oracle": met7_orc,
                "combo_v6_v7_6ckpt": met_c,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Register v7-conformer-neg10-80ep strictly as staging
    reg = json.loads(REG_PATH.read_text(encoding="utf-8"))
    reg["versions"] = [v for v in reg["versions"] if v.get("version") != "v7-conformer-neg10-80ep"]
    reg["versions"].append({
        "version": "v7-conformer-neg10-80ep",
        "run_id": "v7_conformer_neg10_80ep_fold0..2",
        "stage": "staging",
        "annotation_methodology": "v6_plus_ns2_r2r5_plus_fg_r1r3_plus_oz_r1r2_plus_aldo_stephens_munhoz_holloway_pettis_pose_conformer_asl_neg10_80ep_cosine",
        "dataset_config": "data/processed/datasets/action_recognition_v7/report.json",
        "training_config": "configs/models/action_training_v7_conformer_neg10_80ep.yaml",
        "metrics_locked_test": {
            "test_samples": int(len(y)),
            "primary_macro_average_precision": round(float(met7["primary_macro_average_precision"]), 4),
            "primary_macro_f1_oof_thr": round(float(met7["primary_macro_f1"]), 4),
            "all_class_macro_f1_oof_thr": round(float(met7["all_class_macro_f1"]), 4),
            "primary_macro_f1_oracle_diag": round(float(met7_orc["primary_macro_f1"]), 4),
            "report_path": "outputs/action-recognition-v6-test-gate/v7_conformer_neg10_80ep_3f_report.json",
            "report_sha256_prefix": sha12(out_path),
        },
        "notes": "v7 PoseConformer (80ep cosine, neg=10.0) con +16 rounds nuevos (ns2 R2-5, fg R1-3, oz R1-2, aldo_stephens, aldo_munhoz, holloway_pettis). Staging pendiente de revision vs v6-conformer-neg10-80ep.",
    })
    REG_PATH.write_text(json.dumps(reg, indent=2), encoding="utf-8")

    print("\n========== LOCKED TEST GATE: v6 vs v7 (n=6,951) ==========", flush=True)
    print(f"  v6-conformer-80ep (3F) | AP={met6['primary_macro_average_precision']:.4f} | F1(OOF)={met6['primary_macro_f1']:.4f}", flush=True)
    print(f"  v7-conformer-80ep (3F) | AP={met7['primary_macro_average_precision']:.4f} | F1(OOF)={met7['primary_macro_f1']:.4f} | F1(oracle)={met7_orc['primary_macro_f1']:.4f}", flush=True)
    print(f"  combo v6+v7   (6ckpt)  | AP={met_c['primary_macro_average_precision']:.4f} | F1(OOF)={met_c['primary_macro_f1']:.4f}", flush=True)
    for c in ACTION_CLASSES:
        p6 = met6["classes"][c]
        p7 = met7["classes"][c]
        print(
            f"  {c:13s} | AP {p6['average_precision']:.4f}->{p7['average_precision']:.4f} ({p7['average_precision']-p6['average_precision']:+.4f}) | "
            f"F1 {p6['f1']:.4f}->{p7['f1']:.4f} ({p7['f1']-p6['f1']:+.4f})",
            flush=True,
        )
    print(f"\nSaved {out_path} in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
