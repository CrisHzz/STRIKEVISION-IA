"""Interactive Gradio tester for StrikeVision's v6-conformer-neg10-80ep (3F & combo6).

Reuses the existing pose pipeline + render_pose_preview and adds:
  - 3-fold ensemble inference on CUDA (v6-conformer-neg10-80ep, production_candidate)
  - Optional switch to v6-conformer-neg10-combo6 (6 ckpt), 50ep, or TCN neg10
  - Mision 5 1D temporal NMS (temporal_nms_1d)
  - Interactive controls: pose coverage, threshold offset, other_strike gate
  - Annotated video preview, events table, per-class counts & JSON download
"""

from __future__ import annotations

import json
import uuid
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import gradio as gr
import numpy as np
import torch
import yaml

from ufc_tracker.action_recognition.contracts import ACTION_CLASSES
from ufc_tracker.action_recognition.event_eval import temporal_nms_1d
from ufc_tracker.action_recognition.features import PoseFeatureSpec, extract_pose_sequence
from ufc_tracker.action_recognition.models import build_torch_model
from ufc_tracker.detection.weights import project_root
from ufc_tracker.pose.pipeline import (
    FIGHTER_COLORS_BY_ID,
    load_pose_records,
    render_pose_preview,
    run_pose_pipeline,
)

ROOT = project_root(Path(__file__).resolve())
OUT_ROOT = ROOT / "outputs/action-recognition/gradio_v6_conformer"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CONF80_DIRS = [
    ROOT / "outputs/action-recognition-v6-m3-conformer-neg10-80ep/v6_m3_conformer_neg10_80ep_fold0",
    ROOT / "outputs/action-recognition-v6-m3-conformer-neg10-80ep/v6_m3_conformer_neg10_80ep_fold1",
    ROOT / "outputs/action-recognition-v6-m3-conformer-neg10-80ep/v6_m3_conformer_neg10_80ep_fold2",
]
CONF50_DIRS = [
    ROOT / "outputs/action-recognition-v6-m3-conformer-neg10/v6_m3_conformer_neg10",
    ROOT / "outputs/action-recognition-v6-m3-conformer-neg10/v6_m3_conformer_neg10_fold1_fold1",
    ROOT / "outputs/action-recognition-v6-m3-conformer-neg10/v6_m3_conformer_neg10_fold2_fold2",
]
TCN10_DIRS = [
    ROOT / "outputs/action-recognition-v6-m3-hardneg-neg10/v6_m3_attentive_tcn_neg10",
    ROOT / "outputs/action-recognition-v6-m3-hardneg-neg10/v6_m3_attentive_tcn_neg10_fold1_fold1",
    ROOT / "outputs/action-recognition-v6-m3-hardneg-neg10/v6_m3_attentive_tcn_neg10_fold2_fold2",
]

MODEL_PRESETS = {
    "v6-conformer-neg10-80ep (3F · production_candidate)": CONF80_DIRS,
    "v6-conformer-neg10-combo6 (6 ckpt: 50ep + 80ep)": CONF50_DIRS + CONF80_DIRS,
    "v6-conformer-neg10 (3F · 50ep)": CONF50_DIRS,
    "v6-neg10 (3F · AttentivePoseTCN)": TCN10_DIRS,
}

_MODEL_CACHE: dict[str, tuple[list[tuple[torch.nn.Module, int]], PoseFeatureSpec, np.ndarray]] = {}


def _load_ensemble(preset_name: str) -> tuple[list[tuple[torch.nn.Module, int]], PoseFeatureSpec, np.ndarray]:
    if preset_name in _MODEL_CACHE:
        return _MODEL_CACHE[preset_name]
    dirs = MODEL_PRESETS[preset_name]
    models: list[tuple[torch.nn.Module, int]] = []
    thrs: list[np.ndarray] = []
    spec: PoseFeatureSpec | None = None
    for d in dirs:
        ckpt_path = d / "candidate.pt"
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"No se encontró checkpoint: {ckpt_path}")
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        fdim = int(ck["feature_dim"])
        m = build_torch_model(ck["name"], fdim, len(ck["classes"]), **ck["parameters"])
        m.load_state_dict(ck["state_dict"], strict=True)
        m.to(DEVICE).eval()
        models.append((m, fdim))
        thrs.append(np.asarray(ck["thresholds"], dtype=np.float32))
        if spec is None:
            spec = PoseFeatureSpec(**ck["feature_spec"])
    assert spec is not None
    mean_thr = np.mean(np.stack(thrs, axis=0), axis=0)
    _MODEL_CACHE[preset_name] = (models, spec, mean_thr)
    return _MODEL_CACHE[preset_name]


def analyze_video(
    video_path: str | None,
    frames: int,
    preset_name: str,
    threshold_offset: float,
    min_pose_coverage: float,
    include_other_strike: bool,
    progress=gr.Progress(),
):
    if not video_path:
        raise gr.Error("Carga un video antes de analizarlo.")
    vp = Path(video_path)
    if not vp.is_file():
        raise gr.Error(f"No existe el archivo: {vp}")

    models, spec, base_thr = _load_ensemble(preset_name)
    active_thr = np.clip(base_thr + float(threshold_offset), 0.05, 0.99)
    destination = OUT_ROOT / uuid.uuid4().hex
    destination.mkdir(parents=True, exist_ok=True)
    app_cfg = yaml.safe_load((ROOT / "configs/app/pose_pipeline.yaml").read_text(encoding="utf-8"))

    def pose_progress(stage: str, current: int, total: int) -> None:
        start, width, label = (0.0, 0.35, "Tracking") if stage == "tracking" else (0.35, 0.35, "Estimando poses")
        progress(start + width * min(current / max(total, 1), 1.0), desc=f"{label}: {current}/{total}")

    pose = run_pose_pipeline(
        vp,
        destination,
        tracking_confidence=float(app_cfg.get("tracking_confidence", 0.5)),
        merge_track_fragments=True,
        max_frames=int(frames),
        generate_preview=False,
        progress_callback=pose_progress,
        tracking_device=str(app_cfg.get("tracking_device", "auto")),
    )

    progress(0.72, desc="Extrayendo ventanas temporales...")
    metrics = json.loads(pose.metrics_path.read_text(encoding="utf-8"))
    fps = float(metrics["fps"])
    frame_count = int(metrics["frame_count"])
    records = [r.__dict__ for r in load_pose_records(pose.pose_path)]

    window_frames = max(24, int(round(0.8 * fps)))
    stride = max(1, max(3, window_frames // 8))  # dense stride like Mission 5
    samples: list[dict[str, Any]] = []
    for start in range(0, max(frame_count - window_frames + 1, 0), stride):
        for fighter in ("1", "2"):
            samples.append({
                "sample_id": f"{start}:{fighter}",
                "attacker": fighter,
                "fps": fps,
                "start_frame": start,
                "end_frame": start + window_frames - 1,
                "pose_usable": True,
            })
    if not samples:
        raise gr.Error("El video es demasiado corto para formar una ventana completa.")

    sequences = [extract_pose_sequence(s, records, spec) for s in samples]
    feat_np = np.stack([q["features"] for q in sequences], axis=0).astype(np.float32)
    mask_np = np.stack([q["frame_mask"][:, 0] for q in sequences], axis=0)
    cov_np = np.asarray([float(q["pose_coverage"]) for q in sequences], dtype=np.float32)

    progress(0.80, desc=f"Inferencia GPU ({len(models)} checkpoints)...")
    bs = 256
    fold_preds = []
    with torch.no_grad():
        for model, fdim in models:
            chunks = []
            for i in range(0, len(feat_np), bs):
                xb = torch.from_numpy(feat_np[i:i + bs, :, :fdim]).to(DEVICE)
                mb = torch.from_numpy(mask_np[i:i + bs]).to(DEVICE)
                chunks.append(torch.sigmoid(model(xb, mb)).cpu().numpy())
            fold_preds.append(np.concatenate(chunks, axis=0))
    probs = np.mean(np.stack(fold_preds, axis=0), axis=0)

    # Apply Mision 5 1D temporal NMS directly over window probabilities
    progress(0.86, desc="Aplicando NMS 1D temporal...")
    nms_windows: list[dict[str, Any]] = []
    cov_by_key: dict[tuple[str, int, int], float] = {}
    for i, s in enumerate(samples):
        row = {
            "round_id": vp.stem,
            "fighter_id": s["attacker"],
            "start_frame": int(s["start_frame"]),
            "end_frame": int(s["end_frame"]),
            "fps": fps,
            "pose_coverage": float(cov_np[i]),
            "probabilities": probs[i],
        }
        nms_windows.append(row)
        cov_by_key[(str(s["attacker"]), int(s["start_frame"]), int(s["end_frame"]))] = float(cov_np[i])

    effective_thr = active_thr.copy()
    if not include_other_strike:
        other_idx = ACTION_CLASSES.index("other_strike")
        effective_thr[other_idx] = 2.0  # disable other_strike cleanly

    kept = temporal_nms_1d(
        nms_windows,
        effective_thr,
        fps=fps,
        iou_threshold=0.10,
        minimum_pose_coverage=float(min_pose_coverage),
    )
    for ev in kept:
        ev["pose_coverage"] = cov_by_key.get((str(ev["fighter_id"]), int(ev["start_frame"]), int(ev["end_frame"])), 1.0)
    kept.sort(key=lambda d: (int(d["start_frame"]), str(d["fighter_id"]), -float(d["score"])))
    raw_det_count = sum(int(ev.get("window_count", 1)) for ev in kept)

    by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ev in kept:
        for fi in range(int(ev["start_frame"]), int(ev["end_frame"]) + 1):
            by_frame[fi].append(ev)

    pose_records_obj = load_pose_records(pose.pose_path)
    pose_by_frame: dict[int, dict[str, Any]] = defaultdict(dict)
    for r in pose_records_obj:
        pose_by_frame[r.frame_index][r.fighter_id] = r

    def overlay(frame: np.ndarray, index: int) -> None:
        current: dict[str, dict[str, Any]] = {}
        for ev in by_frame.get(index, []):
            fid = str(ev["fighter_id"])
            if fid not in current or float(ev["score"]) > float(current[fid]["score"]):
                current[fid] = ev
        cv2.rectangle(frame, (0, 0), (min(frame.shape[1], 420), 30), (12, 12, 12), -1)
        if not current:
            cv2.putText(frame, "SIN ACCION CLARA", (12, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (185, 185, 185), 1, cv2.LINE_AA)
            return
        for fid, ev in sorted(current.items()):
            rec = pose_by_frame.get(index, {}).get(fid)
            color = FIGHTER_COLORS_BY_ID.get(fid, (255, 255, 255))
            text = f"ID {fid}  {str(ev['label']).upper().replace('_', ' ')} {float(ev['score']):.0%}"
            (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
            if rec is not None and rec.bbox_xyxy is not None:
                x1, y1, x2, y2 = (int(v) for v in rec.bbox_xyxy)
                x = max(4, min(x1, frame.shape[1] - tw - 14))
                y = y1 - 10
                if y - th - bl - 10 < 30:
                    y = min(frame.shape[0] - 8, y2 + th + bl + 10)
            else:
                x = 8 if fid == "1" else max(8, frame.shape[1] - tw - 14)
                y = 58 if fid == "1" else 88
            cv2.rectangle(frame, (x - 6, y - th - 7), (x + tw + 7, y + bl + 6), color, -1)
            cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (16, 16, 16), 2, cv2.LINE_AA)

    preview_path = destination / "action_preview.mp4"
    progress(0.90, desc="Renderizando video anotado...")
    render_pose_preview(
        vp,
        pose_records_obj,
        preview_path,
        frame_count=frame_count,
        frame_overlay=overlay,
        progress_callback=lambda c, t: progress(0.90 + 0.09 * c / max(t, 1), desc=f"Render: {c}/{t}"),
    )

    counts = Counter(e["label"] for e in kept)
    rows = [
        [
            e["fighter_id"],
            e["label"],
            e["start_frame"],
            e["end_frame"],
            round(int(e["start_frame"]) / fps, 2),
            round(float(e["score"]), 4),
            round(float(e["pose_coverage"]), 2),
        ]
        for e in kept
    ]
    out_json = destination / "events.json"
    summary = {
        "model": preset_name,
        "device": str(DEVICE),
        "checkpoints": len(models),
        "analyzed_frames": frame_count,
        "fps": round(fps, 3),
        "duration_seconds": round(frame_count / max(fps, 1e-6), 2),
        "windows_scored": len(samples),
        "raw_detections_pre_nms": raw_det_count,
        "events_post_nms": len(kept),
        "counts_by_class": dict(counts),
        "active_thresholds": {c: round(float(active_thr[i]), 3) for i, c in enumerate(ACTION_CLASSES)},
    }
    out_json.write_text(json.dumps({**summary, "events": kept}, indent=2), encoding="utf-8")
    progress(1.0, desc="Listo")
    status = (
        f"✅ Listo: **{frame_count}** frames (**{frame_count / max(fps, 1e-6):.1f} s**) · "
        f"**{len(kept)}** eventos tras NMS 1D *(de {raw_det_count} detecciones crudas)*"
    )
    return str(preview_path), rows, summary, status, str(out_json)


def build_app() -> gr.Blocks:
    with gr.Blocks(title="StrikeVision · v6-conformer-neg10-80ep") as app:
        gr.Markdown(
            f"""# StrikeVision ML · Probador `v6-conformer-neg10-80ep`
**Dispositivo:** `{DEVICE}` · **Test fijo (`n=6,951`):** `AP=0.3107` (**+132% vs `v5`**) · `F1(OOF)=0.3691` (**+105% vs `v5`**) · `punch_head AP=0.5459` · `kick_head AP=0.4507` · `kick_leg AP=0.3360` · **FP/min primario (cov): `7.02`**

Sube cualquier clip/round de pelea para probar el **PoseConformer** entrenado desde cero con **NMS 1D temporal**.
*(ID 1 = rojo, ID 2 = morado.)*
"""
        )
        with gr.Row():
            video = gr.Video(label="Video de la pelea", sources=["upload"])
            with gr.Column():
                preset = gr.Dropdown(
                    choices=list(MODEL_PRESETS.keys()),
                    value="v6-conformer-neg10-80ep (3F · production_candidate)",
                    label="Modelo",
                )
                frames = gr.Number(value=1800, minimum=24, maximum=12000, precision=0, label="Frames iniciales a analizar")
                with gr.Row():
                    for name, val in [("30 s", 900), ("1:00", 1800), ("2:00", 3600), ("3:00", 5400), ("5:00", 9000)]:
                        gr.Button(name).click(lambda v=val: v, outputs=frames, queue=False)
                thr_off = gr.Slider(-0.20, 0.15, value=0.0, step=0.01, label="Ajuste de umbral (negativo = más recall, positivo = más precisión)")
                min_cov = gr.Slider(0.0, 0.9, value=0.50, step=0.05, label="Cobertura mínima de pose")
                inc_other = gr.Checkbox(value=False, label="Incluir other_strike (por defecto OFF para evitar FP)")
                btn = gr.Button("Analizar pelea", variant="primary")
                status = gr.Markdown("Carga un video y presiona **Analizar pelea**.")

        preview = gr.Video(label="Video anotado (Pose + IDs + Técnica)")
        table = gr.Dataframe(
            headers=["ID", "Técnica", "Inicio (f)", "Fin (f)", "Seg.", "Prob.", "Cobertura"],
            interactive=False,
            label="Eventos consolidados (post-NMS 1D)",
        )
        with gr.Row():
            meta = gr.JSON(label="Resumen")
            dl = gr.File(label="Descargar events.json")

        btn.click(
            analyze_video,
            inputs=[video, frames, preset, thr_off, min_cov, inc_other],
            outputs=[preview, table, meta, status, dl],
            show_progress="full",
        )
    return app


if __name__ == "__main__":
    build_app().launch(server_name="127.0.0.1", server_port=7860, share=False, inbrowser=False)
