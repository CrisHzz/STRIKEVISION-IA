# StrikeVision

StrikeVision es un sistema modular de computer vision y deep learning supervisado para analizar el **striking** de peleas de MMA/UFC a partir de video de rounds completos.

El pipeline detecta y rastrea a los dos peleadores (excluyendo al referee), estima su pose y clasifica temporalmente cada golpe. El objetivo final es devolver el round anotado con eventos de golpe y métricas por peleador.

Alcance actual: solo striking. Grappling, clinch prolongado, control en piso y análisis completo de peleas están fuera de alcance por ahora.

## Estado actual del proyecto

El proyecto pasó de un prototipo de detección binaria de golpes a un flujo completo de **reconocimiento de acciones sobre pose** con anotación asistida por agentes de IA y refinamiento auditado.

| Pieza | Estado |
| --- | --- |
| Detección + tracking de peleadores | `PersonDetector` UFC (YOLO-seg + ByteTrack), excluye referee |
| Pose estimation | Pipeline por peleador sobre los tracks, ver sección *Pose estimation* |
| Clasificador de acciones | `TCN` temporal sobre pose, 6 clases: `punch_head`, `punch_body`, `kick_leg`, `kick_body`, `kick_head`, `other_strike` |
| Modelo en producción candidata | **`v5`** (`production_candidate`) |
| Anotación | Directa sobre video completo, con auditoría de identidad y de articulaciones (`action_strikes_direct_v1`) |
| Siguiente etapa | Entrenar `v6-alpha` y ejecutar el plan de mejora ([`docs/plan-finetuning.md`](docs/plan-finetuning.md)) |

### Métricas de `v5`

Promedio de 3 folds (detalle en [`docs/MODEL_REGISTRY.md`](docs/MODEL_REGISTRY.md)):

- `primary_macro_f1`: `0.3634`
- `all_class_macro_f1`: `0.3064`
- `primary_macro_AP`: `0.2816`
- `punch_head` F1 en fold 0: `0.5915`

El registro oficial de versiones (`v2` a `v5`) está en [`configs/models/model_registry.json`](configs/models/model_registry.json).

## Flujo de datos y anotación

Desde `v5` la anotación ya no es manual por ventanas: se hace sobre el round completo en varias pasadas.

```text
Video de round (data/splits)
  -> hojas 4x4 de 16 cuadros consecutivos (scripts/annotation/extract_direct_review_sheets.py)
  -> anotación directa RGB de acciones            -> data/annotations/action_strikes_direct_v1/<pelea>__round<N>.json
  -> pose por peleador                            -> data/processed/poses_direct_actions/<pelea>__round<N>
  -> refinamiento v4:
       auditoría visual de identidad              -> identity_decisions.json
       auditoría de articulaciones (Pass 1 + detalle) -> joint_exclusions.json
       máscaras de geometría                      -> geometry_masks.npz
       validación                                 -> v4_validation.json / v4_validation_masked_context.json
  -> entrenamiento con supervisión enmascarada (src/ufc_tracker/action_recognition/dataset.py)
```

Cada acción queda en uno de dos niveles: utilizable en **modo estricto** (identidad y articulaciones verificadas) o utilizable bajo **supervisión enmascarada** (se enmascaran las articulaciones dudosas y el contexto no verificado).

Cada round refinado genera un reporte en `output/reports/direct_actions/<pelea>/`, y cada pelea completa su `consolidado.md`.

Documentos de referencia:

- [`docs/STRIKE-ANNOTATION-CONTRACT.md`](docs/STRIKE-ANNOTATION-CONTRACT.md): formato de las anotaciones.
- [`docs/Plan de refinamiento post Autoanotacion.md`](docs/Plan%20de%20refinamiento%20post%20Autoanotacion.md): flujo de refinamiento.
- [`docs/PLAN-ANOTACION-DIRECTA-FIGHTS-REMAINING-MIXED.md`](docs/PLAN-ANOTACION-DIRECTA-FIGHTS-REMAINING-MIXED.md): cola de peleas por anotar.
- [`docs/PROMPT-AGENTE-STRIKEVISION.md`](docs/PROMPT-AGENTE-STRIKEVISION.md): prompt del agente de anotación.

## Estructura del repositorio

```text
src/ufc_tracker/
  action_recognition/   dataset, features, modelos TCN, entrenamiento, inferencia, métricas
  annotations/          contratos y utilidades de anotación directa
  detection/            detector de personas
  tracking/             tracking y exportación de tracks de peleadores
  pose/                 estimación de pose
  ml/                   registro de modelos
  strike/               detector binario strike/no-strike (etapa anterior)
  ui/                   apps Gradio y Streamlit
  services/             servicios compartidos de la UI
scripts/
  annotation/           extracción de hojas, refinamiento v4, máscaras, validación
  data/                 manifiestos de splits, descarga y corte de video
  ml/                   pose pipeline, entrenamiento e inferencia, comparación de candidatos
configs/                datasets, entrenamiento y registro de modelos (v1 a v5)
data/                   splits (DVC), anotaciones, metadata, poses procesadas
docs/                   planes, contrato de anotación y registro de modelos
tests/                  pruebas
```

## Laboratorio web local

El proyecto incluye apps locales para probar el pipeline:

- **Gradio**: interfaz principal para video y modelos. Incluye la app de inferencia de acciones y las apps de anotación en `src/ufc_tracker/ui/`.
- **Streamlit**: alternativa para dashboards y exploración de resultados.

```powershell
conda activate strikevision
python -m ufc_tracker.ui.gradio_app
streamlit run src/ufc_tracker/ui/streamlit_app.py
```

Para probar el clasificador consulta [`docs/STRIKE-GRADIO-TESTER.md`](docs/STRIKE-GRADIO-TESTER.md).

## Pose estimation

La pose se estima por peleador sobre los tracks del `PersonDetector` (YOLO-seg + ByteTrack), en coordenadas del frame original.

```text
Round de video
  -> PersonDetector UFC + ByteTrack
  -> fragmentos fighter_track_<id>
  -> estimador de pose
  -> tracking.jsonl + pose.jsonl + pose_preview.mp4 + métricas
```

Pipeline genérico:

```powershell
conda activate strikevision
python -m pip install -e .

# Prueba corta
python scripts/ml/run_pose_pipeline.py `
  --video "data/splits/<categoria>/<round>.mp4" `
  --max-frames 300

# Round completo
python scripts/ml/run_pose_pipeline.py `
  --video "data/splits/<categoria>/<round>.mp4"
```

Artefactos por defecto en `data/processed/poses/<video_stem>/`: `tracking.jsonl`, `pose.jsonl`, `pose_preview.mp4`, `pose_metrics.json`, `run_metadata.json`. Para las anotaciones directas se usa la configuración `configs/app/pose_pipeline_direct_actions.yaml` y la salida va a `data/processed/poses_direct_actions/`.

Métricas principales: `pose_coverage`, `required_keypoint_availability`, `required_keypoint_temporal_continuity` y `mean_inference_ms_per_visible_frame`.

## Entrenamiento y modelos

Las configuraciones viven en `configs/models/`: `action_recognition_v<N>.yaml` (dataset) y `action_training_v<N>.yaml` (entrenamiento), de `v1` a `v5`. Los checkpoints se registran en `configs/models/model_registry.json` con su hash y métricas.

Scripts útiles en `scripts/ml/`:

- `run_action_recognition.py`: entrenamiento y evaluación.
- `prepare_action_recognition_dataset.py`: construcción del dataset.
- `compare_action_candidates.py` y `summarize_action_tournament.py`: comparación de candidatos.
- `run_action_inference_app.py`: app de inferencia.

Plan de mejora vigente ([`docs/plan-finetuning.md`](docs/plan-finetuning.md)): cerrar la brecha de negativos, features biomecánicas, modernización de entrenamiento y arquitectura temporal, fusión pose + RGB y rediseño de `other_strike`.

## Entorno de desarrollo

Hay dos entornos Conda independientes:

- `environment.yml` crea `strikevision`: pose, anotación, interfaces locales, MLflow y DVC.
- `environment-strike-ml.yml` crea `strikevision_ML`: entrenamiento e inferencia de acciones (`requirements-strike-ml.txt`, `torch` CPU). No lo mezcles con el entorno de pose y anotación.

```powershell
conda env create -f environment.yml
conda activate strikevision
python -m pip install -e .
python -m pip check
```

```powershell
conda env create -f environment-strike-ml.yml
conda activate strikevision_ML
```

El paquete `src/ufc_tracker` se instala en modo editable para que funcionen los imports desde scripts, notebooks y tests. Si recreas el entorno, vuelve a ejecutar `python -m pip install -e .`.

## Versionado de datos con DVC

Los videos de `data/splits` están versionados con DVC por categoría (punteros `data/splits/<categoria>.dvc`). El remote local está en `C:\Users\Cristian\Documents\dvc-remotes\strikevision`.

La metadata del dataset se genera con:

```powershell
python scripts/data/build_splits_manifest.py
```

Genera `data/metadata/splits_manifest.csv`, `splits_manifest.json` y `splits_summary_by_category.csv`.

Para versionar videos nuevos:

```powershell
python scripts/data/build_splits_manifest.py
dvc add data/splits/<categoria>
dvc push
```

En Git solo van punteros `.dvc` y metadata; los `.mp4` no deben entrar a Git. Las poses procesadas (`data/processed/**`) están en `.gitignore`.

Las anotaciones de `data/annotations/action_strikes_direct_v1/` y los artefactos de refinamiento de `output/annotation_audits/<pelea>/` (identidad, exclusiones, máscaras y validación) alimentan el entrenamiento y se versionan en Git. Las imágenes intermedias de auditoría se purgan al cerrar cada round.

## Uso de DVC y MLflow

```text
DVC -> versionar videos, rounds, features y datasets.
MLflow -> registrar experimentos, métricas, parámetros y modelos.
```
