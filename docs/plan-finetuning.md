# Plan de Mejora y Fine-Tuning Post-Escalamiento de Datos (`StrikeVision ML`)

**Fecha de creación:** 2026-12-02  
**Modelo de referencia:** `v5` (`tcn-v4-vh1-and-vh2-all-classes-fold0..2` en `configs/models/model_registry.json`)  
**Objetivo:** Convertir el escalamiento del catálogo completo (~19,300–22,700 acciones positivas utilizables bajo supervisión enmascarada) en mejoras sustanciales de **F1 Score** en todas las clases —apuntando a **`0.78–0.84` en `punch_head`** y **`0.68–0.77` en `primary_macro_f1`**— mediante mejoras de datos negativos/validación, ingeniería de features, arquitectura temporal, entrenamiento y fusión multimodal Pose + RGB.

---

## 1. Estado Base (`v5`) y Punto de Partida del Catálogo

### 1.1 Métricas medidas de `v5` (Fold 0 y media de 3 folds)

Fuente: `outputs/action-recognition-v4/tcn-v4-vh1-and-vh2-all-classes-fold0/report.json` y `configs/models/model_registry.json`.

| Clase | Soporte Val (Fold 0) | Precision (F0) | Recall (F0) | F1 Fold 0 | F1 Media 3 Folds | AP Fold 0 | Cuello de botella principal |
|---|---:|---:|---:|---:|---:|---:|---|
| `punch_head` | 270 | 0.5292 | 0.6704 | **0.5915** | 0.5890 | 0.6299 | Baja precisión por fintas, guardia alta y oclusiones en pose 2D |
| `punch_body` | 68 | 0.3537 | 0.4265 | **0.3867** | 0.2570 | 0.2694 | Poco soporte en entrenamiento y confusión con `punch_head` |
| `kick_leg` | 53 | 0.3770 | 0.4340 | **0.4035** | 0.4147 | 0.3142 | Falta más variedad de estilos y features de pierna vs. rival |
| `kick_body` | 24 | 0.1287 | 0.5417 | **0.2080** | 0.2925 | 0.1165 | Precisión muy baja (`12.9%`) y soporte diminuto |
| `kick_head` | 20 | 0.2917 | 0.3500 | **0.3182** | 0.2638 | 0.1865 | Pocos ejemplos (`~105–110`) y alta varianza en validación |
| `other_strike` | 5 | 0.0192 | 0.4000 | **0.0367** | 0.0215 | 0.0130 | Clase heterogénea (codos, rodillas, clinch) + `support=5` |
| **`primary_macro_f1`** | 435 | — | — | **0.3816** | **0.3634** | **0.3033** | — |
| **`all_class_macro_f1`** | 440 | — | — | **0.3241** | **0.3064** | — | Penalizado por `other_strike` |

### 1.2 Inventario del catálogo al 2026-12-02

- **Base `v5`:**
  - Corpus legacy (`strike_actions_v1` 34 rds + `zhang_joanna_trial` 5 rds + `joanna_andrade_trial` 5 rds = 44 rds): `2,729` positivas (`1,855` `punch_head`, `162` `punch_body`, `354` `kick_leg`, `224` `kick_body`, `95` `kick_head`, `39` `other_strike`).
  - `volkanovski_holloway_ii` (5 rds): `880` golpes etiquetados (`897` ítems con `17` `ambiguous`) → `500` estricto / **`862`** enmascaradas utilizables.
  - `volkanovski_holloway_i` (5 rds): `802` golpes etiquetados (`859` ítems con `57` `ambiguous`), `770` referenciadas en `model_registry.json` para `v5` (pendiente de auditoría `v4` en `output/annotation_audits/`).
- **Ya refinadas post-`v5` (4 peleas de Edson Barboza, 14 rounds):** `1,534` en bruto → `560` estricto (`36.5%`) / **`1,367`** utilizables bajo supervisión enmascarada (`89.1%`):
  - `barboza_hooker` (3 rds): `453` bruto / `240` estricto / `409` enmascarado
  - `barboza_felder_i` (3 rds): `431` bruto / `152` estricto / `408` enmascarado
  - `barboza_felder_ii` (3 rds): `400` bruto / `114` estricto / `344` enmascarado
  - `barboza_yusuff` (5 rds): `250` bruto / `54` estricto / `206` enmascarado
- **Pendiente de anotar / auditar:**
  - **Colección 2** (`data/metadata/second_fight_collection_manifest.json`): **26 peleas sin anotar (`110` rds, `542.3` min)** enfocadas en `punch_body` (11 peleas), `kick_body` (7 peleas), `kick_leg` (6+1 peleas) y `kick_head` (3 peleas) + **1 pelea (`Volkanovski-Holloway I`, 5 rds)** pendiente de auditoría `v4`.
  - **Colección 1** (`data/metadata/splits_manifest.csv`): **3 peleas + 1 round (`11` rds, `55.1` min)**: `fiziev_green` (3 rds `low_kicks_men`), `omalley_zahabi` (2 rds `low_kicks_men`), `nunes_shevchenko_2` (5 rds `passive_women`) y `1` round de `yan_sandhagen`.
- **Proyección total al completar el catálogo:** `~19,300 – 22,700` acciones positivas utilizables (~4.4x–5.2x frente a `v5`), con especial crecimiento en `punch_body` (~5x), `kick_body` (~4.5x), `kick_leg` (~3.5x) y `kick_head` (~5x).

---

## 2. Hoja de Ruta por Misiones

> [!IMPORTANT]
> Ejecutar estas misiones en secuencia incremental validando siempre contra un benchmark fijo limpio, para aislar cuánto aporta cada cambio respecto al escalado puro de datos.

### Misión 1: Cerrar la brecha de negativos (`no_strike`) y limpiar la validación (`v4`)
- **Diagnóstico actual (`src/ufc_tracker/action_recognition/dataset.py`):**
  - Las rondas directas de Colección 2 **no contienen intervalos `no_strike`** (`per_round_source[video_id] = []`); sus máscaras cubren solo ventanas alrededor de acciones positivas.
  - Todo el conjunto de negativos proviene de Colección 1 legacy, donde los folds de validación (`aldo_font`, `fiziev_bahamondes` en `configs/models/action_recognition_v5.yaml`) están sin auditoría `v4` frame-a-frame y tienen muy poco soporte en patadas (`24` `kick_body`, `20` `kick_head`, `5` `other_strike` en Fold 0).
- **Acciones:**
  1. **Anotar los 11 rounds pendientes de Colección 1**: priorizar `nunes_shevchenko_2` (5 rds de ritmo pasivo/fintas para reducir falsos positivos), `fiziev_green` (3 rds) y `omalley_zahabi` (2 rds) para reforzar `kick_leg` + negativos, y el round faltante de `yan_sandhagen`.
  2. **Generar negativos duros (`hard no_strike`) desde Colección 2**: minar intervalos fuera de `actions` donde haya alta velocidad de muñecas/piernas (fintas, cambios de guardia, amagues) y validarlos visualmente con el flujo rápido `v4`.
  3. **Auditar `Volkanovski vs. Holloway I` en `v4`** para unificar su procedencia con `AuditedPose`.
  4. **Construir un benchmark de validación `v6` auditado en `v4`**: pasar los splits de validación/test por refinamiento `v4` (identidad + `joint_exclusions`) y garantizar mínimo `~50+` muestras por clase principal en validación (manteniendo el split `v5` solo para comparar históricamente).
- **Criterio de éxito:** negativos verificados creciendo en proporción al corpus positivo y validación limpia con baja varianza en `kick_body` y `kick_head`.

---

### Misión 2: Ingeniería de features relacionales y biomecánicas (`features.py`)
- **Diagnóstico actual (`src/ufc_tracker/action_recognition/features.py`):**
  - `extract_pose_sequence` entrega únicamente `(positions, velocity, confidence, point_mask, frame_mask)` normalizados por el tamaño de cadera/hombro del atacante. No existen features explícitas entre atacante y zonas objetivo del oponente.
  - En `src/ufc_tracker/action_recognition/training.py` (`pose_training_loader`), solo se pasa `frame_mask[:, :, 0]` al pooling del modelo, ignorando la máscara de visibilidad del rival (`frame_mask[:, :, 1]`).
- **Acciones:**
  1. **Vectores y distancias atacante → zonas del rival** (enmascaradas a `0` cuando el rival no está `verified` en ese frame):
     - Distancia normalizada de `left_wrist` y `right_wrist` hacia: cabeza (`nose`, `ears`), torso (`shoulders`, `hips`) y guardia.
     - Distancia normalizada de `left_ankle` y `right_ankle` hacia: piernas (`knees`, `ankles`), torso y cabeza del rival.
     - **Velocidad de cierre (`closing velocity`)** extremidad → zona objetivo (distingue aproximación/impacto real de retroceso o guardia).
  2. **Features cinemáticas del atacante:**
     - Ángulos articulares de extensión de codos (`shoulder–elbow–wrist`) y rodillas (`hip–knee–ankle`).
     - Segunda derivada (aceleración de muñeca y tobillo).
     - Altura relativa de muñeca/tobillo respecto a la línea de hombros y caderas (separa `punch_head` vs `punch_body` y `kick_leg` vs `kick_body` vs `kick_head`).
     - Rotación/ancho proyectado de hombros (`left_shoulder ↔ right_shoulder`) y cadera.
  3. **Exponer máscara del oponente** (`frame_mask[:, :, 1]`) al modelo y a las ramas relacionales.
- **Criterio de éxito:** mejora medible en separación `punch_head` vs `punch_body` y `kick_leg` vs `kick_body` entrenando en CPU antes de pasar a RGB.

---

### Misión 3: Modernizar entrenamiento, augmentation y arquitectura temporal (`models.py` y `training.py`)
- **Diagnóstico actual (`src/ufc_tracker/action_recognition/models.py` y `training.py`):**
  - `PoseTCN` aplica **average pooling uniforme** sobre los `32` pasos (`0.8 s`), diluyendo golpes explosivos de `4–6` frames (`~0.15 s`) como jabs y rectos.
  - `pose_training_loader` no aplica **ninguna aumentación de datos** sobre las secuencias cacheadas.
  - La función de pérdida usa `masked_bce_with_logits` con `_pos_weight` capado a `20.0`, lo que sigue permitiendo dominio de `punch_head` y exceso de falsos positivos en `kick_body` (`Precision = 0.129`).
- **Acciones:**
  1. **Data Augmentation biomecánica en entrenamiento:**
     - **Espejo horizontal anatómico (L↔R)**: invertir `x` y `vx` e intercambiar los índices de keypoints `left_* ↔ right_*` (duplica la variedad de guardias ortodoxa/zurda).
     - **Jitter temporal y time-warping leve**: desplazar `±1–3` frames el centro de ventana y re-muestrear velocidad (`0.85x–1.15x`).
     - **Dropout estructurado de joints/frames** + ruido gaussiano leve en `(x, y)` para robustez ante oclusiones parciales.
  2. **Arquitectura temporal multi-escala con atención:**
     - Migrar de `PoseTCN` plano a `AttentivePoseTCN` con convoluciones dilatadas (`dilation=1,2,4`) o bloque **Conformer/Transformer ligero** de 32–48 pasos para capturar picos breves sin perder el contexto largo de patadas.
     - Evaluar contexto extendido o multi-escala (`0.6 s` + `1.2 s` / `steps=48`).
  3. **Optimización de pérdida y muestreo:**
     - Probar **Focal Loss / Asymmetric Loss (`ASL`)** sobre etiquetas conocidas (`target_mask`) + muestreo balanceado por clase/pelea.
     - **Hard Negative Mining**: sobre-muestrear ventanas `no_strike` con alta velocidad de brazos/piernas donde el modelo falla más.
- **Criterio de éxito:** `primary_macro_f1` en **solo pose** subiendo al rango **`0.60 – 0.68`** y `punch_head` alrededor de **`0.70 – 0.76`**.

---

### Misión 4: Fusión Multimodal Pose + RGB en interacción (`rgb.py`)
- **Diagnóstico actual (`src/ufc_tracker/action_recognition/rgb.py` y `configs/models/strike_x3d_s.yaml`):**
  - `run_x3d_linear_probe` usa un `X3D-S` completamente congelado (`frozen: true`, Kinetics-400) y recorta **únicamente el `bbox` del atacante** (`_crop`), dejando muchas veces fuera la cabeza o el cuerpo del rival, sin interactuar con las poses auditadas.
  - La pose 2D por sí sola choca contra su techo cuando hay oclusión de guantes en guardia cerrada o fintas rápidas sin contacto.
- **Acciones:**
  1. **Crop de interacción (atacante + rival):** construir el bounding box como la unión del atacante y la región relevante del oponente (con padding conservador) usando `AuditedPose` / `identity_decisions.json` para evitar contaminar con árbitros.
  2. **Fine-tuning parcial del backbone visual (en GPU):** descongelar los últimos bloques de `X3D-S` (o probar un encoder espaciotemporal moderno ligero / flujo + RGB) entrenado directamente sobre acciones de UFC.
  3. **Arquitectura de Fusión (`Pose + RGB`):** fusionar los embeddings temporales de pose auditada con los embeddings visuales por ventana mediante **gated fusion** o **cross-attention**, permitiendo al modelo apoyarse más en pose cuando hay desenfoque de cámara y más en RGB cuando hay oclusión o duda de contacto.
- **Criterio de éxito:** salto fuerte en **precisión** de `punch_head` (hacia **`0.78 – 0.84`** F1), `punch_body` (`0.68 – 0.76`) y `other_strike`.

---

### Misión 5: Rediseño de `other_strike`, ensambles y evaluación en timeline continuo
- **Diagnóstico actual:** `other_strike` mezcla codos, rodillas, golpes giratorios y golpes en clinch bajo una sola clase heterogénea (`AP = 0.013` en `v5`), mientras que la evaluación actual mide ventanas aisladas con ratio fijo 2:1 de negativos.
- **Acciones:**
  1. **Sub-tipado auxiliar en `other_strike`:** etiquetar o separar cabezas auxiliares (`elbow`, `knee`, `clinch/misc`) para el entrenamiento multimodal (agregables si se mantienen 6 salidas públicas).
  2. **Ensamble multi-fold + multimodal:** combinar predicciones calibradas (Platt / *temperature scaling*) de los 3–5 folds de `Pose + RGB` + `AttentivePoseTCN`.
  3. **Evaluación continua de punta a punta (`inference.py`):** medir detección por eventos sobre rondas completas con **NMS 1D temporal** y **Event-level F1 / mAP@IoU**, verificando tasa real de falsos positivos por minuto de pelea.

---

## 3. Proyección Consolidada de F1 Score por Etapa

> [!NOTE]
> La columna **`v5` actual** corresponde a métricas observadas reales; las tres columnas de proyección son estimaciones informadas sujetas a completar el catálogo y ejecutar las misiones correspondientes.

| Clase | `v5` medido (Fold 0 / Media 3F) | Solo +datos (`PoseTCN` actual) | + Misiones 1–3 (Solo Pose mejorada) | + Misiones 1–5 (**Pose + RGB** completo) |
|---|---:|---:|---:|---:|
| **`punch_head`** | 0.592 / 0.589 | 0.65 – 0.72 | 0.70 – 0.76 | **0.78 – 0.84** |
| **`punch_body`** | 0.387 / 0.257 | 0.48 – 0.56 | 0.58 – 0.66 | **0.68 – 0.76** |
| **`kick_leg`** | 0.404 / 0.415 | 0.52 – 0.60 | 0.62 – 0.70 | **0.70 – 0.78** |
| **`kick_body`** | 0.208 / 0.293 | 0.40 – 0.50 | 0.54 – 0.63 | **0.64 – 0.73** |
| **`kick_head`** | 0.318 / 0.264 | 0.42 – 0.52 | 0.54 – 0.64 | **0.62 – 0.72** |
| **`other_strike`** | 0.037 / 0.022 | 0.10 – 0.22 | 0.22 – 0.35 | **0.38 – 0.52** *(agrupada)* |
| **`primary_macro_f1`** | **0.382 / 0.363** | **0.50 – 0.57** | **0.60 – 0.68** | **0.68 – 0.77** |
| **`all_class_macro_f1`** | **0.324 / 0.306** | **0.43 – 0.51** | **0.54 – 0.63** | **0.63 – 0.73** |

---

## 4. Orden de Ejecución Recomendado (Checklist para cuando retomemos)

- [ ] Completar anotación y refinamiento `v4` del catálogo restante (`26` peleas Colección 2 + `Volkanovski-Holloway I` + `11` rounds Colección 1).
- [ ] Entrenar checkpoints intermedios (`v6-alpha`, `v6-beta`) cada 4–5 peleas nuevas para verificar ganancias por clase objetivo.
- [ ] **Misión 1:** incorporar negativos verificados (`no_strike` + hard negatives) y validar sobre benchmark auditado en `v4`.
- [ ] **Misión 2:** implementar features relacionales atacante→rival y cinemática articular en `src/ufc_tracker/action_recognition/features.py`.
- [ ] **Misión 3:** activar augmentation L↔R / temporal + `AttentivePoseTCN` + `ASL`/Focal Loss en `models.py` y `training.py`.
- [ ] **Misión 4:** implementar crop de interacción + fine-tuning parcial RGB + fusión Pose+RGB en `rgb.py` / `models.py`.
- [ ] **Misión 5:** calibración de umbrales, ensamble entre folds, sub-tipado auxiliar de `other_strike` y evaluación continua por evento con NMS temporal en `inference.py`.
