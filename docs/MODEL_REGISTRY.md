# StrikeVision Model Registry — ActionRecognition (`v2` → `v5`)

Este registro versionado en Git ([model_registry.json](../configs/models/model_registry.json)) deja trazabilidad oficial de la evolución del modelo temporal `TCN` de reconocimiento de golpes, sus configuraciones de dataset, hashes de checkpoints y métricas comparables sobre el benchmark de validación (`fold 0`: `1 149` muestras, `aldo_font` + `fiziev_bahamondes`).

## Por qué nace `v5`
Entre `v1–v4` la anotación directa era manual/parcial; a partir de **`v5`** se adopta el flujo **automatizado con agentes de IA en múltiples pasadas** sobre video completo (`action_strikes_direct_v1`):
1. Extracción y revisión visual RGB cuadro por cuadro (`2 640` hojas en *Volkanovski vs Holloway II*, `902` acciones).
2. Auditoría visual de identidad cuadro por cuadro (`identity_decisions.json`, sin mapeo global por `track_id` ni heurísticas de color).
3. Auditoría visual punto por punto de articulaciones `0..16` (`joint_exclusions.json`, Pass 1 + ampliación de detalle + revisión de articulaciones reactivadas en R4–R5).
4. Validación técnica `v4/v5` con máscaras por cuadro (`862` acciones utilizables en VH-II) y entrenamiento multiclase completo en los **3 folds**.

Configuraciones de `v5`:
- Dataset: [`configs/models/action_recognition_v5.yaml`](../configs/models/action_recognition_v5.yaml)
- Entrenamiento: [`configs/models/action_training_v5.yaml`](../configs/models/action_training_v5.yaml)

---

## Historial de versiones registradas

| Versión | Stage | Metodología de anotación | Train (`fold 0`) | `primary_macro_f1` (`F0`) | `all_class_macro_f1` (`F0`) | `primary_macro_AP` (`F0`) | Checkpoint SHA-256 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`v2`** | `archived` | Manual + limpieza de etiquetas `v2` | `2 829` | `0.3146` | `0.2622` | `0.2332` | `4aeb2dd77dd1` |
| **`v3`** | `archived` | Manual + `zhang_joanna_1` | `4 458` | `0.3452` | `0.2876` | `0.2481` | `8fa6bb50e6f9` |
| **`v4-base`** | `archived` | Manual + `joanna_andrade` | `5 685` | `0.3528` | `0.2940` | `0.2784` | `dfda32be0300` |
| **`v4-hybrid`** | `archived` | `v4-base` + donante `punch_head` de VH-I | `6 295` | `0.3659` | `0.3049` | `0.2822` | `f1e941946bdd` |
| **`v5-vh2-only`** | `staging` | Agentes IA (`VH-II` 5 rounds, 6 clases) | `6 547` | `0.3651` | `0.3043` | `0.2550` | `471c6f926ae3` |
| **`v5`** | **`production_candidate`** | **Agentes IA (`VH-I` + `VH-II`, 6 clases)** | **`7 317`** | **`0.3816`** | **`0.3241`** | **`0.3033`** | `e8baa01a6b14` |

### Resultados completos de `v5` en 3 folds (`tcn-v4-vh1-and-vh2-all-classes-fold{0,1,2}`)
- **Fold 0** (`7 317` train / `1 149` val): `primary_macro_f1 = 0.3816`, `primary_macro_AP = 0.3033` (`punch_head 0.5915`, `punch_body 0.3867`, `kick_leg 0.4035`, `kick_body 0.2080`, `kick_head 0.3182`, `other_strike 0.0367`)
- **Fold 1** (`6 756` train / `1 710` val): `primary_macro_f1 = 0.3637`, `primary_macro_AP = 0.2859` (`punch_head 0.5781`, `punch_body 0.2619`, `kick_leg 0.3905`, `kick_body 0.3681`, `kick_head 0.2198`, `other_strike 0.0278`)
- **Fold 2** (`7 347` train / `1 119` val): `primary_macro_f1 = 0.3450`, `primary_macro_AP = 0.2557` (`punch_head 0.5975`, `punch_body 0.1224`, `kick_leg 0.4500`, `kick_body 0.3014`, `kick_head 0.2535`, `other_strike 0.0000`)
- **Promedio 3 folds:** **`primary_macro_f1 = 0.3634`**, **`all_class_macro_f1 = 0.3064`**, **`primary_macro_AP = 0.2816`**.
