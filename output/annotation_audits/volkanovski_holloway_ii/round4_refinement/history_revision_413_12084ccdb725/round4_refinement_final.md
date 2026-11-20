# Estado de refinamiento — Volkanovski–Holloway II, round 4

Fecha: 17 de noviembre de 2026. Se completaron la anotación visual directa RGB, la auditoría de identidad y tracking por cuadro, las exclusiones visuales puntuales de articulaciones, la generación de máscaras con `identity_verified_mask`, las dos validaciones técnicas v4 (estricta y con máscaras parciales) y la purga de derivados visuales temporales. No se entrenó ni se publicaron ejemplos para entrenamiento.

## Anotación de origen

- Revisión de anotación: **413**; **197 acciones** (`Alexander Volkanovski: 99`, `Max Holloway: 98`) en **8 091 cuadros** (`269.97 s` a `29.97003 fps`); **506/506 hojas RGB** revisadas (`39` rangos `reviewed` y `35` rangos `ambiguous`, `0` `no_strike` explícitos, `0` huecos).
- Acciones simultáneas preservadas: **29 pares solapados** (**50 acciones distintas**).
- SHA-256 de la anotación: `12084ccdb7255f953d324b752c3f7ce57db42c6ba099e67ec661c43822f78ae0`. La revisión de poses no cambió las etiquetas.

## Resultado del cargador v4 con máscaras por cuadro

| Clase | Acciones | Contexto completo | Contexto parcial con pose del atacante | Atacante sin pose utilizable / enmascarado durante el golpe |
|---|---:|---:|---:|---:|
| `kick_body` | 11 | 8 | 3 | 0 |
| `kick_head` | 3 | 1 | 2 | 0 |
| `kick_leg` | 15 | 7 | 8 | 0 |
| `other_strike` | 3 | 0 | 3 | 0 |
| `punch_body` | 4 | 3 | 1 | 0 |
| `punch_head` | 161 | 91 | 68 | 2 |
| **Total** | **197** | **110** | **85** | **2** |

Las **87 ventanas** que el chequeo estricto deja fuera por contexto incompleto se procesaron con máscaras por cuadro: **85** conservan pose verificada y utilizable del atacante durante la acción (`195/197` utilizables en total), mientras **2** quedan vacías durante el evento (`1` `masked_no_verified_attacker_during_action` en `f7266–7269` por entrada a clinch con oclusión/resolución pendiente, y `1` `masked_no_usable_attacker_pose_during_action` en `f2198–2204` donde Volkanovski tiene identidad verificada en `6/7` cuadros pero sin suficientes articulaciones por encima del umbral durante el golpe). No se propagaron identidades ni se rellenaron poses por suposición. El modelo v4 sin entrenar ejecutó el forward técnico sobre las 197 ventanas solo para comprobar la ruta de características.

## Identidad, geometría y máscaras

- Se revisaron **3 133/3 133 cuadros de contexto** y quedaron registradas **197/197 ventanas** (`0` huecos, `0` ajustes por visibilidad). No se reutilizó un mapa global de IDs ni heurística de color.
- **Alexander Volkanovski:** `2 950` verificados, `118` ausentes, `17` `wrong_person`, `1` `duplicate` y `47` `unresolved`.
- **Max Holloway:** `2 943` verificados, `111` ausentes, `30` `wrong_person`, `2` `duplicate` y `47` `unresolved`.
- Las **94 decisiones `unresolved`** (`47` cuadros) corresponden a tramos de clinch cerrado u oclusión severa (`1347–1349`, `2987–2988`, `5484–5489`, `5836–5837`, `5841–5845`, `6607`, `7025`, `7028`, `7030`, `7242`, `7245–7246`, `7248–7254`, `7256` solo Volkanovski, `7268–7281`, `8044` solo Holloway) donde una única caja o mezcla de torsos impide separar con certeza ambos cuerpos; permanecen enmascaradas. Además se corrigió `5846–5847` (`Max Holloway = duplicate, Alexander Volkanovski = 1`) y se registraron `12` entradas en `joint_exclusions.json` (`34` articulaciones-cuadro contaminadas por cercanía: puntos faciales de Volkanovski en vista de espaldas anclados al rostro de Holloway en `2227` y `2232–2236`, más `right_elbow`/`right_wrist` de Volkanovski saltando al brazo extendido de Holloway en `7265–7266`).
- `geometry_masks.npz` tiene forma `[197, 39, 2, 17, 2]` (`sha256: d9bd3e229a21f535385c818491273b667ebc6bd9f56709d88bb1b87278dc60e6`). Se incluye `identity_verified_mask` separado de las máscaras geométricas: **11 393/12 034** pares identidad-cuadro dentro de contextos válidos están verificados y **641** permanecen enmascarados. `point_mask`: `166 480`; `frame_mask`: `11 231`; `velocity_mask`: `152 896`.
- `target_mask`: **197/197**; `training_mask`: **0/197**. No es un conjunto aprobado para entrenamiento.

## Tracking y validación

Tracking y pose se calcularon en CPU: `481.23 s` de tracking y `184.28 s` de pose (`665.98 s` totales; `15 327` registros visibles y `14 957` con pose válida, cobertura bruta de slot del `97.59 %`). La cobertura del extractor no equivale a precisión de identidad.

- Validación estricta (`v4_validation.json`): **110** `model_smoke_pass`, **87** `identity_unresolved`.
- Validación con máscaras por cuadro (`v4_validation_masked_context.json`): **110** `model_smoke_pass`, **85** `masked_context_model_smoke_pass`, **1** `masked_no_usable_attacker_pose_during_action` y **1** `masked_no_verified_attacker_during_action`.
- `training_ready=false`; `visual_approval=false`; no se entrenó.

## Artefactos y limpieza

Se purgaron **1 893 archivos** temporales de imagen e inventario visual (`1 063.7 MiB`: `506` hojas RGB `.jpg`, `254` `overlays/`, `1 132` `masked_overlays/` y `overlay_inventory.json`), registrados en `round4_cleanup_20261117.json`. Se conservaron el video fuente, el JSON canónico de acciones, `round4_all_frames/manifest.json`, `round4_progress.json`, `round4.md`, `round4_clasificado.pdf` (`54` páginas), `pose.jsonl`, `tracking.jsonl`, `run_metadata.json`, `pose_metrics.json`, `identity_decisions.json`, `joint_exclusions.json`, `geometry_masks.npz`, `geometry_report.json`, ambos reportes `v4_validation*.json`, `round4_refinement_final.json` y este reporte. Tras la purga se ejecutó nuevamente `build(4, "ii")` y ambas validaciones v4 con resultado limpio (`training_ready=false`).
