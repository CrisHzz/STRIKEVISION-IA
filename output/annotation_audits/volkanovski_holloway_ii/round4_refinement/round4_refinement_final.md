# Round 4 — Volkanovski vs Holloway II: cierre de revisión 414

Fecha de cierre: 19 de noviembre de 2026. La anotación vigente (revisión **414**) registra **195 acciones**, **29 pares simultáneos** y **35 intervalos ambiguos** en **8 091 cuadros** (`506/506` hojas RGB). Se completaron la auditoría previa de identidad (**3 102/3 102** cuadros de contexto, **195/195** ventanas), la primera pasada visual de geometría (**251/251** hojas, **3 102/3 102** cuadros), la inspección ampliada de todos los **167/167** intervalos señalados (`joint_details`), la revisión visual de puntos reactivados por el filtro temporal, ambas validaciones técnicas v4 tras la limpieza y la purga de renders temporales.

| Clase | Volkanovski | Holloway | Total |
|---|---:|---:|---:|
| `punch_head` | 83 | 76 | 159 |
| `punch_body` | 2 | 2 | 4 |
| `kick_leg` | 10 | 5 | 15 |
| `kick_body` | 3 | 8 | 11 |
| `kick_head` | 0 | 3 | 3 |
| `other_strike` | 0 | 3 | 3 |
| **Total** | **98** | **97** | **195** |

## Validación técnica v4 y máscaras finales

- **Anotación canónica:** `revision: 414`, `sha256: c603b7d64b2d64c0d422fb57c64746b5f40f9d12c1abfdbe0594e98997eee516`.
- **Identidad (`identity_decisions.json`, `sha256: 28aea510997614207c46c985c5ac34bdbdc05d34344b97478b8e26b5fb8cd2b0`):** `Alexander Volkanovski = 2 928` verificados, `17` `wrong_person`, `113` `absent`, `1` `duplicate`, `43` `unresolved`; `Max Holloway = 2 919` verificados, `30` `wrong_person`, `108` `absent`, `2` `duplicate`, `43` `unresolved`.
- **Geometría y exclusiones (`joint_exclusions.json`):** `3 176` entradas de exclusión visual aplicadas (`12 086` apariciones de puntos excluidas frente a `joint_review_base_masks_e49b...npz`; las `30` apariciones de puntos reactivadas restantes en `19` combinaciones cuadro-peleador-articulación fueron inspeccionadas visualmente en detalle y confirmadas sobre extremidades válidas).
- **Máscaras finales (`geometry_masks.npz`, forma `[195, 39, 2, 17, 2]`, `sha256: 3a6d77d273251faa70a3cb7917c95ac12ec627c70af6a81b527fbb610640d9dc`):** `point_mask = 153 776`, `frame_mask = 11 136`, `velocity_mask = 141 462`, `training_mask = 0`.
- **Validación estricta (`v4_validation.json`):** **110** `model_smoke_pass`, **85** `identity_unresolved`.
- **Validación con máscaras por cuadro (`v4_validation_masked_context.json`):** **110** `model_smoke_pass` + **80** `masked_context_model_smoke_pass` (**190/195** con pose utilizable del atacante) y **5** `masked_no_usable_attacker_pose_during_action` (`punch_head`: `06c5101a` `f1039–1045`, `99d7de8a` `f2225–2229`, `6bb0611d` `f2231–2235`, `51e51970` `f4081–4084` y `179d6d92` `f7983–7987` tras enmascarar puntos reales ocluidos/invertidos; no se restauraron puntos erróneos ni se alteraron las etiquetas RGB).

## Limpieza y estado de entrenamiento

- **Limpieza (`round4_cleanup_20261119.json`):** se eliminaron **644 archivos** de renders temporales de revisión (`318.4 MiB`: `joint_review_overlays/`, `joint_details/`, `discrepancy_review/` y `overlay_inventory.json`), verificando `build(4, "ii")` y ambas validaciones v4 después de la purga.
- El histórico de revisión `413` permanece archivado. El PDF antiguo de 197 acciones se eliminó el 19-11-2026; no se regeneró PDF nuevo. La limpieza consta en `output/annotation_audits/volkanovski_holloway_ii/cleanup_20261119_user_parcial.json`.
- `real_loader_validated: false`, `training_ready: false`, `training_mask_true: 0`. No se entrenó ni se incorporó el round al corpus oficial.
