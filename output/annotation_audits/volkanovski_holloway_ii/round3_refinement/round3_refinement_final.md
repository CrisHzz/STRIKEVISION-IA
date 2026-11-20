# Estado de refinamiento — Volkanovski–Holloway II, round 3

Fecha: 17 de noviembre de 2026. Se completó la máscara explícita de identidad y se validaron las 69 ventanas que el chequeo estricto dejaba fuera. No se entrenó ni se publicaron ejemplos para entrenamiento.

## Anotación de origen

- Revisión de anotación: **380**; **145 acciones** en **7703 cuadros**; **482/482 hojas RGB** revisadas (`512` rangos `reviewed` y `77` rangos `ambiguous`, `0` huecos).
- Acciones simultáneas preservadas: **21 pares solapados** (**40 acciones distintas**) según el registro del round.
- SHA-256 de la anotación: `1b826726a824c14f0b35f542c159694e3f11334b5697988646e2051db49ab56b`. La revisión de poses no cambió las etiquetas.

## Resultado del cargador v4 con máscaras por cuadro

| Clase | Acciones | Contexto completo | Contexto parcial con pose del atacante | Atacante sin pose utilizable / enmascarado durante el golpe |
|---|---:|---:|---:|---:|
| `kick_body` | 5 | 3 | 2 | 0 |
| `kick_head` | 2 | 0 | 2 | 0 |
| `kick_leg` | 26 | 17 | 9 | 0 |
| `other_strike` | 5 | 0 | 3 | 2 |
| `punch_body` | 3 | 1 | 1 | 1 |
| `punch_head` | 104 | 55 | 47 | 2 |
| **Total** | **145** | **76** | **64** | **5** |

Las **69 ventanas restantes** se procesaron: **64** conservan poses verificadas del atacante durante la acción y dejan sin datos los cuadros/contextos no verificados; **4** tienen la máscara del atacante vacía durante el golpe (`masked_no_verified_attacker_during_action`: `2` `other_strike`, `1` `punch_body`, `1` `punch_head`) porque el ataque ocurre en clinch contra la reja con una única caja fusionada o con el atacante ocluido detrás del oponente; **1** (`punch_head`, cuadros `2266–2277`) cuenta con identidad verificada del atacante en 6 de los 12 cuadros del evento pero sin keypoints por encima del umbral de confianza durante el golpe (`masked_no_usable_attacker_pose_during_action`). No se propagaron identidades ni se rellenaron poses por suposición. El pase técnico del modelo ejecutó las 145 ventanas, incluidas las cinco sin pose activa del atacante durante el evento, solo para comprobar la ruta de características y el forward.

El validador estricto continúa reportando **69 ventanas** sin vínculo de identidad completo durante toda la ventana de contexto (`76` `model_smoke_pass`, `69` `identity_unresolved`). Ese conteo describe el requisito de vínculo completo; el reporte `v4_validation_masked_context.json` describe la validación que respeta las máscaras por cuadro.

## Identidad, geometría y máscaras

- Se revisaron **2947/2947 cuadros de contexto** y quedaron registradas **145/145 ventanas**. No se reutilizó un mapa global de IDs ni heurística de color.
- **Alexander Volkanovski:** 2728 verificados, 115 ausentes, 61 con seguimiento sobre otra persona, 43 sin resolver.
- **Max Holloway:** 2673 verificados, 176 ausentes, 52 con seguimiento sobre otra persona, 46 sin resolver.
- Las **89 decisiones sin resolver** corresponden a cuadros de clinch cerrado (`1072`, `3762–3788`, `3790`, `3795–3799`, `3801`, `3819–3822`, `3846–3847`, `3849`, `6921–6925`) donde una única detección engloba a ambos peleadores y mezcla partes de ambos cuerpos; permanecen explícitamente enmascaradas. Adicionalmente, en `joint_exclusions.json` se excluyeron 22 articulaciones puntuales contaminadas por cercanía en `3281–3287` (`right_knee` y `right_ankle` en vista de espaldas de Volkanovski que saltaban a la rodilla elevada de Holloway) y en `4864, 4868, 4870, 4873` (puntos faciales sobre la caja de espaldas de Holloway que se anclaban al rostro de Volkanovski detrás del hombro).
- `geometry_masks.npz` tiene forma `[145, 42, 2, 17, 2]` (`sha256: f0cc0b2a330325b7ab216b84acafdd598bbf4ebcc929e77e76b39e2a68e8e115`). Se incluye `identity_verified_mask` separado de las máscaras geométricas: **8 762/9 484** pares identidad-cuadro dentro de contextos válidos están verificados; los otros **722** permanecen enmascarados. `point_mask`: 128 186; `frame_mask`: 8 668; `velocity_mask`: 117 191.
- `target_mask`: **145/145**; `training_mask`: **0/145**. No es un conjunto aprobado para entrenamiento.

## Tracking y validación

Tracking y pose se calcularon en CPU: 507.95 s de tracking y 185.93 s de pose (694.29 s totales; 14 119 registros visibles y 13 902 con pose válida, cobertura bruta de slot del 98.46%). La cobertura del extractor no equivale a precisión de identidad.

- Validación estricta (`v4_validation.json`): **76** ventanas con identidad completa y **69** sin enlace completo a través de todo el contexto.
- Validación con máscaras por cuadro (`v4_validation_masked_context.json`): **76** pases completos, **64** pases parciales enmascarados, **4** ventanas sin identidad verificada del atacante durante el golpe y **1** ventana sin pose utilizable del atacante durante el golpe. El modelo v4 sin entrenar completó el forward técnico sobre las 145 ventanas; esto no mide calidad predictiva.
- `training_ready=false`; `visual_approval=false`; no se entrenó.

## Artefactos y limpieza

Se conservaron la anotación canónica, el video del round 3, el manifiesto compacto RGB (`round3_all_frames/manifest.json`), el progreso y reporte RGB (`round3_progress.json`, `round3.md`), `pose.jsonl`, `tracking.jsonl`, `identity_decisions.json`, `joint_exclusions.json`, `geometry_masks.npz`, `geometry_report.json`, los dos informes de validación (`v4_validation.json`, `v4_validation_masked_context.json`), el registro de limpieza (`round3_cleanup_20261117.json`), `round3_refinement_final.json` y este reporte. Las hojas RGB (`.jpg`), los overlays de pose y `overlay_inventory.json` ya purgados no son requeridos para regenerar las máscaras ni validar los contextos de las acciones: los scripts reconstruyen las ventanas directamente a partir de la anotación canónica.

- El PDF de revisión entregado previamente se eliminó el 19-11-2026; el registro se conserva en `output/annotation_audits/volkanovski_holloway_ii/cleanup_20261119_user_parcial.json`.
