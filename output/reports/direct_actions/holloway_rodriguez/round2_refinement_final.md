# Max Holloway vs. Yair Rodriguez (UFC Vegas 42) — Round 2 (Refinamiento Final)

- **Video:** `data/splits/fights_remaining_mixed/max_holloway_vs_yair_rodriguez_ufc_vegas_42__PHzT9Wl8HYQ__round2.mp4` (`9,201` frames, `29.97003` FPS)
- **Anotación RGB directa:** [max_holloway_vs_yair_rodriguez_ufc_vegas_42__PHzT9Wl8HYQ__round2.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/data/annotations/action_strikes_direct_v1/max_holloway_vs_yair_rodriguez_ufc_vegas_42__PHzT9Wl8HYQ__round2.json) — `295` acciones (`174` Holloway, `121` Rodriguez), `576/576` hojas RGB cubiertas (`9` intervalos ambiguos; `10` pares con solapamiento profundo en fronteras de `chunk_size=8`).
- **Pipeline de pose:** `data/processed/poses_direct_actions/max_holloway_vs_yair_rodriguez_ufc_vegas_42__PHzT9Wl8HYQ__round2` (`835.88 s`, `cpu`, `15.96 FPS` tracking).

## Auditoría de identidad y revisión articular
- **Auditoría visual de identidad:** `3,983/3,983` frames revisados en `325` hojas de overlay (`302` spans fusionados, `295/295` ventanas de acción cubiertas, `0` sin resolver). Archivo: [identity_decisions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/holloway_rodriguez/round2_refinement/identity_decisions.json).
  - `max_holloway`: `3,760` verificados (`94.4%`), `85` ausentes, `138` `wrong_person`.
  - `yair_rodriguez`: `3,707` verificados (`93.1%`), `73` ausentes, `200` `wrong_person`, `3` duplicados.
- **Revisión articular Pass-1:** `325/325` hojas revisadas (`134` intervalos marcados). Archivo: [joint_review_progress.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/holloway_rodriguez/round2_refinement/joint_review_progress.json).
- **Inspección de detalle con zoom:** `109` hojas de detalle inspeccionadas -> `962` exclusiones puntuales guardadas (`0` omitidas). Archivo: [joint_exclusions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/holloway_rodriguez/round2_refinement/joint_exclusions.json).

## Validación `v4` (post-exclusiones)
- **Estricta** ([v4_validation.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/holloway_rodriguez/round2_refinement/v4_validation.json)): `{'model_smoke_pass': 160, 'identity_unresolved': 134, 'no_usable_attacker_during_action': 1}` -> **`160/295` (`54.2%`)**.
- **Con máscara parcial** ([v4_validation_masked_context.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/holloway_rodriguez/round2_refinement/v4_validation_masked_context.json)): `{'model_smoke_pass': 160, 'masked_context_model_smoke_pass': 127, 'masked_no_usable_attacker_pose_during_action': 4, 'masked_no_verified_attacker_during_action': 3, 'no_usable_attacker_during_action': 1}` -> **`287/295` (`97.3%`) utilizables para entrenamiento** (`8` descartadas: `7` en `punch_head`, `1` en `kick_leg`).

| Clase | Total | Estricta `v4` | Enmascarada `v4` (útil) | Descartadas |
| --- | ---: | ---: | ---: | ---: |
| `punch_head` | 227 | 126 | 220 | 7 |
| `punch_body` | 27 | 17 | 27 | 0 |
| `kick_leg` | 21 | 13 | 20 | 1 |
| `kick_body` | 10 | 2 | 10 | 0 |
| `kick_head` | 7 | 2 | 7 | 0 |
| `other_strike` | 3 | 0 | 3 | 0 |
| **Total** | **295** | **160** | **287** | **8** |

## Limpieza de temporales
- Eliminados `1,336` archivos temporales (`841.14 MiB`): `576` JPGs RGB, `325` overlays, `326` archivos de revisión articular Pass-1 y `109` hojas de detalle. Registro: [round2_cleanup_20261214.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/holloway_rodriguez/round2_refinement/round2_cleanup_20261214.json).
