# Max Holloway vs. Yair Rodriguez (UFC Vegas 42) — Round 5 (Refinamiento Final)

- **Video:** `data/splits/fights_remaining_mixed/max_holloway_vs_yair_rodriguez_ufc_vegas_42__PHzT9Wl8HYQ__round5.mp4` (`8,692` frames, `29.97003` FPS)
- **Anotación RGB directa:** [max_holloway_vs_yair_rodriguez_ufc_vegas_42__PHzT9Wl8HYQ__round5.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/data/annotations/action_strikes_direct_v1/max_holloway_vs_yair_rodriguez_ufc_vegas_42__PHzT9Wl8HYQ__round5.json) — `131` acciones (`76` Holloway, `55` Rodriguez), `544/544` hojas RGB cubiertas.
- **Pipeline de pose:** `data/processed/poses_direct_actions/max_holloway_vs_yair_rodriguez_ufc_vegas_42__PHzT9Wl8HYQ__round5` (`820.50 s`, `cpu`, `14.11 FPS` tracking).

## Auditoría de identidad y revisión articular
- **Auditoría visual de identidad:** `2,440/2,440` frames revisados en `193` hojas de overlay (`282` spans fusionados, `131/131` ventanas de acción cubiertas, `0` sin resolver). Archivo: [identity_decisions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/holloway_rodriguez/round5_refinement/identity_decisions.json).
  - `max_holloway`: `2,263` verificados (`92.7%`), `76` ausentes, `90` `wrong_person`, `11` duplicados.
  - `yair_rodriguez`: `2,071` verificados (`84.9%`), `247` ausentes, `120` `wrong_person`, `2` duplicados.
- **Revisión articular Pass-1:** `193/193` hojas revisadas (`18` intervalos marcados). Archivo: [joint_review_progress.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/holloway_rodriguez/round5_refinement/joint_review_progress.json).
- **Inspección de detalle con zoom:** `14` hojas de detalle inspeccionadas -> `386` exclusiones puntuales guardadas (`0` omitidas). Archivo: [joint_exclusions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/holloway_rodriguez/round5_refinement/joint_exclusions.json).

## Validación `v4` (post-exclusiones)
- **Estricta** ([v4_validation.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/holloway_rodriguez/round5_refinement/v4_validation.json)): `{'identity_unresolved': 80, 'model_smoke_pass': 49, 'no_usable_attacker_during_action': 2}` -> **`49/131` (`37.4%`)**.
- **Con máscara parcial** ([v4_validation_masked_context.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/holloway_rodriguez/round5_refinement/v4_validation_masked_context.json)): `{'masked_context_model_smoke_pass': 69, 'model_smoke_pass': 49, 'masked_no_usable_attacker_pose_during_action': 1, 'masked_no_verified_attacker_during_action': 10, 'no_usable_attacker_during_action': 2}` -> **`118/131` (`90.1%`) utilizables para entrenamiento** (`13` descartadas: `11` en `punch_head`, `1` en `kick_body`, `1` en `other_strike`).

| Clase | Total | Estricta `v4` | Enmascarada `v4` (útil) | Descartadas |
| --- | ---: | ---: | ---: | ---: |
| `punch_head` | 108 | 43 | 97 | 11 |
| `other_strike` | 8 | 0 | 7 | 1 |
| `kick_body` | 6 | 2 | 5 | 1 |
| `kick_leg` | 4 | 3 | 4 | 0 |
| `kick_head` | 3 | 0 | 3 | 0 |
| `punch_body` | 2 | 1 | 2 | 0 |
| **Total** | **131** | **49** | **118** | **13** |

## Limpieza de temporales
- Eliminados `945` archivos temporales (`572.65 MiB`): `544` JPGs RGB, `193` overlays, `194` archivos de revisión articular Pass-1 y `14` hojas de detalle. Registro: [round5_cleanup_20261215.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/holloway_rodriguez/round5_refinement/round5_cleanup_20261215.json).
