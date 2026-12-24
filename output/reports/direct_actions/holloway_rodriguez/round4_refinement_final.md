# Max Holloway vs. Yair Rodriguez (UFC Vegas 42) — Round 4 (Refinamiento Final)

- **Video:** `data/splits/fights_remaining_mixed/max_holloway_vs_yair_rodriguez_ufc_vegas_42__PHzT9Wl8HYQ__round4.mp4` (`10,460` frames, `29.97003` FPS)
- **Anotación RGB directa:** [max_holloway_vs_yair_rodriguez_ufc_vegas_42__PHzT9Wl8HYQ__round4.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/data/annotations/action_strikes_direct_v1/max_holloway_vs_yair_rodriguez_ufc_vegas_42__PHzT9Wl8HYQ__round4.json) — `142` acciones (`85` Holloway, `57` Rodriguez), `654` hojas RGB.
- **Pipeline de pose:** `data/processed/poses_direct_actions/max_holloway_vs_yair_rodriguez_ufc_vegas_42__PHzT9Wl8HYQ__round4`

## Auditoría de identidad y revisión articular
- **Auditoría visual de identidad:** `2,959/2,959` frames revisados en `238` hojas de overlay (`263` spans fusionados, `142/142` ventanas de acción cubiertas, `0` sin resolver). Archivo: [identity_decisions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/holloway_rodriguez/round4_refinement/identity_decisions.json).
  - `max_holloway`: `2,643` verificados (`89.3%`), `168` ausentes, `148` `wrong_person`.
  - `yair_rodriguez`: `2,534` verificados (`85.6%`), `221` ausentes, `203` `wrong_person`, `1` duplicado.
- **Revisión articular Pass-1:** `238/238` hojas revisadas (`44` intervalos marcados). Archivo: [joint_review_progress.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/holloway_rodriguez/round4_refinement/joint_review_progress.json).
- **Inspección de detalle con zoom:** `73` hojas de detalle inspeccionadas -> `1,696` exclusiones puntuales guardadas (`0` omitidas). Archivo: [joint_exclusions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/holloway_rodriguez/round4_refinement/joint_exclusions.json).

## Validación `v4` (post-exclusiones)
- **Estricta** ([v4_validation.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/holloway_rodriguez/round4_refinement/v4_validation.json)): `{'identity_unresolved': 75, 'model_smoke_pass': 67}` -> **`67/142` (`47.2%`)**.
- **Con máscara parcial** ([v4_validation_masked_context.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/holloway_rodriguez/round4_refinement/v4_validation_masked_context.json)): `{'masked_context_model_smoke_pass': 69, 'model_smoke_pass': 67, 'masked_no_verified_attacker_during_action': 5, 'masked_no_usable_attacker_pose_during_action': 1}` -> **`136/142` (`95.8%`) utilizables para entrenamiento** (`6` descartadas: `5` en `punch_head`, `1` en `other_strike`).

| Clase | Total | Estricta `v4` | Enmascarada `v4` (útil) | Descartadas |
| --- | ---: | ---: | ---: | ---: |
| `punch_head` | 111 | 54 | 106 | 5 |
| `kick_body` | 7 | 2 | 7 | 0 |
| `punch_body` | 7 | 5 | 7 | 0 |
| `kick_leg` | 6 | 4 | 6 | 0 |
| `other_strike` | 6 | 0 | 5 | 1 |
| `kick_head` | 5 | 2 | 5 | 0 |
| **Total** | **142** | **67** | **136** | **6** |

## Limpieza de temporales
- Eliminados `1,204` archivos temporales (`733.41 MiB`): `654` JPGs RGB, `238` overlays, `239` archivos de revisión articular Pass-1 y `73` hojas de detalle. Registro: [round4_cleanup_20261214.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/holloway_rodriguez/round4_refinement/round4_cleanup_20261214.json).
