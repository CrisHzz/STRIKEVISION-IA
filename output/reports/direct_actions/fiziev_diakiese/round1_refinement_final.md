# Rafael Fiziev vs. Marc Diakiese (UFC Fight Island 2) — Round 1 (Refinamiento Final)

- **Video:** `data/splits/fights_remaining_mixed/rafael_fiziev_vs_marc_diakiese_ufc_fight_island_2__dIXqbcvQghQ__round1.mp4` (`8,850` frames, `30.00000` FPS)
- **Anotación RGB directa:** [rafael_fiziev_vs_marc_diakiese_ufc_fight_island_2__dIXqbcvQghQ__round1.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/data/annotations/action_strikes_direct_v1/rafael_fiziev_vs_marc_diakiese_ufc_fight_island_2__dIXqbcvQghQ__round1.json) — `45` acciones (`28` Fiziev, `17` Diakiese), `554/554` hojas RGB cubiertas, `0` solapamientos duplicados.
- **Pipeline de pose:** `data/processed/poses_direct_actions/rafael_fiziev_vs_marc_diakiese_ufc_fight_island_2__dIXqbcvQghQ__round1` (`658.90 s`, `cpu`, `16.76 FPS` tracking).

## Auditoría de identidad y revisión articular
- **Auditoría visual de identidad:** `1,086/1,086` frames revisados en `92` hojas de overlay (`161` spans fusionados, `45/45` ventanas de acción cubiertas, `0` sin resolver). Archivo: [identity_decisions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/fiziev_diakiese/round1_refinement/identity_decisions.json).
  - `rafael_fiziev`: `972` verificados (`89.5%`), `73` ausentes, `41` `wrong_person`.
  - `marc_diakiese`: `794` verificados (`73.1%`), `255` ausentes, `35` `wrong_person`, `2` duplicados.
- **Revisión articular Pass-1:** `92/92` hojas revisadas (`15` intervalos marcados). Archivo: [joint_review_progress.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/fiziev_diakiese/round1_refinement/joint_review_progress.json).
- **Inspección de detalle con zoom:** `10` hojas de detalle inspeccionadas -> `276` exclusiones puntuales guardadas (`0` omitidas). Archivo: [joint_exclusions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/fiziev_diakiese/round1_refinement/joint_exclusions.json).

## Validación `v4` (post-exclusiones)
- **Estricta** ([v4_validation.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/fiziev_diakiese/round1_refinement/v4_validation.json)): `{'identity_unresolved': 38, 'model_smoke_pass': 7}` -> **`7/45` (`15.6%`)**.
- **Con máscara parcial** ([v4_validation_masked_context.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/fiziev_diakiese/round1_refinement/v4_validation_masked_context.json)): `{'masked_context_model_smoke_pass': 36, 'model_smoke_pass': 7, 'masked_no_verified_attacker_during_action': 1, 'masked_no_usable_attacker_pose_during_action': 1}` -> **`43/45` (`95.6%`) utilizables para entrenamiento** (`2` descartadas en `punch_head`).

| Clase | Total | Estricta `v4` | Enmascarada `v4` (útil) | Descartadas |
| --- | ---: | ---: | ---: | ---: |
| `punch_head` | 30 | 3 | 28 | 2 |
| `kick_body` | 9 | 4 | 9 | 0 |
| `kick_head` | 3 | 0 | 3 | 0 |
| `kick_leg` | 2 | 0 | 2 | 0 |
| `punch_body` | 1 | 0 | 1 | 0 |
| **Total** | **45** | **7** | **43** | **2** |

## Limpieza de temporales
- Eliminados `749` archivos temporales (`337.02 MiB`): `554` JPGs RGB, `92` overlays, `93` archivos de revisión articular Pass-1 y `10` hojas de detalle. Registro: [round1_cleanup_20261215.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/fiziev_diakiese/round1_refinement/round1_cleanup_20261215.json).
