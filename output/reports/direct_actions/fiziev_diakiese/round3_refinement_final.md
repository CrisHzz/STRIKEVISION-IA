# Rafael Fiziev vs. Marc Diakiese (UFC Fight Island 2) — Round 3 (Refinamiento Final)

- **Video:** `data/splits/fights_remaining_mixed/rafael_fiziev_vs_marc_diakiese_ufc_fight_island_2__dIXqbcvQghQ__round3.mp4` (`9,090` frames, `30.00000` FPS)
- **Anotación RGB directa:** [rafael_fiziev_vs_marc_diakiese_ufc_fight_island_2__dIXqbcvQghQ__round3.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/data/annotations/action_strikes_direct_v1/rafael_fiziev_vs_marc_diakiese_ufc_fight_island_2__dIXqbcvQghQ__round3.json) — `134` acciones (`54` Fiziev, `80` Diakiese), `569/569` hojas RGB cubiertas, `0` solapamientos duplicados.
- **Pipeline de pose:** `data/processed/poses_direct_actions/rafael_fiziev_vs_marc_diakiese_ufc_fight_island_2__dIXqbcvQghQ__round3` (`730.10 s`, `cpu`, `16.57 FPS` tracking).

## Auditoría de identidad y revisión articular
- **Auditoría visual de identidad:** `2,916/2,916` frames revisados en `248` hojas de overlay (`354` spans fusionados, `134/134` ventanas de acción cubiertas, `0` sin resolver). Archivo: [identity_decisions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/fiziev_diakiese/round3_refinement/identity_decisions.json).
  - `rafael_fiziev`: `2,726` verificados (`93.5%`), `123` ausentes, `66` `wrong_person`, `1` duplicado.
  - `marc_diakiese`: `2,565` verificados (`88.0%`), `214` ausentes, `135` `wrong_person`, `2` duplicados.
- **Revisión articular Pass-1:** `248/248` hojas revisadas (`35` intervalos marcados). Archivo: [joint_review_progress.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/fiziev_diakiese/round3_refinement/joint_review_progress.json).
- **Inspección de detalle con zoom:** `32` hojas de detalle inspeccionadas -> `588` exclusiones puntuales guardadas (`0` omitidas). Archivo: [joint_exclusions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/fiziev_diakiese/round3_refinement/joint_exclusions.json).

## Validación `v4` (post-exclusiones)
- **Estricta** ([v4_validation.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/fiziev_diakiese/round3_refinement/v4_validation.json)): `{'model_smoke_pass': 51, 'identity_unresolved': 83}` -> **`51/134` (`38.1%`)**.
- **Con máscara parcial** ([v4_validation_masked_context.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/fiziev_diakiese/round3_refinement/v4_validation_masked_context.json)): `{'model_smoke_pass': 51, 'masked_context_model_smoke_pass': 80, 'masked_no_usable_attacker_pose_during_action': 2, 'masked_no_verified_attacker_during_action': 1}` -> **`131/134` (`97.8%`) utilizables para entrenamiento** (`3` descartadas en `punch_head`).

| Clase | Total | Estricta `v4` | Enmascarada `v4` (útil) | Descartadas |
| --- | ---: | ---: | ---: | ---: |
| `punch_head` | 108 | 43 | 105 | 3 |
| `kick_body` | 11 | 5 | 11 | 0 |
| `kick_leg` | 8 | 2 | 8 | 0 |
| `kick_head` | 3 | 0 | 3 | 0 |
| `punch_body` | 2 | 1 | 2 | 0 |
| `other_strike` | 2 | 0 | 2 | 0 |
| **Total** | **134** | **51** | **131** | **3** |

## Limpieza de temporales
- Eliminados `1,098` archivos temporales (`540.89 MiB`): `569` JPGs RGB, `248` overlays, `249` archivos de revisión articular Pass-1 y `32` hojas de detalle. Registro: [round3_cleanup_20261215.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/fiziev_diakiese/round3_refinement/round3_cleanup_20261215.json).
