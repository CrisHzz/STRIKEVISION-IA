# Rafael Fiziev vs. Marc Diakiese (UFC Fight Island 2) — Round 2 (Refinamiento Final)

- **Video:** `data/splits/fights_remaining_mixed/rafael_fiziev_vs_marc_diakiese_ufc_fight_island_2__dIXqbcvQghQ__round2.mp4` (`8,850` frames, `30.00000` FPS)
- **Anotación RGB directa:** [rafael_fiziev_vs_marc_diakiese_ufc_fight_island_2__dIXqbcvQghQ__round2.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/data/annotations/action_strikes_direct_v1/rafael_fiziev_vs_marc_diakiese_ufc_fight_island_2__dIXqbcvQghQ__round2.json) — `137` acciones (`70` Fiziev, `67` Diakiese), `554/554` hojas RGB cubiertas, `0` solapamientos duplicados.
- **Pipeline de pose:** `data/processed/poses_direct_actions/rafael_fiziev_vs_marc_diakiese_ufc_fight_island_2__dIXqbcvQghQ__round2` (`746.21 s`, `cpu`, `15.14 FPS` tracking).

## Auditoría de identidad y revisión articular
- **Auditoría visual de identidad:** `2,821/2,821` frames revisados en `241` hojas de overlay (`310` spans fusionados, `137/137` ventanas de acción cubiertas, `0` sin resolver). Archivo: [identity_decisions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/fiziev_diakiese/round2_refinement/identity_decisions.json).
  - `rafael_fiziev`: `2,580` verificados (`91.5%`), `161` ausentes, `80` `wrong_person`.
  - `marc_diakiese`: `2,507` verificados (`88.9%`), `164` ausentes, `150` `wrong_person`.
- **Revisión articular Pass-1:** `241/241` hojas revisadas (`21` intervalos marcados). Archivo: [joint_review_progress.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/fiziev_diakiese/round2_refinement/joint_review_progress.json).
- **Inspección de detalle con zoom:** `15` hojas de detalle inspeccionadas -> `308` exclusiones puntuales guardadas (`0` omitidas). Archivo: [joint_exclusions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/fiziev_diakiese/round2_refinement/joint_exclusions.json).

## Validación `v4` (post-exclusiones)
- **Estricta** ([v4_validation.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/fiziev_diakiese/round2_refinement/v4_validation.json)): `{'model_smoke_pass': 53, 'identity_unresolved': 84}` -> **`53/137` (`38.7%`)**.
- **Con máscara parcial** ([v4_validation_masked_context.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/fiziev_diakiese/round2_refinement/v4_validation_masked_context.json)): `{'model_smoke_pass': 53, 'masked_context_model_smoke_pass': 82, 'masked_no_verified_attacker_during_action': 2}` -> **`135/137` (`98.5%`) utilizables para entrenamiento** (`2` descartadas en `punch_head`).

| Clase | Total | Estricta `v4` | Enmascarada `v4` (útil) | Descartadas |
| --- | ---: | ---: | ---: | ---: |
| `punch_head` | 104 | 39 | 102 | 2 |
| `kick_body` | 16 | 7 | 16 | 0 |
| `kick_leg` | 13 | 7 | 13 | 0 |
| `punch_body` | 2 | 0 | 2 | 0 |
| `kick_head` | 1 | 0 | 1 | 0 |
| `other_strike` | 1 | 0 | 1 | 0 |
| **Total** | **137** | **53** | **135** | **2** |

## Limpieza de temporales
- Eliminados `1,052` archivos temporales (`523.10 MiB`): `554` JPGs RGB, `241` overlays, `242` archivos de revisión articular Pass-1 y `15` hojas de detalle. Registro: [round2_cleanup_20261215.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/fiziev_diakiese/round2_refinement/round2_cleanup_20261215.json).
