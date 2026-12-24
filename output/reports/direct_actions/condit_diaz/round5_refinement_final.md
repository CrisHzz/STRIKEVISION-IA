# Carlos Condit vs. Nick Diaz (UFC 143) — Round 5 (Refinamiento Final)

- **Video:** `data/splits/fights_remaining_mixed/carlos_condit_vs_nick_diaz_ufc_143__QKC_fzMXUD8__round5.mp4` (`9,000` frames, `30.00000` FPS)
- **Anotación RGB directa:** [round5.md](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/reports/direct_actions/condit_diaz/round5.md) — `152` acciones (`66` Condit, `86` Diaz), `563/563` hojas RGB, `0` huecos, `4` intervalos ambiguos.
- **Pipeline de pose:** `data/processed/poses_direct_actions/carlos_condit_vs_nick_diaz_ufc_143__QKC_fzMXUD8__round5` (`794.02 s`, `cpu`, `14.26 FPS`).

## Auditoría de identidad y revisión articular
- **Auditoría visual de identidad:** `2,866/2,866` frames revisados en `233` hojas de overlay (`353` spans fusionados, `152/152` ventanas de acción cubiertas). Archivo: [identity_decisions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/condit_diaz/round5_refinement/identity_decisions.json).
  - `carlos_condit`: `2,407` verificados, `339` ausentes, `120` `wrong_person`, `0` duplicados, `0` sin resolver.
  - `nick_diaz`: `2,474` verificados, `263` ausentes, `98` `wrong_person`, `31` duplicados, `0` sin resolver.
- **Revisión articular Pass-1:** `233/233` hojas revisadas (`66` intervalos marcados). Archivo: [joint_review_progress.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/condit_diaz/round5_refinement/joint_review_progress.json).
- **Inspección de detalle con zoom:** `101` hojas de detalle inspeccionadas -> `3,584` exclusiones puntuales guardadas (`0` omitidas). Archivo: [joint_exclusions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/condit_diaz/round5_refinement/joint_exclusions.json).

## Validación `v4` (post-exclusiones)
- **Estricta** ([v4_validation.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/condit_diaz/round5_refinement/v4_validation.json)): `{'model_smoke_pass': 45, 'identity_unresolved': 106, 'no_usable_attacker_during_action': 1}` -> **`45/152` (`29.6%`)**.
- **Con máscara parcial** ([v4_validation_masked_context.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/condit_diaz/round5_refinement/v4_validation_masked_context.json)): `{'model_smoke_pass': 45, 'masked_context_model_smoke_pass': 98, 'masked_no_verified_attacker_during_action': 4, 'masked_no_usable_attacker_pose_during_action': 4, 'no_usable_attacker_during_action': 1}` -> **`143/152` (`94.1%`) utilizables para entrenamiento** (`9` descartadas: `4` sin identidad verificada del atacante y `5` sin pose usable del atacante durante la acción).

| Clase | Total | Estricta `v4` | Enmascarada `v4` (útil) | Descartadas |
| --- | ---: | ---: | ---: | ---: |
| `punch_head` | 115 | 38 | 108 | 7 (`4` pose, `3` ID) |
| `kick_head` | 11 | 1 | 11 | 0 |
| `kick_leg` | 9 | 4 | 9 | 0 |
| `kick_body` | 9 | 1 | 9 | 0 |
| `punch_body` | 5 | 1 | 4 | 1 (ID) |
| `other_strike` | 3 | 0 | 2 | 1 (pose) |
| **Total** | **152** | **45** | **143** | **9** |

## Limpieza de temporales
- Eliminados `1,131` archivos temporales (`506.24 MiB`): `563` JPGs RGB, `233` overlays, `234` archivos de revisión articular Pass-1 y `101` hojas de detalle. Registro: [round5_cleanup_20261208.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/condit_diaz/round5_refinement/round5_cleanup_20261208.json).
