# Carlos Condit vs. Nick Diaz (UFC 143) — Round 3 (Refinamiento Final)

- **Video:** `data/splits/fights_remaining_mixed/carlos_condit_vs_nick_diaz_ufc_143__QKC_fzMXUD8__round3.mp4` (`9,000` frames, `30.00000` FPS)
- **Anotación RGB directa:** [round3.md](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/reports/direct_actions/condit_diaz/round3.md) — `253` acciones (`142` Condit, `111` Diaz), `563/563` hojas RGB, `0` huecos, `6` intervalos ambiguos.
- **Pipeline de pose:** `data/processed/poses_direct_actions/carlos_condit_vs_nick_diaz_ufc_143__QKC_fzMXUD8__round3` (`768.73 s`, `cpu`, `15.42 FPS`).

## Auditoría de identidad y revisión articular
- **Auditoría visual de identidad:** `4,041/4,041` frames revisados en `316` hojas de overlay (`539` spans fusionados, `253/253` ventanas de acción cubiertas). Archivo: [identity_decisions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/condit_diaz/round3_refinement/identity_decisions.json).
  - `carlos_condit`: `3,510` verificados, `257` ausentes, `273` `wrong_person`, `1` duplicado, `0` sin resolver.
  - `nick_diaz`: `3,719` verificados, `153` ausentes, `161` `wrong_person`, `8` duplicados, `0` sin resolver.
- **Revisión articular Pass-1:** `316/316` hojas revisadas (`85` intervalos marcados). Archivo: [joint_review_progress.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/condit_diaz/round3_refinement/joint_review_progress.json).
- **Inspección de detalle con zoom:** `68` hojas de detalle inspeccionadas -> `2,671` exclusiones puntuales guardadas (`2` omitidas por identidad no verificada). Archivo: [joint_exclusions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/condit_diaz/round3_refinement/joint_exclusions.json).

## Validación `v4` (post-exclusiones)
- **Estricta** ([v4_validation.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/condit_diaz/round3_refinement/v4_validation.json)): `{'model_smoke_pass': 72, 'identity_unresolved': 180, 'no_usable_attacker_during_action': 1}` -> **`72/253` (`28.5%`)**.
- **Con máscara parcial** ([v4_validation_masked_context.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/condit_diaz/round3_refinement/v4_validation_masked_context.json)): `{'model_smoke_pass': 72, 'masked_context_model_smoke_pass': 165, 'masked_no_verified_attacker_during_action': 6, 'masked_no_usable_attacker_pose_during_action': 9, 'no_usable_attacker_during_action': 1}` -> **`237/253` (`93.7%`) utilizables para entrenamiento** (`16` descartadas: `10` sin pose usable del atacante y `6` sin identidad verificada del atacante durante la acción).

| Clase | Total | Estricta `v4` | Enmascarada `v4` (útil) | Descartadas |
| --- | ---: | ---: | ---: | ---: |
| `punch_head` | 189 | 59 | 176 | 13 (`8` pose, `5` ID) |
| `kick_leg` | 18 | 2 | 17 | 1 (pose) |
| `kick_body` | 15 | 3 | 15 | 0 |
| `kick_head` | 14 | 4 | 13 | 1 (pose) |
| `punch_body` | 12 | 3 | 12 | 0 |
| `other_strike` | 5 | 1 | 4 | 1 (ID) |
| **Total** | **253** | **72** | **237** | **16** |

## Limpieza de temporales
- Eliminados `1,264` archivos temporales (`592.04 MiB`): `563` JPGs RGB, `316` overlays, `317` archivos de revisión articular Pass-1 y `68` hojas de detalle. Registro: [round3_cleanup_20261208.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/condit_diaz/round3_refinement/round3_cleanup_20261208.json).
