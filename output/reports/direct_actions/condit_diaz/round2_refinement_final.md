# Carlos Condit vs. Nick Diaz (UFC 143) — Round 2 (Refinamiento Final)

- **Video:** `data/splits/fights_remaining_mixed/carlos_condit_vs_nick_diaz_ufc_143__QKC_fzMXUD8__round2.mp4` (`9,000` frames, `30.00000` FPS)
- **Anotación RGB directa:** [round2.md](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/reports/direct_actions/condit_diaz/round2.md) — `256` acciones (`144` Condit, `112` Diaz), `563/563` hojas RGB, `0` huecos, `6` intervalos ambiguos.
- **Pipeline de pose:** `data/processed/poses_direct_actions/carlos_condit_vs_nick_diaz_ufc_143__QKC_fzMXUD8__round2` (`731.30 s`, `cpu`, `16.38 FPS`).

## Auditoría de identidad y revisión articular
- **Auditoría visual de identidad:** `4,109/4,109` frames revisados en `321` hojas de overlay (`565` spans fusionados, `256/256` ventanas de acción cubiertas). Archivo: [identity_decisions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/condit_diaz/round2_refinement/identity_decisions.json).
  - `carlos_condit`: `3,692` verificados, `209` ausentes, `201` `wrong_person`, `7` duplicados, `0` sin resolver.
  - `nick_diaz`: `3,689` verificados, `189` ausentes, `216` `wrong_person`, `15` duplicados, `0` sin resolver.
- **Revisión articular Pass-1:** `321/321` hojas revisadas (`191` intervalos marcados). Archivo: [joint_review_progress.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/condit_diaz/round2_refinement/joint_review_progress.json).
- **Inspección de detalle con zoom:** `137` hojas de detalle inspeccionadas -> `4,120` exclusiones puntuales guardadas (`0` omitidas). Archivo: [joint_exclusions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/condit_diaz/round2_refinement/joint_exclusions.json).

## Validación `v4` (post-exclusiones)
- **Estricta** ([v4_validation.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/condit_diaz/round2_refinement/v4_validation.json)): `{'model_smoke_pass': 69, 'identity_unresolved': 187}` -> **`69/256` (`27.0%`)**.
- **Con máscara parcial** ([v4_validation_masked_context.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/condit_diaz/round2_refinement/v4_validation_masked_context.json)): `{'model_smoke_pass': 69, 'masked_context_model_smoke_pass': 174, 'masked_no_verified_attacker_during_action': 8, 'masked_no_usable_attacker_pose_during_action': 5}` -> **`243/256` (`94.9%`) utilizables para entrenamiento** (`13` descartadas: `8` sin identidad verificada del atacante y `5` sin pose usable del atacante durante la acción).

| Clase | Total | Estricta `v4` | Enmascarada `v4` (útil) | Descartadas |
| --- | ---: | ---: | ---: | ---: |
| `punch_head` | 204 | 57 | 194 | 10 (`4` pose, `6` ID) |
| `punch_body` | 17 | 4 | 15 | 2 (`1` pose, `1` ID) |
| `kick_leg` | 16 | 2 | 15 | 1 (ID) |
| `other_strike` | 8 | 1 | 8 | 0 |
| `kick_body` | 6 | 5 | 6 | 0 |
| `kick_head` | 5 | 0 | 5 | 0 |
| **Total** | **256** | **69** | **243** | **13** |

## Limpieza de temporales
- Eliminados `1,343` archivos temporales (`621.33 MiB`): `563` JPGs RGB, `321` overlays, `322` archivos de revisión articular Pass-1 y `137` hojas de detalle. Registro: [round2_cleanup_20261207.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/condit_diaz/round2_refinement/round2_cleanup_20261207.json).
