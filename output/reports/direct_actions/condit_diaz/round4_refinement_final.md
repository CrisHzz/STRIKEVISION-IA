# Carlos Condit vs. Nick Diaz (UFC 143) — Round 4 (Refinamiento Final)

- **Video:** `data/splits/fights_remaining_mixed/carlos_condit_vs_nick_diaz_ufc_143__QKC_fzMXUD8__round4.mp4` (`9,000` frames, `30.00000` FPS)
- **Anotación RGB directa:** [round4.md](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/reports/direct_actions/condit_diaz/round4.md) — `165` acciones (`105` Condit, `60` Diaz), `563/563` hojas RGB, `0` huecos, `0` intervalos ambiguos.
- **Pipeline de pose:** `data/processed/poses_direct_actions/carlos_condit_vs_nick_diaz_ufc_143__QKC_fzMXUD8__round4` (`799.91 s`, `cpu`, `14.59 FPS`).

## Auditoría de identidad y revisión articular
- **Auditoría visual de identidad:** `3,216/3,216` frames revisados en `263` hojas de overlay (`369` spans fusionados, `165/165` ventanas de acción cubiertas). Archivo: [identity_decisions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/condit_diaz/round4_refinement/identity_decisions.json).
  - `carlos_condit`: `2,921` verificados, `136` ausentes, `158` `wrong_person`, `1` duplicado, `0` sin resolver.
  - `nick_diaz`: `2,962` verificados, `93` ausentes, `160` `wrong_person`, `1` duplicado, `0` sin resolver.
- **Revisión articular Pass-1:** `263/263` hojas revisadas (`51` intervalos marcados). Archivo: [joint_review_progress.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/condit_diaz/round4_refinement/joint_review_progress.json).
- **Inspección de detalle con zoom:** `42` hojas de detalle inspeccionadas -> `1,857` exclusiones puntuales guardadas (`0` omitidas). Archivo: [joint_exclusions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/condit_diaz/round4_refinement/joint_exclusions.json).

## Validación `v4` (post-exclusiones)
- **Estricta** ([v4_validation.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/condit_diaz/round4_refinement/v4_validation.json)): `{'model_smoke_pass': 48, 'identity_unresolved': 117}` -> **`48/165` (`29.1%`)**.
- **Con máscara parcial** ([v4_validation_masked_context.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/condit_diaz/round4_refinement/v4_validation_masked_context.json)): `{'model_smoke_pass': 48, 'masked_context_model_smoke_pass': 115, 'masked_no_verified_attacker_during_action': 1, 'masked_no_usable_attacker_pose_during_action': 1}` -> **`163/165` (`98.8%`) utilizables para entrenamiento** (`2` descartadas: `1` sin identidad verificada del atacante y `1` sin pose usable del atacante durante la acción).

| Clase | Total | Estricta `v4` | Enmascarada `v4` (útil) | Descartadas |
| --- | ---: | ---: | ---: | ---: |
| `punch_head` | 119 | 41 | 118 | 1 (ID) |
| `kick_leg` | 18 | 2 | 17 | 1 (pose) |
| `kick_body` | 10 | 3 | 10 | 0 |
| `kick_head` | 8 | 0 | 8 | 0 |
| `punch_body` | 6 | 1 | 6 | 0 |
| `other_strike` | 4 | 1 | 4 | 0 |
| **Total** | **165** | **48** | **163** | **2** |

## Limpieza de temporales
- Eliminados `1,132` archivos temporales (`529.68 MiB`): `563` JPGs RGB, `263` overlays, `264` archivos de revisión articular Pass-1 y `42` hojas de detalle. Registro: [round4_cleanup_20261208.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/condit_diaz/round4_refinement/round4_cleanup_20261208.json).
