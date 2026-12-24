# Donald Cerrone vs. Al Iaquinta (UFC Ottawa) — Round 5 (Refinamiento Final)

- **Video:** `data/splits/fights_remaining_mixed/donald_cerrone_vs_al_iaquinta_ufc_ottawa__HCS-vt1ipT8__round5.mp4` (`8,932` frames, `29.97003` FPS)
- **Anotación RGB directa:** [donald_cerrone_vs_al_iaquinta_ufc_ottawa__HCS-vt1ipT8__round5.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/data/annotations/action_strikes_direct_v1/donald_cerrone_vs_al_iaquinta_ufc_ottawa__HCS-vt1ipT8__round5.json) — `158` acciones (`91` Cerrone, `67` Iaquinta), `559/559` hojas RGB cubiertas, `0` solapamientos duplicados.
- **Pipeline de pose:** `data/processed/poses_direct_actions/donald_cerrone_vs_al_iaquinta_ufc_ottawa__HCS-vt1ipT8__round5` (`903.02 s`, `cpu`, `13.30 FPS` tracking).

## Auditoría de identidad y revisión articular
- **Auditoría visual de identidad:** `2,891/2,891` frames revisados en `236` hojas de overlay (`257` spans fusionados, `158/158` ventanas de acción cubiertas). Archivo: [identity_decisions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/cerrone_iaquinta/round5_refinement/identity_decisions.json).
  - `donald_cerrone`: `2,686` verificados, `64` ausentes, `136` `wrong_person`, `5` duplicados.
  - `al_iaquinta`: `2,705` verificados, `86` ausentes, `99` `wrong_person`, `1` duplicado.
- **Revisión articular Pass-1:** `236/236` hojas revisadas (`33` intervalos marcados). Archivo: [joint_review_progress.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/cerrone_iaquinta/round5_refinement/joint_review_progress.json).
- **Inspección de detalle con zoom:** `21` hojas de detalle inspeccionadas -> `584` exclusiones puntuales guardadas (`0` omitidas). Archivo: [joint_exclusions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/cerrone_iaquinta/round5_refinement/joint_exclusions.json).

## Validación `v4` (post-exclusiones)
- **Estricta** ([v4_validation.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/cerrone_iaquinta/round5_refinement/v4_validation.json)): `{'model_smoke_pass': 77, 'identity_unresolved': 80, 'no_usable_attacker_during_action': 1}` -> **`77/158` (`48.7%`)**.
- **Con máscara parcial** ([v4_validation_masked_context.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/cerrone_iaquinta/round5_refinement/v4_validation_masked_context.json)): `{'model_smoke_pass': 77, 'masked_context_model_smoke_pass': 78, 'no_usable_attacker_during_action': 1, 'masked_no_usable_attacker_pose_during_action': 1, 'masked_no_verified_attacker_during_action': 1}` -> **`155/158` (`98.1%`) utilizables para entrenamiento** (`3` descartadas en `punch_head`).

| Clase | Total | Estricta `v4` | Enmascarada `v4` (útil) | Descartadas |
| --- | ---: | ---: | ---: | ---: |
| `punch_head` | 136 | 69 | 133 | 3 |
| `kick_leg` | 8 | 2 | 8 | 0 |
| `kick_head` | 6 | 2 | 6 | 0 |
| `kick_body` | 4 | 2 | 4 | 0 |
| `punch_body` | 3 | 2 | 3 | 0 |
| `other_strike` | 1 | 0 | 1 | 0 |
| **Total** | **158** | **77** | **155** | **3** |

## Limpieza de temporales
- Eliminados `1,053` archivos temporales (`543.96 MiB`): `559` JPGs RGB, `236` overlays, `237` archivos de revisión articular Pass-1 y `21` hojas de detalle. Registro: [round5_cleanup_20261214.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/cerrone_iaquinta/round5_refinement/round5_cleanup_20261214.json).
