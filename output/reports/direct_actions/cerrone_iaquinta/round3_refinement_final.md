# Donald Cerrone vs. Al Iaquinta (UFC Ottawa) — Round 3 (Refinamiento Final)

- **Video:** `data/splits/fights_remaining_mixed/donald_cerrone_vs_al_iaquinta_ufc_ottawa__HCS-vt1ipT8__round3.mp4` (`9,650` frames, `29.97003` FPS)
- **Anotación RGB directa:** [round3.md](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/reports/direct_actions/cerrone_iaquinta/round3.md) — `158` acciones (`96` Cerrone, `62` Iaquinta), `604/604` hojas RGB, `0` huecos, `5` intervalos ambiguos.
- **Pipeline de pose:** `data/processed/poses_direct_actions/donald_cerrone_vs_al_iaquinta_ufc_ottawa__HCS-vt1ipT8__round3` (`973.23 s`, `cpu`, `13.27 FPS`).

## Auditoría de identidad y revisión articular
- **Auditoría visual de identidad:** `3,034/3,034` frames revisados en `262` hojas de overlay (`282` spans fusionados, `158/158` ventanas de acción cubiertas). Archivo: [identity_decisions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/cerrone_iaquinta/round3_refinement/identity_decisions.json).
  - `donald_cerrone`: `2,673` verificados, `60` ausentes, `179` `wrong_person`, `1` duplicado, `121` `unresolved` (cajas fusionadas en *ground-and-pound* `7430..7432` y `8792..8927`).
  - `al_iaquinta`: `2,672` verificados, `113` ausentes, `127` `wrong_person`, `1` duplicado, `121` `unresolved`.
- **Revisión articular Pass-1:** `262/262` hojas revisadas (`55` intervalos marcados). Archivo: [joint_review_progress.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/cerrone_iaquinta/round3_refinement/joint_review_progress.json).
- **Inspección de detalle con zoom:** `35` hojas de detalle inspeccionadas -> `880` exclusiones puntuales guardadas (`0` omitidas). Archivo: [joint_exclusions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/cerrone_iaquinta/round3_refinement/joint_exclusions.json).

## Validación `v4` (post-exclusiones)
- **Estricta** ([v4_validation.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/cerrone_iaquinta/round3_refinement/v4_validation.json)): `{'model_smoke_pass': 74, 'identity_unresolved': 84}` -> **`74/158` (`46.8%`)**.
- **Con máscara parcial** ([v4_validation_masked_context.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/cerrone_iaquinta/round3_refinement/v4_validation_masked_context.json)): `{'model_smoke_pass': 74, 'masked_context_model_smoke_pass': 69, 'masked_no_verified_attacker_during_action': 12, 'masked_no_usable_attacker_pose_during_action': 3}` -> **`143/158` (`90.5%`) utilizables para entrenamiento** (`15` descartadas: `12` sin identidad verificada del atacante —incluyendo el tramo de *ground-and-pound* fusionado— y `3` sin pose usable del atacante durante la acción).

| Clase | Total | Estricta `v4` | Enmascarada `v4` (útil) | Descartadas |
| --- | ---: | ---: | ---: | ---: |
| `punch_head` | 129 | 59 | 115 | 14 (`11` ID, `3` pose) |
| `kick_head` | 9 | 4 | 9 | 0 |
| `kick_body` | 7 | 4 | 7 | 0 |
| `kick_leg` | 6 | 3 | 6 | 0 |
| `punch_body` | 5 | 4 | 4 | 1 (ID) |
| `other_strike` | 2 | 0 | 2 | 0 |
| **Total** | **158** | **74** | **143** | **15** |

## Limpieza de temporales
- Eliminados `1,164` archivos temporales (`581.48 MiB`): `604` JPGs RGB, `262` overlays, `263` archivos de revisión articular Pass-1 y `35` hojas de detalle. Registro: [round3_cleanup_20261209.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/cerrone_iaquinta/round3_refinement/round3_cleanup_20261209.json).
