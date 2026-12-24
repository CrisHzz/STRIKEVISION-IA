# Donald Cerrone vs. Al Iaquinta (UFC Ottawa) — Round 4 (Refinamiento Final)

- **Video:** `data/splits/fights_remaining_mixed/donald_cerrone_vs_al_iaquinta_ufc_ottawa__HCS-vt1ipT8__round4.mp4` (`7,852` frames, `29.97003` FPS)
- **Anotación RGB directa:** [donald_cerrone_vs_al_iaquinta_ufc_ottawa__HCS-vt1ipT8__round4.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/data/annotations/action_strikes_direct_v1/donald_cerrone_vs_al_iaquinta_ufc_ottawa__HCS-vt1ipT8__round4.json) — `103` acciones (`75` Cerrone, `28` Iaquinta), `491/491` hojas RGB cubiertas, `0` solapamientos duplicados, `2` intervalos ambiguos.
- **Pipeline de pose:** `data/processed/poses_direct_actions/donald_cerrone_vs_al_iaquinta_ufc_ottawa__HCS-vt1ipT8__round4` (`827.24 s`, `cpu`, `12.49 FPS` tracking).

## Auditoría de identidad y revisión articular
- **Auditoría visual de identidad:** `1,859/1,859` frames revisados en `154` hojas de overlay (`167` spans fusionados, `103/103` ventanas de acción cubiertas). Archivo: [identity_decisions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/cerrone_iaquinta/round4_refinement/identity_decisions.json).
  - `donald_cerrone`: `1,699` verificados, `48` ausentes, `105` `wrong_person`, `7` duplicados.
  - `al_iaquinta`: `1,658` verificados, `66` ausentes, `135` `wrong_person`.
- **Revisión articular Pass-1:** `154/154` hojas revisadas (`28` intervalos marcados). Archivo: [joint_review_progress.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/cerrone_iaquinta/round4_refinement/joint_review_progress.json).
- **Inspección de detalle con zoom:** `28` hojas de detalle inspeccionadas -> `835` exclusiones puntuales guardadas (`0` omitidas). Archivo: [joint_exclusions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/cerrone_iaquinta/round4_refinement/joint_exclusions.json).

## Validación `v4` (post-exclusiones)
- **Estricta** ([v4_validation.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/cerrone_iaquinta/round4_refinement/v4_validation.json)): `{'model_smoke_pass': 51, 'identity_unresolved': 52}` -> **`51/103` (`49.5%`)**.
- **Con máscara parcial** ([v4_validation_masked_context.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/cerrone_iaquinta/round4_refinement/v4_validation_masked_context.json)): `{'model_smoke_pass': 51, 'masked_context_model_smoke_pass': 46, 'masked_no_verified_attacker_during_action': 4, 'masked_no_usable_attacker_pose_during_action': 2}` -> **`97/103` (`94.2%`) utilizables para entrenamiento** (`6` descartadas: `4` sin identidad verificada del atacante y `2` sin pose usable del atacante durante la acción).

| Clase | Total | Estricta `v4` | Enmascarada `v4` (útil) | Descartadas |
| --- | ---: | ---: | ---: | ---: |
| `punch_head` | 88 | 44 | 82 | 6 (`4` ID, `2` pose) |
| `kick_head` | 6 | 1 | 6 | 0 |
| `punch_body` | 4 | 4 | 4 | 0 |
| `kick_body` | 2 | 2 | 2 | 0 |
| `other_strike` | 2 | 0 | 2 | 0 |
| `kick_leg` | 1 | 0 | 1 | 0 |
| **Total** | **103** | **51** | **97** | **6** |

## Limpieza de temporales
- Eliminados `828` archivos temporales (`413.01 MiB`): `491` JPGs RGB, `154` overlays, `155` archivos de revisión articular Pass-1 y `28` hojas de detalle. Registro: [round4_cleanup_20261210.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/cerrone_iaquinta/round4_refinement/round4_cleanup_20261210.json).
