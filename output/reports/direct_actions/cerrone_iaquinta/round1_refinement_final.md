# Donald Cerrone vs. Al Iaquinta (UFC Ottawa) — Round 1 (Refinamiento Final)

- **Video:** `data/splits/fights_remaining_mixed/donald_cerrone_vs_al_iaquinta_ufc_ottawa__HCS-vt1ipT8__round1.mp4` (`8,872` frames, `29.97003` FPS)
- **Anotación RGB directa:** [round1.md](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/reports/direct_actions/cerrone_iaquinta/round1.md) — `157` acciones (`71` Cerrone, `86` Iaquinta), `555/555` hojas RGB, `0` huecos, `0` intervalos ambiguos.
- **Pipeline de pose:** `data/processed/poses_direct_actions/donald_cerrone_vs_al_iaquinta_ufc_ottawa__HCS-vt1ipT8__round1` (`892.95 s`, `cpu`, `13.44 FPS`).

## Auditoría de identidad y revisión articular
- **Auditoría visual de identidad:** `2,808/2,808` frames revisados en `232` hojas de overlay (`261` spans fusionados tras corrección visual de `56` frames en `3264..3455`, `157/157` ventanas cubiertas). Archivo: [identity_decisions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/cerrone_iaquinta/round1_refinement/identity_decisions.json).
  - `donald_cerrone`: `2,612` verificados, `68` ausentes, `127` `wrong_person`, `1` duplicado, `0` sin resolver.
  - `al_iaquinta`: `2,580` verificados, `54` ausentes, `139` `wrong_person`, `35` duplicados, `0` sin resolver.
- **Revisión articular Pass-1:** `232/232` hojas revisadas (`62` intervalos marcados). Archivo: [joint_review_progress.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/cerrone_iaquinta/round1_refinement/joint_review_progress.json).
- **Inspección de detalle con zoom:** `36` hojas de detalle inspeccionadas -> `700` exclusiones puntuales guardadas (`0` omitidas). Archivo: [joint_exclusions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/cerrone_iaquinta/round1_refinement/joint_exclusions.json).

## Validación `v4` (post-exclusiones)
- **Estricta** ([v4_validation.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/cerrone_iaquinta/round1_refinement/v4_validation.json)): `{'model_smoke_pass': 68, 'identity_unresolved': 89}` -> **`68/157` (`43.3%`)**.
- **Con máscara parcial** ([v4_validation_masked_context.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/cerrone_iaquinta/round1_refinement/v4_validation_masked_context.json)): `{'model_smoke_pass': 68, 'masked_context_model_smoke_pass': 85, 'masked_no_verified_attacker_during_action': 4}` -> **`153/157` (`97.5%`) utilizables para entrenamiento** (`4` descartadas sin identidad verificada del atacante durante la acción).

| Clase | Total | Estricta `v4` | Enmascarada `v4` (útil) | Descartadas |
| --- | ---: | ---: | ---: | ---: |
| `punch_head` | 135 | 59 | 131 | 4 (ID) |
| `kick_body` | 7 | 5 | 7 | 0 |
| `kick_head` | 6 | 1 | 6 | 0 |
| `punch_body` | 6 | 1 | 6 | 0 |
| `kick_leg` | 3 | 2 | 3 | 0 |
| **Total** | **157** | **68** | **153** | **4** |

## Limpieza de temporales
- Eliminados `1,056` archivos temporales (`548.62 MiB`): `555` JPGs RGB, `232` overlays, `233` archivos de revisión articular Pass-1 y `36` hojas de detalle. Registro: [round1_cleanup_20261209.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/cerrone_iaquinta/round1_refinement/round1_cleanup_20261209.json).
