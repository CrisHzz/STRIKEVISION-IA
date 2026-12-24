# Donald Cerrone vs. Al Iaquinta (UFC Ottawa) — Round 2 (Refinamiento Final)

- **Video:** `data/splits/fights_remaining_mixed/donald_cerrone_vs_al_iaquinta_ufc_ottawa__HCS-vt1ipT8__round2.mp4` (`8,782` frames, `29.97003` FPS)
- **Anotación RGB directa:** [round2.md](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/reports/direct_actions/cerrone_iaquinta/round2.md) — `184` acciones (`91` Cerrone, `93` Iaquinta), `549/549` hojas RGB, `0` huecos, `4` intervalos ambiguos.
- **Pipeline de pose:** `data/processed/poses_direct_actions/donald_cerrone_vs_al_iaquinta_ufc_ottawa__HCS-vt1ipT8__round2` (`880.72 s`, `cpu`, `13.30 FPS`).

## Auditoría de identidad y revisión articular
- **Auditoría visual de identidad:** `3,304/3,304` frames revisados en `271` hojas de overlay (`257` spans fusionados, `184/184` ventanas de acción cubiertas). Archivo: [identity_decisions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/cerrone_iaquinta/round2_refinement/identity_decisions.json).
  - `donald_cerrone`: `3,098` verificados, `57` ausentes, `143` `wrong_person`, `6` duplicados, `0` sin resolver.
  - `al_iaquinta`: `3,169` verificados, `81` ausentes, `54` `wrong_person`, `0` duplicados, `0` sin resolver.
- **Revisión articular Pass-1:** `271/271` hojas revisadas (`46` intervalos marcados). Archivo: [joint_review_progress.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/cerrone_iaquinta/round2_refinement/joint_review_progress.json).
- **Inspección de detalle con zoom:** `35` hojas de detalle inspeccionadas -> `461` exclusiones puntuales guardadas (`0` omitidas). Archivo: [joint_exclusions.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/cerrone_iaquinta/round2_refinement/joint_exclusions.json).

## Validación `v4` (post-exclusiones)
- **Estricta** ([v4_validation.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/cerrone_iaquinta/round2_refinement/v4_validation.json)): `{'model_smoke_pass': 103, 'identity_unresolved': 80, 'no_usable_attacker_during_action': 1}` -> **`103/184` (`56.0%`)**.
- **Con máscara parcial** ([v4_validation_masked_context.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/cerrone_iaquinta/round2_refinement/v4_validation_masked_context.json)): `{'model_smoke_pass': 103, 'masked_context_model_smoke_pass': 75, 'masked_no_usable_attacker_pose_during_action': 3, 'masked_no_verified_attacker_during_action': 2, 'no_usable_attacker_during_action': 1}` -> **`178/184` (`96.7%`) utilizables para entrenamiento** (`6` descartadas: `4` sin pose usable del atacante y `2` sin identidad verificada del atacante durante la acción).

| Clase | Total | Estricta `v4` | Enmascarada `v4` (útil) | Descartadas |
| --- | ---: | ---: | ---: | ---: |
| `punch_head` | 152 | 85 | 147 | 5 (`3` pose, `2` ID) |
| `punch_body` | 11 | 8 | 10 | 1 (pose) |
| `kick_leg` | 9 | 4 | 9 | 0 |
| `kick_body` | 5 | 3 | 5 | 0 |
| `kick_head` | 4 | 2 | 4 | 0 |
| `other_strike` | 3 | 1 | 3 | 0 |
| **Total** | **184** | **103** | **178** | **6** |

## Limpieza de temporales
- Eliminados `1,127` archivos temporales (`601.70 MiB`): `549` JPGs RGB, `271` overlays, `272` archivos de revisión articular Pass-1 y `35` hojas de detalle. Registro: [round2_cleanup_20261209.json](file:///c:/Users/Cristian/Documents/UFC%20TRACKER/output/annotation_audits/cerrone_iaquinta/round2_refinement/round2_cleanup_20261209.json).
