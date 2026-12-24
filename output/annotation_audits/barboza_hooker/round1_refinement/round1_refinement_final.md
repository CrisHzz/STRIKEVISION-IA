# Refinamiento Final — Edson Barboza vs. Dan Hooker (UFC Milwaukee) · Round 1

- **JSON canónico:** `data/annotations/action_strikes_direct_v1/edson_barboza_vs_dan_hooker_ufc_milwaukee__ohgMDvJtY_M__round1.json` (`revision: 177`, `172` acciones + `1` ambigua `8359..8362`)
- **Identidad visual:** `3,693 / 3,693` cuadros requeridos revisados (`172 / 172` ventanas completas, `0` pendientes) en `identity_decisions.json`
- **Revisión de articulaciones:** `310 / 310` hojas inspeccionadas (`66` intervalos marcados → `52` hojas de detalle → `1,295` exclusiones de `(cuadro, peleador, articulación)` guardadas en `joint_exclusions.json`)
- **Máscaras finales (`geometry_masks.npz`):** reconstruidas tras exclusiones
- **Validación v4/v5 post-limpieza:**
  - **Estricta (`v4_validation.json`):** `model_smoke_pass: 97`, `identity_unresolved: 75`
  - **Enmascarada (`v4_validation_masked.json`):** `model_smoke_pass: 97`, `masked_context_model_smoke_pass: 60` (**`157 / 172` utilizables**, `91.3%`), `masked_no_verified_attacker_during_action: 9`, `masked_no_usable_attacker_pose_during_action: 6`
- **Estado de entrenamiento:** pendiente de promoción explícita al corpus (`configs/models/action_recognition_v5.yaml` aún no incluye `barboza_hooker` hasta completar los rounds autorizados y promoverlos).
