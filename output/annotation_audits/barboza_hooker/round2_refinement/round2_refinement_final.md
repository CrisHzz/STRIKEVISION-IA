# Refinamiento Final — Edson Barboza vs. Dan Hooker (UFC Milwaukee) · Round 2

- **JSON canónico:** `data/annotations/action_strikes_direct_v1/edson_barboza_vs_dan_hooker_ufc_milwaukee__ohgMDvJtY_M__round2.json` (`revision: 218`, `209` acciones + `5` ambiguas)
- **Identidad visual:** `4,059 / 4,059` cuadros requeridos revisados (`209 / 209` ventanas completas, `0` pendientes) en `identity_decisions.json`
- **Revisión de articulaciones:** `318 / 318` hojas inspeccionadas (`68` intervalos marcados → `115` hojas de detalle → `3,580` exclusiones de `(cuadro, peleador, articulación)` guardadas en `joint_exclusions.json`)
- **Máscaras finales (`geometry_masks.npz`):** reconstruidas tras exclusiones
- **Validación v4/v5 post-limpieza:**
  - **Estricta (`v4_validation.json`):** `model_smoke_pass: 110`, `identity_unresolved: 98`, `no_usable_attacker_during_action: 1`
  - **Enmascarada (`v4_validation_masked.json`):** `model_smoke_pass: 110`, `masked_context_model_smoke_pass: 72` (**`182 / 209` utilizables**, `87.1%`), `masked_no_verified_attacker_during_action: 16`, `masked_no_usable_attacker_pose_during_action: 10`, `no_usable_attacker_during_action: 1`
- **Estado de entrenamiento:** pendiente de promoción explícita al corpus hasta completar el Round 3 y cerrar la pelea.
