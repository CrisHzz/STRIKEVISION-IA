# T.J. Dillashaw vs. Renan Barão II (UFC on FOX 16) — Round 3 Refinement Final

- **Pelea:** `tj_dillashaw_vs_renan_barao_ii_ufc_on_fox_16__Z1EQ3DkkswE` (`db2`)
- **Round:** 3 (`7,150` frames, `447` hojas RGB, `25.00000 fps`)
- **Acciones en bruto:** `166` (`0` ambiguas)

## Resultados de Refinamiento `v4`

- **Pipeline de poses:** `771.00 s` (`13.67 FPS`), `13,229/13,229` registros marcados `visible: true` en `pose.jsonl`.
- **Identidad visual:** `2,758/2,758` frames revisados (`66` spans, `166/166` ventanas completas). En `bf_identity_audit.py` ambos slots (`1`/`2`) quedaron sin coincidencia con los `track_id` de `pose.jsonl` (mismo hallazgo que R1–R2), por lo que se omitió Pass-1/Detalles para ahorrar créditos.
- **Validación estricta (`v4_validation.json`):** `0` `model_smoke_pass`, `166` `identity_unresolved`.
- **Validación enmascarada (`v4_validation_masked_context.json`):** `0` `model_smoke_pass`, `166` `masked_no_verified_attacker_during_action`.
