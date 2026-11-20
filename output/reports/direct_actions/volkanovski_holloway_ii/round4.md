# Round 4 — Volkanovski vs Holloway II: estado de la revisión 414

La anotación vigente registra **195 acciones**, 29 pares simultáneos y 35 intervalos ambiguos en 8.091 cuadros. Se conservó la auditoría previa de identidad sobre los **3.102 cuadros de contexto** requeridos; la revisión visual de articulaciones retenidas figura completada en el reporte final.

| Clase | Volkanovski | Holloway | Total |
|---|---:|---:|---:|
| `punch_head` | 83 | 76 | 159 |
| `punch_body` | 2 | 2 | 4 |
| `kick_leg` | 10 | 5 | 15 |
| `kick_body` | 3 | 8 | 11 |
| `kick_head` | 0 | 3 | 3 |
| `other_strike` | 0 | 3 | 3 |
| **Total** | **98** | **97** | **195** |

Las máscaras se regeneraron para la revisión 414. El primer rebase reprodujo exactamente las matrices de las 195 acciones de la revisión 413. Luego la revisión visual excluyó puntos erróneos y se regeneraron las máscaras. La prueba técnica con modelo v4 sin entrenar pasa **110 ventanas** con identidad completa y **80** con contexto parcialmente enmascarado. Cinco acciones de `punch_head` quedan sin pose útil del atacante durante sus pasos muestreados tras excluir articulaciones erróneas. Esto no equivale a una validación del cargador real ni a aprobación para entrenar. `training_mask` contiene **0** ejemplos aprobados.

La revisión anterior y el PDF histórico describían 197 acciones; el PDF fue eliminado en la limpieza del 19-11-2026 y no representaba la revisión actual. Se desconoce la razón del cambio anterior que retiró dos registros y se conserva la procedencia en `revision_414_rebase.json` y `output/annotation_audits/volkanovski_holloway_ii/round4_refinement/history_revision_413_12084ccdb725`. No se modificó el JSON canónico durante esta reconciliación.

- Hash anotación: `c603b7d64b2d64c0d422fb57c64746b5f40f9d12c1abfdbe0594e98997eee516`
- Hash máscaras: `3a6d77d273251faa70a3cb7917c95ac12ec627c70af6a81b527fbb610640d9dc`
- Pendiente: validación real del corpus y aprobación para entrenamiento. No se entrenó.




- Geometría: 3102/3102 cuadros, 251/251 hojas y 167/167 intervalos señalados revisados según `round4_refinement_final.md`.
