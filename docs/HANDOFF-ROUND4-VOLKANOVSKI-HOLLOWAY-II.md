# Entrega de trabajo: Volkanovski vs. Holloway II, round 4

**Estado al 19 de noviembre de 2026: COMPLETADO (revisión 414).** Se completó la segunda mitad de la primera pasada visual (`251/251` hojas, `3 102/3 102` cuadros), se ampliaron e inspeccionaron los `167/167` intervalos señalados (incluidos `5095–5103` y `1044–1050`), se auditaron visualmente los puntos reactivados por el filtro temporal, se regeneraron y validaron las máscaras finales (`3a6d77d273251faa70a3cb7917c95ac12ec627c70af6a81b527fbb610640d9dc`) y se purgaron `644` archivos temporales de revisión (`318.4 MiB`). `training_ready: false` y `training_mask: 0` (sin entrenamiento ni publicación en corpus). Ver estado vigente en `output/annotation_audits/volkanovski_holloway_ii/round4_refinement/round4_refinement_final.md` y `.json`.

## Contexto que debe leerse

1. `docs/CONTEXTO-STRIKEVISION-ML-2026-10-26.md`.
2. `docs/PLAN-ANOTACION-DIRECTA-FIGHTS-REMAINING-MIXED.md`.
3. `docs/Plan de refinamiento post Autoanotacion.md`, especialmente la sección 13.
4. `docs/STRIKE-ANNOTATION-CONTRACT.md` y `docs/PLAN-ACTION-RECOGNITION.md`.
5. `docs/PROMPT-AGENTE-STRIKEVISION.md`.

Los documentos generales pueden contener información histórica. Para el estado actual del round prevalecen este archivo y los artefactos específicos indicados abajo. La primera pasada de geometría no equivale a una aprobación final de entrenamiento.

## Fuentes y datos vigentes

- Video: `data/splits/fights_remaining_mixed/alexander_volkanovski_vs_max_holloway_ii_ufc_251__rXVF_mTnTbc__round4.mp4`.
- Anotación oficial: `data/annotations/action_strikes_direct_v1/alexander_volkanovski_vs_max_holloway_ii_ufc_251__rXVF_mTnTbc__round4.json`, revisión **414**, SHA-256 `c603b7d64b2d64c0d422fb57c64746b5f40f9d12c1abfdbe0594e98997eee516`.
- Poses y tracking: `data/processed/poses_direct_actions/alexander_volkanovski_vs_max_holloway_ii_ufc_251__rXVF_mTnTbc__round4/`.
- Directorio de trabajo: `output/annotation_audits/volkanovski_holloway_ii/round4_refinement/`.
- Estado general y conteos: `output/annotation_audits/volkanovski_holloway_ii/round4_progress.json`.

El video tiene 8.091 cuadros y la revisión RGB previa registró 506/506 hojas, 195 acciones positivas, 29 pares simultáneos y 35 intervalos ambiguos. Conteo por clase: `punch_head` 159, `punch_body` 4, `kick_leg` 15, `kick_body` 11, `kick_head` 3 y `other_strike` 3. Conservar los golpes simultáneos y no inventar acciones o identidades.

La revisión 413 tenía 197 acciones; la 414 tiene 195. Los derivados viejos se archivaron en `round4_refinement/history_revision_413_12084ccdb725/`. Se desconoce por qué se eliminaron previamente dos registros; **no restaurarlos ni volver a eliminarlos sin evidencia**. El PDF viejo describe 197 acciones y **no representa la revisión actual**.

## Punto exacto del refinamiento

- La auditoría previa de identidad cubre las 195 ventanas y sus 3.102 cuadros únicos de contexto. Las identidades no verificadas ya están enmascaradas; mantener fuera al árbitro.
- La **primera pasada visual de geometría** cubre **1.771/3.102 cuadros** en **144/251 hojas**. Es triage, no aprobación de todos los puntos.
- `joint_review_progress.json` tiene 103 intervalos señalados: **7** revisados con exclusiones y **96** pendientes de revisión ampliada. El siguiente índice de hoja es **336**. Verificar el archivo en vez de suponer que sigue siendo el próximo si otro proceso avanza.
- Intervalo parcialmente ampliado: Volkanovski `5095–5128`; se vieron y registraron `5104–5128`, faltan **5095–5103**. Las imágenes ampliadas de esos últimos cuadros ya se generaron en `joint_details/cc48e485217137f3887586cb645720071d931c26b6b9cb246b006028fbbf4a67/`, pero **no se revisaron visualmente** antes de la entrega. No marcarlas como vistas sin abrirlas.
- Las correcciones visuales están en `joint_exclusions.json` con peleador, articulación, rango y evidencia. No son cambios a las etiquetas RGB. Cada exclusión debe referirse solo a cuadros con identidad `verified`; para una secuencia con saltos de identidad hay que dividir el rango.
- `geometry_masks.npz` actual tiene SHA-256 `cc48e485217137f3887586cb645720071d931c26b6b9cb246b006028fbbf4a67`. Respecto a la máscara base hay 1.640 **apariciones de puntos en ventanas**, no cuadros únicos, eliminadas y cero añadidas. Una corrección puede afectar varias ventanas solapadas.
- Se detectó que al regenerar máscaras el filtro temporal puede reactivar puntos previamente ocultos. Comparar con `joint_review_base_masks_*.npz` después de cada reconstrucción y revisar visualmente los puntos añadidos antes de aceptarlos.
- `training_ready` y `visual_approval` son falsos; la máscara de aprobación de entrenamiento no contiene ejemplos aprobados. Las pruebas técnicas no sustituyen la validación visual ni el cargador real.

## Herramientas de continuación

Python del proyecto: `C:\Users\Cristian\miniconda3\envs\strikevision_ML\python.exe`. Ejecutar desde la raíz del repositorio. Los scripts se añadieron o adaptaron para este flujo y deben conservarse:

- `scripts/annotation/render_joint_review_sheets.py`: reconstruye hojas de geometría desde el video original si se eliminaron las imágenes RGB. El directorio vigente de la pasada inicial está bajo `joint_review_overlays/e49b8fddd1f5a401b915d25eefe2f31c88323e9c8e6192890272e126e53e3d7a/`; el `manifest.json` enumera exactamente los cuadros disponibles.
- `scripts/annotation/save_joint_review_progress.py`: guarda **únicamente hojas realmente abiertas y examinadas** y los intervalos sospechosos. `--sheets` recibe índices de hoja, no números de cuadro. Acepta `--flag 'INICIO:FIN:Nombre del peleador:motivo'` para rangos continuos de cuadros presentes y vistos.
- `scripts/annotation/render_joint_review_details.py`: genera ampliaciones con los 17 puntos numerados para inspeccionar cada cuadro de un intervalo. Ejemplo: `python scripts/annotation/render_joint_review_details.py 4 --fight ii --frames 5095:5103`. Generar imágenes no cuenta como revisarlas; hay que abrirlas y registrar decisiones comprobables.
- `scripts/annotation/build_round2_refinement_masks.py --fight ii --round 4`: reconstruye las máscaras a partir de poses, decisiones de identidad y exclusiones de puntos.
- `scripts/annotation/validate_refinement_v4.py 4 --fight ii` y la misma orden con `--allow-partial-identity`: pruebas técnicas de características y forward de un modelo v4 **sin entrenar**. Sus resultados se guardan en `v4_validation.json` y `v4_validation_masked_context.json`.
- `scripts/annotation/rebase_refinement_subset.py`: conserva trazabilidad al reconciliar un subconjunto de acciones. La revisión 414 ya fue reconciliada; no repetir el rebase sin necesidad ni sobrescribir las exclusiones actuales.

Ejemplo en PowerShell para guardar una hoja **después** de haberla inspeccionado (usar otros índices y flags solo cuando corresponda):

```powershell
$projectPython = 'C:\Users\Cristian\miniconda3\envs\strikevision_ML\python.exe'
& $projectPython scripts/annotation/save_joint_review_progress.py 4 --fight ii --sheets 336
```

Para listar el trabajo pendiente a partir del estado real:

```powershell
$projectPython = 'C:\Users\Cristian\miniconda3\envs\strikevision_ML\python.exe'
@'
import json
from pathlib import Path
p = Path('output/annotation_audits/volkanovski_holloway_ii/round4_refinement')
r = json.loads((p / 'joint_review_progress.json').read_text(encoding='utf8'))
m = json.loads((p / 'joint_review_overlays' / r['base_masks_sha256'] / 'manifest.json').read_text(encoding='utf8'))
done = set(r['reviewed_sheet_indices'])
print('Proximas hojas:', [int(s['file'].split('_')[1]) // 16 for s in m['sheets'] if int(s['file'].split('_')[1]) // 16 not in done][:20])
print('Intervalos pendientes:', sum(x['status'] == 'needs_closer_review' for x in r['flagged_intervals']))
'@ | & $projectPython -
```

El manifiesto contiene los archivos de hoja y los cuadros cubiertos. Verde identifica a Volkanovski y azul a Holloway. Revisar todas las acciones que se solapan para ambos peleadores, especialmente en clinch, patadas, cambios de cámara y cuando entra el árbitro.

## Última validación y trabajo restante

La última ejecución técnica, sobre el hash actual de las máscaras, produjo:

| Resultado | Ventanas |
| --- | ---: |
| Identidad completa y forward técnico | 110 |
| Identidad parcial con contexto enmascarado y pose del atacante disponible | 83 |
| Sin pose utilizable del atacante durante los pasos muestreados | 2 |

Las dos últimas son `punch_head` de Holloway: `06c5101ab30b44b6bd7a6560fc48da91` (cuadros 1039–1045) y `51e51970d7fc454fb8a09cac0aff1eb2` (4081–4084). Las anotaciones RGB se conservan, pero no se deben presentar como ejemplos listos para entrenamiento mientras la pose del atacante no sea utilizable. Investigar si existe una corrección legítima; no restaurar puntos erróneos para que pase la prueba.

Falta terminar la primera pasada, ampliar y resolver los intervalos pendientes con evidencia, revisar las dos acciones anteriores, verificar máscaras y exclusiones, repetir ambas pruebas técnicas y validar con el cargador real si se prepara el piloto v4. Actualizar los reportes y el estado solamente con resultados verificables. No declarar el round listo por el mero hecho de que un forward técnico pase. No se entrenó ni se incorporó este round al dataset definitivo durante esta tarea.

Conservar las imágenes y artefactos de revisión mientras el proceso esté incompleto. Aplicar la limpieza pedida por el usuario solo después de terminar y preservar anotaciones, poses, tracking, máscaras, decisiones y trazabilidad. No generar un PDF como parte de esta entrega salvo que el usuario lo solicite.
