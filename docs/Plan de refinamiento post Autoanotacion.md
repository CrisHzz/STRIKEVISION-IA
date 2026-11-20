# Plan de refinamiento post Autoanotacion

Actualizado: 16 de noviembre de 2026. Alcance: un round visualmente anotado de la pelea autorizada. Este documento define el trabajo posterior; no declara que todas sus fases estén implementadas o aprobadas.

## 1. Entrada y resultado esperado

Entrada: video original, manifiesto de hojas, JSON canónico de acciones, evidencia inspeccionada y reporte final de revisión RGB. La revisión visual completa y la preparación para entrenamiento son estados separados.

Flujo: cierre RGB → inventario de fuentes → auditoría de identidad/tracking → vinculación por cuadro → auditoría geométrica → máscaras → validación visual y correcciones → adaptador temporal v4 → validación de corpus → entrega.

Trabajar round por round, dentro de una sola pelea autorizada. Una orden para refinar un round no autoriza entrenar, promover un modelo ni iniciar otra pelea. Conservar originales y etiquetas; escribir resultados derivados versionados y reproducibles.

## 2. Cerrar y congelar la anotación visual

1. Comprobar cobertura continua desde el cuadro 0 hasta el último cuadro decodificado, incluidas las hojas finales incompletas.
2. Releer el JSON y calcular acciones por clase y peleador, ambiguos, simultáneas y duplicados. Revisar posibles duplicados de un golpe a través de bordes; no borrar solapamientos de atacantes distintos.
3. Registrar revisión y SHA-256 de anotaciones, video y manifiesto. Identificar las acciones por `action_id`, no por su posición en una lista.
4. Mantener `ambiguous` fuera de positivos. Una región revisada sin acciones no es un negativo confirmado salvo decisión explícita; los huecos entre ataques tampoco lo son.

Salida: instantánea de fuentes y reporte RGB. Estado: `visual_annotation_complete=true`; entrenamiento pendiente.

## 3. Inventario y verificación de poses

- Localizar `pose.jsonl`, `tracking.jsonl`, metadatos de extracción, resolución y FPS. Verificar hashes y compatibilidad con el video y el dominio temporal original.
- Reutilizar cachés verificadas; no repetir detección y pose solo para generar imágenes. Si falta procedencia, auditarla antes de reutilizar.
- Inventariar las acciones con auditorías anteriores, referencias parciales y ausencia de referencias. Auditoría existente no equivale a pose aprobada.
- Validar límites, filas duplicadas para `(frame_index, fighter_id)` y correspondencia entre referencia, cuadro, ranura e ID de track.

Salida: inventario por acción. Si cambian fuentes o anotaciones, invalidar los derivados afectados y regenerarlos; no mezclar revisiones silenciosamente.

## 4. Auditoría visual de tracking e identidad

Generar hojas de cuadros consecutivos con cajas, esqueleto, ranura y `track_id`, usando la geometría y resolución originales. Inspeccionar todos los cuadros de cada acción y sus bordes; ampliar ante corte, oclusión o cambio de identidad. Auditar también el contexto que posteriormente usará v4.

La identidad física del atleta gobierna el mapa. La ranura 1/2 y el `track_id` pueden cambiar o seguir a otra persona. No aplicar una lista global de IDs para toda la pelea o entre planos.

Registrar por cuadro o tramo explícito: atleta, ranura, track, fuente, evidencia y decisión. Si el tracker sigue al árbitro o público, descartar esa referencia y continuar con el atleta que sí pueda verificarse. Si ambos tracks siguen al mismo atleta, no fabricar una pareja de poses. Conservar la acción visual aunque su pose no sirva.

Estados mínimos: identidad verificada, ausente, persona incorrecta, intercambio de ranuras, duplicación de persona y no resoluble. Los tramos dudosos quedan sin supervisión por pose. Corregir un mapa de identidad requiere evidencia, no continuidad asumida por ID.

## 5. Vinculación exacta por acción y cuadro

Guardar en un archivo de vínculos: `action_id`, atacante físico, rango inclusivo, FPS, hashes y referencias de ambos atletas por cuadro. Cada referencia incluye ruta, fila de JSONL empezando en 1, `frame_index`, `fighter_id`, `track_id` y estado del extractor.

Reabrir cada referencia y comprobar sus campos. Validar que la fila 1-based cuente las líneas físicas del archivo, incluidas líneas vacías si las hubiera. La ranura del atacante solo es estable si se verificó durante todo el evento; los cambios deben conservarse cuadro por cuadro.

Separar identidad completa del atacante, identidad completa de la pareja, disponibilidad de pose y calidad de articulaciones. `pose_valid=true` es salida del extractor, no aprobación visual. Evitar mantener dos archivos de vínculos contradictorios como fuentes igualmente válidas: publicar versión vigente y procedencia de las correcciones.

## 6. Auditoría geométrica automática

Aplicar los controles a las articulaciones cuya identidad esté verificada. Registrar motivos de rechazo y denominadores; no sumar incidencias de articulaciones como si fueran acciones distintas.

| Control | Configuración inicial aplicada en R1 | Interpretación |
|---|---|---|
| Confianza | >= 0,50 y <= 1 | Filtra puntos débiles del extractor |
| Datos | Coordenadas/confianza finitas; 17 articulaciones declaradas | Rechaza valores ausentes o inválidos |
| Imagen | Dentro de ancho/alto reales | Usar resolución del manifiesto, no una constante de otro video |
| Caja | Caja válida; margen de 15 % de su altura | Control aproximado de pertenencia corporal |
| Segmentos | Longitud <= 65 % de altura de caja | Señala geometría extrema; no garantiza anatomía correcta |
| Tiempo | Salto <= 30 % de altura entre cuadros consecutivos del mismo track | No conectar cortes, pérdidas o identidades diferentes |

Estos umbrales son heurísticas conservadoras, sin calibración demostrada. Revisar sus falsos rechazos sobre ataques rápidos y cambios de perspectiva antes de ajustarlos. Geometría plausible puede pertenecer a la persona incorrecta: la auditoría de identidad es obligatoria.

Salida: reporte geométrico por acción/cuadro/articulación y artefacto derivado con procedencia. Mantener pendiente la aprobación visual de articulaciones.

## 7. Máscaras y coordenadas

| Campo | Significado |
|---|---|
| `point_mask` | Articulación retenida tras identidad y geometría |
| `frame_mask` | Disponibilidad de pose del atleta en ese cuadro; documentar la regla exacta |
| `velocity_mask` | Punto válido en ambos tiempos, continuidad temporal e identidad/track compatibles |
| `target_mask` | Supervisión de etiqueta permitida; `ambiguous` siempre excluido |
| `training_mask` | Ejemplo finalmente aprobado tras todos los controles |

En el NPZ piloto R1, `frame_mask` significa **al menos una articulación retenida**, no cuerpo suficiente para normalización. `target_mask` solo distingue etiqueta no ambigua; no autoriza entrenamiento. `training_mask` permanece falso para todas las acciones.

Guardar coordenadas inválidas y confianza a cero, con máscara falsa. No interpolar ni inventar articulaciones. Documentar unidades, orden de articulaciones, ejes, padding y orden atacante/rival. Mantener máscaras separadas para cada atleta y para objetivos simultáneos; no convertir al defensor en negativo automático.

La cobertura del atacante se calcula sobre todos los cuadros del evento por 17 articulaciones. El umbral inicial >= 65 % solo selecciona candidatos a revisión visual. Informar por separado cobertura de rival, articulaciones necesarias para la técnica y contexto temporal; un promedio alto no garantiza que la muñeca o tobillo de interés sea visible.

## 8. Validación visual y refinamiento

1. Superponer las articulaciones retenidas sobre el RGB original: atacante verde, rival azul, con leyenda. Mostrar exclusiones e identidad dudosa de forma explícita.
2. Revisar todas las acciones destinadas a entrenamiento, todos sus cuadros y el contexto temporal. El PDF de seis muestras por acción ayuda a inspeccionar, pero no sustituye esta revisión exhaustiva.
3. Revisar especialmente golpes simultáneos, oclusiones, miembros mezclados, cortes, cruces de identidad, patadas y clinch. Corregir referencias y máscaras con evidencia; si el punto no es verificable, excluirlo.
4. Regenerar derivados tras cambios y registrar qué acciones/cuadros recibieron aprobación visual. No marcar aprobación humana por ejecutar un script.

Si la pose fuente es irrecuperable, conservar el evento RGB y excluir la supervisión afectada. Una reextracción o reparación de pose debe quedar en una fuente nueva con hash y auditoría propios.

## 9. Adaptador temporal para v4 y validación de corpus

El constructor y el cargador v4 ya admiten fuentes de anotación directa. Volkanovski–Holloway I documenta la ruta piloto y definitiva. Cada nueva fuente requiere revisar su contrato, la evidencia y el alcance de clases antes de declararla apta.

- Verificar en código los requisitos reales del modelo: articulaciones, normalización, origen/escala corporal, pasos temporales, contexto, FPS, orden de atletas y objetivos.
- Auditar los cuadros de contexto antes de incorporarlos. El NPZ piloto contiene solo cuadros de las acciones y no puede alimentar v4 directamente.
- Respetar máscaras al normalizar, calcular velocidades y pérdida. Un cuadro sin origen/escala fiable no debe producir características válidas por relleno.
- Comprobar identidad antes y después de remuestreo; detener velocidades en cortes y pérdidas. Excluir ambiguos y regiones sin etiqueta.
- Probar carga de ejemplos, dimensiones, finitud, padding, referencias, objetivos simultáneos, clases raras y exclusiones. Separar train/validación/test por pelea para evitar fuga.
- Publicar cuántas acciones quedan aprobadas y cuántas se excluyen por clase, con motivos. `training_ready=true` requiere validación visual y pruebas reales del adaptador, no solo cobertura geométrica.

Este plan no incluye ejecutar entrenamiento. La autorización para entrenar se gestiona como tarea posterior.

## 10. Entregables y criterios de cierre

Por round: vínculos vigentes, mapas de identidad y exclusiones, reporte geométrico JSON/Markdown, máscaras con especificación de ejes/unidades, validaciones reproducibles y estado por fase. Cuando el usuario solicite PDF, incluir resumen y cada acción por clase, atleta, frames, cobertura y estado; señalar si las imágenes son muestras.

Verificar que el PDF corresponda a la revisión vigente, se renderice correctamente y no presente candidatos como aprobados. Conservar el JSON de etiquetas y las poses originales intactos. Actualizar el archivo de contexto y el punto de continuación.

| Estado | Condición |
|---|---|
| RGB completo | Todas las hojas realmente inspeccionadas y etiquetas validadas |
| Identidad auditada | Todas las acciones tienen decisión, incluso exclusión |
| Geometría automática | Filtros y máscaras generados y comprobados |
| Articulaciones validadas | Evidencia visual y aprobación registradas por alcance |
| Corpus v4 validado | Adaptador probado con contexto auditado y exclusiones |
| Listo para entrenamiento | Todas las condiciones anteriores para el subconjunto aprobado |

## 12. Retención y limpieza al cerrar un round

Después de cerrar la autoanotación y completar la auditoría/refinamiento del round, purgar los derivados visuales y temporales para evitar que el proyecto acumule gigabytes de renders. La limpieza debe ocurrir solo después de verificar que los informes finales y los artefactos canónicos estén guardados.

Eliminar: hojas RGB renderizadas, overlays, máscaras visuales renderizadas, crops, mosaicos/contact sheets, imágenes de revisión a resolución completa, PDFs de inspección que ya se entregaron, scratch de validación/corpus no publicable, cachés temporales y respaldos `.pre_*` obsoletos. Eliminar manifiestos de render que solo inventaríen esas imágenes.

Conservar: video original y su hash; JSON canónico de acciones; manifiesto compacto de frames/hojas; `pose.jsonl`, `tracking.jsonl` y metadatos originales; decisiones de identidad y exclusiones vigentes; NPZ final de máscaras; reportes geométrico y v4; registros JSON/Markdown de revisión final; reporte de conteos/entrega; y un `roundN_cleanup_YYYYMMDD.json` con fecha, alcance, conteos/bytes purgados y hashes de fuentes retenidas. No borrar fuentes, etiquetas, ni resultados finales validados.

Las rutas `evidence` del JSON de acciones pueden señalar hojas JPG purgadas. Se mantienen como referencias históricas para no reescribir etiquetas ni IDs. El video fuente y el manifiesto permiten regenerar la evidencia si se reabre el round; antes de ejecutar una herramienta que exija los JPG, volver a generarlos en una carpeta nueva y verificar hash/cobertura. No declarar que la evidencia está físicamente disponible después de purgarla.

En el piloto Volkanovski–Holloway II R1 se aplicó esta regla el 16-11-2026: se eliminaron 2.708 imágenes, 8 respaldos previos, el scratch de cargador y el inventario de overlays; no había PDF de esa pelea. Se conservaron la anotación, el manifiesto RGB, tracking/pose, máscaras y auditorías finales. Registro: `output/annotation_audits/volkanovski_holloway_ii/round1_cleanup_20261116.json`.

## 11. Referencia real del piloto R1

Volkanovski-Holloway I, UFC 245, round 1: 562 hojas, 8.991 cuadros, 155 registros (142 positivos y 13 ambiguos). Auditoría automática: 107 candidatos con cobertura del atacante >= 65 %. Ninguna acción tiene aprobación final de entrenamiento en el NPZ piloto.

Artefactos de referencia:

- `scripts/annotation/build_round1_geometry_masks.py`: generación de filtros/máscaras del piloto; contiene resolución y exclusiones específicas de R1. Generalizar esos valores antes de reutilizar en otros rounds.
- `output/annotation_audits/volkanovski_holloway_i/round1_geometry_masks/`: NPZ, reporte y especificación actual.
- `scripts/annotation/pdf_round1_geometry.py`: catálogo de seis muestras por acción.
- `output/pdf/volkanovski_holloway_i_round1_poses_mascaras.pdf`: 157 páginas; revisión de resultados, sin certificación de entrenamiento.

No extrapolar el refinamiento de R1 a los rounds 2-5: su revisión RGB y la existencia de poses no demuestran que ya tengan esta auditoría.

Plan de entrada: [Plan de autoanotación directa](PLAN-ANOTACION-DIRECTA-FIGHTS-REMAINING-MIXED.md).

## 13. Comandos de operación y estados de salida

Ejecutar desde la raíz del repositorio con el entorno `strikevision_ML` activo. Los siguientes comandos de auditoría usan como ejemplo Volkanovski–Holloway II R2. Los selectores actuales `--fight i` y `--fight ii` resuelven exclusivamente esas dos peleas. Para una nueva pelea, adaptar primero la resolución de rutas al MP4, Round, manifiesto, anotación y destino correctos. Evitar el selector predeterminado durante la operación.

1. **Preparar o reutilizar pose y tracking.** Usar `python scripts/ml/run_pose_pipeline.py --config configs/app/pose_pipeline_direct_actions.yaml --video "<ruta al MP4>" --device auto --reuse`. Revisar el dispositivo efectivo y los tiempos en `run_metadata.json`.
2. **Crear inventario y evidencia de identidad.** Usar `python scripts/annotation/prepare_round2_refinement.py --fight ii --round 2`. La preparación valida las fuentes y requiere los JPG del manifiesto. En una reanudación, conservar las decisiones auditadas y verificar qué archivos faltan antes de regenerar evidencia.
3. **Persistir decisiones visuales.** Usar `python scripts/annotation/save_refinement_identity_spans.py --fight ii --round 2 --replace-unresolved "<inicio>:<fin>:<Holloway>:<Volkanovski>"`. Cada argumento representa un tramo inclusivo realmente inspeccionado, con ranura `1`/`2` o estado `absent`, `wrong_person`, `duplicate` o `unresolved`. El orden de atletas de este helper es específico del piloto. `--replace-reviewed` se reserva para corregir decisiones con evidencia revisada de nuevo.
4. **Regenerar y revisar máscaras.** Usar `python scripts/annotation/build_round2_refinement_masks.py --fight ii --round 2` y `python scripts/annotation/render_refinement_masks.py --fight ii 2`. El NPZ separa `identity_verified_mask` de `point_mask`: una identidad sin confirmar deja su ranura enmascarada, aunque haya una pose del otro atleta. Trabajar con el render asociado al hash vigente de la máscara y guardar las exclusiones de articulaciones con su evidencia.
5. **Ejecutar la validación técnica.** Usar `python scripts/annotation/validate_refinement_v4.py 2 --fight ii`. Leer `v4_validation.json` y comprobar el hash contra las decisiones y máscaras finales. `model_smoke_pass` cuenta ventanas que pasan el extractor y el modelo en esta prueba. Los resultados `identity_unresolved` incluyen ventanas con identidad insuficiente para el criterio estricto de vínculo completo, incluso cuando la auditoría examinó todos sus cuadros. El número de ventanas de ese estado es distinto del número de decisiones de cuadro marcadas `unresolved`.
6. **Probar contexto parcial con máscaras.** Si la revisión visual está completa, pero algunos cuadros de contexto carecen de una identidad verificada, ejecutar `python scripts/annotation/validate_refinement_v4.py 2 --fight ii --allow-partial-identity`. El informe separado `v4_validation_masked_context.json` mantiene en cero las ranuras no verificadas, ejecuta la ruta temporal del cargador y separa las acciones sin pose verificada del atacante durante el golpe. Este pase técnico no confirma identidad, no convierte esas acciones en ejemplos aprobados y no activa `training_mask`.
7. **Validar un piloto de corpus cuando el usuario lo pida.** Consultar la fuente directa existente en `configs/models/action_recognition_v4.yaml` y las entradas de entrenamiento en `configs/models/action_training_v4.yaml`. Preparar una configuración con fuentes auditadas y destino independiente antes de ejecutar `scripts/ml/run_action_recognition.py prepare`. Pasar el cargador real sobre ese destino. Comparar conteos por clase, solapamientos de pares, máscaras, dimensiones y particiones por pelea. Registrar admisión y exclusión por acción. La publicación del corpus oficial requiere su propia autorización.

En el reporte mantener separados el cierre RGB, la cobertura de identidad, la revisión visual de articulaciones, el pase técnico de v4, la carga de un corpus y la aprobación de entrenamiento. Aplicar la limpieza de la sección 12 al cerrar la autoanotación y el refinamiento del round y conservar los artefactos que respaldan cada estado.

Entrada para agentes: [Prompt para ejecutar el flujo de StrikeVision](PROMPT-AGENTE-STRIKEVISION.md).
