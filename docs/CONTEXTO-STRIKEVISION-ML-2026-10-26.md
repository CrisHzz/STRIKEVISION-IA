# Contexto de StrikeVision ML

Fecha del estado: 27 de octubre de 2026.

Este documento sirve para continuar el trabajo en otra conversación sin perder
las decisiones, resultados y restricciones importantes. La fuente detallada del
reconocimiento de acciones sigue siendo `docs/PLAN-ACTION-RECOGNITION.md`.

Para delegar el flujo de un round, usar el [prompt operativo del agente](PROMPT-AGENTE-STRIKEVISION.md). Ahí están las lecturas obligatorias y los pasos de ejecución. Las entradas fechadas de este contexto son históricas. Para reanudar, usar la entrada más reciente del round y contrastarla con los artefactos persistidos.

## Instrucciones del usuario que se deben respetar

- El entorno Conda de trabajo es `strikevision_ML` y no debe borrarse.
- El usuario ejecuta manualmente todos los entrenamientos largos. El agente puede
  preparar código, configuraciones, datos, diagnósticos e inferencias cortas, pero
  no debe iniciar entrenamientos sin una orden explícita.
- Consultar antes de cambiar categorías, corregir anotaciones humanas en volumen,
  adoptar otra arquitectura principal o tomar una decisión destructiva.
- No sobrescribir anotaciones originales ni resultados históricos.
- El video del proyecto se considera de 30 FPS. Cinco minutos son 9.000 frames.
- `ambiguous` no es una clase que deba predecir el modelo. Significa que no fue
  posible decidir la acción, hubo problemas de pose/tracking o la escena no fue
  suficientemente clara.
- Durante una sesión de anotación autorizada, continuar hasta completar el bloque
  acordado o hasta que el usuario indique que se debe parar. No interrumpir por
  iniciativa propia para presentar avances parciales, pedir confirmaciones que no
  sean necesarias o cambiar de método. Una imposibilidad técnica real sí se debe
  informar con precisión, sin declarar como terminadas anotaciones no revisadas.

## Objetivo del proyecto

Procesar un round de UFC para:

1. Detectar y seguir a los dos peleadores.
2. Mantener ID 1 rojo e ID 2 morado.
3. Estimar la pose de cada peleador.
4. Detectar momentos globales `strike`/`no_strike`.
5. Atribuir una técnica a cada peleador:
   `punch_head`, `punch_body`, `kick_leg`, `kick_body`, `kick_head` u
   `other_strike`.
6. Mostrar los eventos de manera clara, corta y cercana al momento real, con una
   presentación tipo videojuego.

Se detectan intentos/momentos de striking. Un golpe fallado o bloqueado puede
contar como strike; no se está estimando si conectó limpiamente.

## Arquitectura que existe

La cadena visual actual combina componentes independientes:

- Detección de personas: YOLO11n-seg.
- Tracking: ByteTrack más unión de fragmentos.
- Pose: MediaPipe Pose sobre los dos peleadores elegidos.
- Strike/no-strike global: X3D-S congelado más cabeza `head-v1`.
- Técnica por peleador: TCN sobre secuencias de pose del atacante y rival.

McBytePlusPlus fue estudiado y descartado. La carpeta
`experiments/McBytePlusPlus` se eliminó. No participa en las aplicaciones ni en
inferencia. El entorno `strikevision_ML` se conservó.

## Estado de strike/no-strike

El candidato binario de referencia es:

```text
outputs/strike-detection/head-v1
```

- Umbral fijo de validación: 0,33.
- F1 de `strike` en el test reservado: 0,606.
- Trabaja con ventanas de 24 frames y salto de 12 frames.
- Su salida describe la escena global; por sí sola no identifica cuál peleador
  lanzó el ataque ni cuenta golpes individuales.

Aplicaciones:

```powershell
conda activate strikevision_ML

# Strike/no-strike sin pose
python -s scripts/ml/run_strike_inference_app.py

# YOLO + tracking unido + pose + strike/no-strike
python -s scripts/ml/run_pose_strike_inference_app.py
```

El límite de ambas aplicaciones se adaptó a 9.000 frames y se añadieron atajos
de 30 s, 1 min, 1:30 min, 2 min, 2:30 min y 3 min. La salida conserva 30 FPS.

## Anotación de técnicas

Aplicación:

```powershell
conda activate strikevision_ML
python -s scripts/annotation/run_action_annotator.py
```

Si el puerto 7864 está ocupado, el launcher busca automáticamente el siguiente
puerto libre.

El anotador carga únicamente fragmentos previamente marcados como `strike`; no
obliga a recorrer de nuevo todo el round. Permite registrar varias acciones y
ambos peleadores dentro del mismo fragmento. Los rangos de cada acción se
guardan por separado.

Regla de identidad:

- ID 1 = tracking rojo.
- ID 2 = tracking morado.
- Si el tracking no permite determinar al atacante, usar `unknown`.

Atajos de numpad:

| Tecla | Etiqueta |
|---:|---|
| 7 | `punch_head` |
| 9 | `punch_body` |
| 4 | `kick_leg` |
| 5 | `kick_body` |
| 6 | `kick_head` |
| 1 | `other_strike` |
| 3 | `ambiguous` |
| 0 | Terminar fragmento |

También existe el botón para corregir como `no_strike` una detección binaria
previa errónea.

Reglas de etiquetado relevantes:

- Cada fragmento debe reproducirse y analizarse durante todo su intervalo de
  tiempo. La miniatura, el primer frame o un único instante no representan el
  fragmento completo. En un clip de dos segundos, la acción puede comenzar o
  culminar cerca de 0,5 s, 1,5 s o al final del clip.
- Recorrer el clip completo al menos una vez a velocidad normal y hacer una
  segunda pasada con pausa, barra temporal o avance cuadro a cuadro alrededor de
  cada movimiento candidato. No terminar el fragmento hasta revisar también los
  últimos frames.
- La técnica se decide por la trayectoria finalmente ejecutada.
- Una finta de low kick que termina en patada alta es `kick_head`.
- Si un puño apuntaba a la cabeza pero el ajuste final del atacante cambia la
  trayectoria al cuerpo, se usa `punch_body`.
- Si la trayectoria permanece hacia la cabeza y el rival se mueve, sigue siendo
  `punch_head`, salvo que la imagen no permita decidirlo.
- `punch_head` se debe anotar con un criterio inclusivo pero basado en evidencia:
  basta un intento real dirigido a la cabeza, aunque falle, sea bloqueado, roce o
  termine corto. No se exige impacto limpio. Debe existir una fase ofensiva
  reconocible —salida/aceleración del brazo, trayectoria hacia la cabeza y
  extensión o culminación coherente— y no solamente guardia, mano extendida,
  tanteo, finta incompleta, contacto de clinch o preparación.
- No volver excesivamente conservadora la selección de `punch_head`. Los jabs,
  rectos, cross, hooks y uppercuts rápidos cuentan cuando su trayectoria ofensiva
  se puede sostener al revisar el movimiento completo, incluso si un frame aislado
  no muestra la extensión máxima. A la vez, el volumen esperado nunca reemplaza
  la evidencia visual: no se debe forzar una cuota por round.
- Clinch, rodillazos, codazos o acciones fuera de las cinco categorías principales
  pueden ir a `other_strike` cuando sean visibles.
- Usar `ambiguous` por oclusión, identidad dudosa o pose/tracking insuficiente;
  no usarlo como equivalente general de `no_strike`.
- Para combinaciones, registrar cada acción visible por separado, incluso si hay
  acciones simultáneas de los dos peleadores.
- En intercambios simultáneos, evaluar por separado al ID 1 y al ID 2. Una acción
  clara de un peleador no permite ignorar la del otro; pueden existir dos o más
  registros superpuestos dentro del mismo fragmento.
- El rango temporal de cada acción debe abarcar su ejecución observable, sin
  convertir todo el fragmento en una sola acción ni recortar solamente el frame
  de impacto. En combinaciones, separar golpes distintos cuando visualmente se
  distingan sus ciclos ofensivos.
- Antes de atribuir una acción, comprobar que la caja y el esqueleto pertenecen al
  peleador correcto durante el rango elegido. Si la pose salta al rival, árbitro,
  público u otra persona, no usar esos frames como evidencia del atacante.
- Si la acción es visible en el video pero el esqueleto correcto no queda capturado
  de forma utilizable, emplear `ambiguous` o `unknown` según corresponda a la
  incertidumbre de técnica o identidad. No asignar una técnica segura al esqueleto
  equivocado.
- Marcar `no_strike` solamente después de revisar el fragmento completo y confirmar
  que no existe ningún intento ofensivo registrable de ninguno de los dos
  peleadores.

### Protocolo operativo consolidado para Gradio

Este protocolo es obligatorio para las próximas sesiones y sustituye la práctica
de decidir a partir de una portada o de muestras aisladas:

1. Confirmar pelea, round, número total de momentos y fragmento actual antes de
   iniciar el bloque.
2. Reproducir el fragmento completo de principio a fin. Observar a los dos
   peleadores, no solamente al que inicia el intercambio.
3. Hacer una segunda pasada temporal. Detenerse alrededor de cada cambio brusco de
   hombros, cadera, brazo o pierna y revisar la preparación, trayectoria y
   culminación de la acción.
4. Elaborar mentalmente una lista de acciones candidatas por peleador y en orden
   temporal. Incluir simultáneas, respuestas y combinaciones; no contar dos veces
   el mismo ciclo ofensivo.
5. Verificar durante cada candidata la continuidad de ID, caja y esqueleto. La
   identidad visual del peleador prevalece sobre una pose que se haya enganchado a
   la persona equivocada.
6. Elegir la clase por la trayectoria ejecutada y el objetivo aparente. Para
   `punch_head`, aplicar el criterio inclusivo acordado: intento real dirigido a la
   cabeza, sin exigir conexión, pero descartando guardia, fintas incompletas y
   movimientos preparatorios.
7. Ajustar inicio y fin de cada acción dentro del fragmento. Registrar cada ataque
   visible por separado y permitir rangos solapados cuando ambos peleadores atacan
   al mismo tiempo.
8. Usar `ambiguous` si la revisión completa no resuelve la técnica, la identidad o
   la validez de la pose. Usar `unknown` cuando la técnica sea identificable pero
   no se pueda atribuir con seguridad a un ID.
9. Solo después de revisar todo el intervalo, terminar el fragmento o corregirlo
   como `no_strike`. Comprobar que el contador de terminados avanzó exactamente una
   unidad y que se conservaron todas las acciones añadidas.
10. Continuar con el siguiente fragmento sin cerrar el anotador, cambiar de flujo
    ni detener la sesión hasta completar el bloque indicado por el usuario o
    recibir una orden explícita de parar.

### Control de calidad durante y después de cada bloque

- Trabajar en bloques numerados con meta explícita, por ejemplo, fragmentos 1–40
  o hasta 81/81. El contador de Gradio es la fuente de verdad del progreso.
- Hacer una revisión rápida de consistencia después de cada 10–20 fragmentos sin
  abandonar la sesión: buscar omisiones, duplicados, rangos demasiado largos,
  identidades intercambiadas y uso indebido de `no_strike` o `ambiguous`.
- Al completar un round, revisar una muestra estratificada de todas las clases y
  dar prioridad a `punch_head`, simultáneas, acciones muy rápidas y casos con pose
  inestable. Si el usuario solicita una auditoría total de una clase, revisar todos
  sus ejemplos recorriendo nuevamente cada clip completo.
- Reportar al final los conteos por clase, por ID, `ambiguous`, `unknown` y
  correcciones `no_strike`. Separar claramente acciones de fragmentos: un
  fragmento puede contener cero, una o varias acciones.
- No inferir calidad por el volumen. Un round activo puede producir muchas
  acciones y uno táctico menos; el criterio visual debe mantenerse constante.
- No crear fragmentaciones, hojas de contacto, PDFs u otros artefactos auxiliares
  durante la anotación salvo petición expresa. Usar el reproductor y los controles
  temporales del anotador como flujo principal.
- No afirmar que un round está completo ni entregar conteos finales si el contador
  no alcanzó la meta o si quedaron fragmentos sin revisar en toda su duración.

### Referencia de calibración acordada para `punch_head`

La revisión manual del round 2 de Zhang Weili vs Joanna Jedrzejczyk sirvió para
ajustar el criterio. Una primera lectura demasiado permisiva produjo 83
`punch_head`; una corrección excesivamente conservadora lo redujo a 26. La
revisión intermedia aceptada dejó 48 ejemplos después de volver a mirar la
trayectoria completa de los puños.

Este resultado define el tipo de equilibrio buscado, no una cifra objetivo para
otros rounds. Se deben conservar ataques reales a la cabeza aunque fallen o sean
bloqueados, y retirar guardias, tanteos, fintas sin culminación, preparaciones y
movimientos cuya trayectoria no sustente un ataque. Nunca se debe subir o bajar un
conteo para aproximarlo artificialmente a 48.

## Dataset de acciones disponible

Snapshot del corpus V2 generado el 22 de octubre:

- 34 rounds con anotación de técnicas terminada.
- 8 peleas.
- 1.777 muestras positivas.
- 32.190 muestras `no_strike` confirmadas.
- 837 registros `ambiguous` excluidos del entrenamiento.
- 25 acciones con atacante desconocido excluidas.
- 1.751/1.777 acciones con supervisión completa.
- 26 acciones con supervisión parcial por ambigüedad/solapamiento.

Conteos humanos por etiqueta:

| Etiqueta | Cantidad |
|---|---:|
| `punch_head` | 1.155 |
| `kick_leg` | 265 |
| `punch_body` | 158 |
| `kick_body` | 123 |
| `kick_head` | 90 |
| `other_strike` | 11 |
| `ambiguous` | 837 |

El desequilibrio es severo. `punch_head` domina y las clases corporales y
`kick_head` tienen pocos ejemplos. `other_strike` es demasiado heterogénea y
escasa para esperar buen rendimiento por ahora.

Archivos derivados:

```text
data/processed/datasets/action_recognition_v2/report.json
data/processed/datasets/action_recognition_v2/samples.jsonl
data/processed/datasets/action_recognition_v2/audit_records.jsonl
```

Existen 56 rounds con anotación binaria y 34 con anotación de técnicas, por lo
que quedan 22 pendientes. Los grupos útiles pendientes incluyen:

- Joanna Jedrzejczyk vs Jessica Andrade: 5 rounds, `low_kicks_women`.
- Zhang Weili vs Joanna Jedrzejczyk: 5 rounds, `aggressive_women`.
- Amanda Nunes vs Valentina Shevchenko 2: 5 rounds, `passive_women`.
- Rafael Fiziev vs Bobby Green: 3 rounds, `low_kicks_men`.
- Sean O'Malley vs Aiemann Zahabi: 2 rounds, `low_kicks_men`.
- Dos archivos aislados pendientes de revisar por nombre/duplicación:
  `topuria_gaethje_round2` y Yan–Sandhagen R2.

## Torneo de reconocimiento de técnicas

Se probaron regresión logística, Extra Trees, TCN, ST-GCN compacto y X3D-S con
cabeza lineal, usando folds separados por pelea.

Resultado inicial del torneo:

- X3D-S: macro-F1 principal 0,567, pero excluyó cerca del 20 % de los clips al
  no conseguir recortes completos del atacante.
- TCN: macro-F1 principal bruto 0,487.
- En exactamente los clips que X3D pudo procesar, TCN obtuvo 0,718 frente a
  0,567 de X3D.

Por cobertura, coste y comparación equivalente, TCN fue seleccionado como
familia principal. Los valores son de desarrollo, no acreditan producción.

La sintonización TCN de fold 0 produjo históricamente 0,575 de macro-F1 bajo la
política V1 de máscaras parciales. Ese valor no se debe comparar directamente
con los experimentos V2 de supervisión completa.

Candidato histórico usado en Gradio:

```text
outputs/action-recognition/tcn-optuna-fold0/trials/trial-018
```

## Reparación de inferencia y HUD

La primera versión de Gradio generaba etiquetas con retraso visual, eventos de
varios segundos, varias técnicas superpuestas para un mismo ID y exceso de
`punch_head`/`other_strike`.

La inferencia fue reparada para:

- Anclar la decisión al centro de la ventana, no a su final.
- Limitar los eventos visuales a aproximadamente 0,9 s.
- Exigir probabilidad mínima 0,50 y cobertura de pose mínima 0,65.
- Mostrar una sola técnica principal por peleador en cada instante.
- Evitar superposiciones de técnicas diferentes para el mismo ID.
- Mostrar tarjetas cerca de la caja del peleador, ID 1 rojo/ID 2 morado.
- Guardar candidaturas crudas y una línea temporal de diagnóstico en
  `action_timeline.csv`.

En los primeros 900 frames (30 s) de:

```text
tests/videos_tests/DuPlessisvsUsman _UFCOklahomaCityCUTTED.mp4
```

el TCN V1 reparado produjo 18 eventos cortos, con duración máxima aproximada de
0,83 s. La lectura visual mejoró claramente, pero todavía se pierden algunos
jabs/rectos/cross y persisten confusiones entre puños y patadas.

Probador de acciones:

```powershell
conda activate strikevision_ML
python -s scripts/ml/run_action_inference_app.py
```

El selector de Gradio muestra candidatos históricos y el candidato
`TCN etiquetas V2` para comparación manual.

## Experimentos V2 y conclusiones

### TCN jerárquico con puerta acción/no-acción

Se creó una variante con puerta explícita acción/no-acción, atención temporal y
clasificación posterior de técnica. Se ejecutaron cinco ensayos solamente en
fold 0.

- Score original de Optuna: 0,340; mezclaba métricas separadas.
- Macro-F1 real de técnicas después de la puerta recalibrada: 0,251.
- TCN V1 sobre exactamente las mismas etiquetas V2: 0,317 con umbrales guardados
  y 0,328 con umbrales recalibrados.
- En 30 s del video de prueba produjo 42 eventos frente a 18 del V1, con exceso
  de `punch_head`.

Decisión: variante jerárquica rechazada. No ejecutar folds 1 y 2. La selección
de futuros modelos jerárquicos ya fue corregida para usar el F1 final posterior
a la puerta.

Artefactos:

```text
outputs/action-recognition-v2/hierarchical_tcn-optuna-fold0_v2
```

### TCN tradicional entrenado con etiquetas V2 completas

Se reutilizó la arquitectura TCN y los mejores hiperparámetros V1, cambiando
solamente la política de supervisión:

```text
outputs/action-recognition-v2/tcn-labels-v2-fold0
```

Resultados:

| Clase | Precision | Recall | F1 |
|---|---:|---:|---:|
| `punch_head` | 0,44 | 0,60 | 0,51 |
| `punch_body` | 0,12 | 0,45 | 0,19 |
| `kick_leg` | 0,31 | 0,22 | 0,26 |
| `kick_body` | 0,44 | 0,41 | 0,42 |
| `kick_head` | 0,44 | 0,19 | 0,27 |
| `other_strike` | 0,00 | 0,00 | 0,00 |

- Macro-F1 principal: 0,331.
- TCN V1 recalibrado sobre las mismas etiquetas: 0,328.
- Diferencia: +0,003, insuficiente para reemplazar el modelo vigente.
- En 900 frames produjo 22 eventos: 20 `punch_head` y 2 `kick_leg`.
- Recuperó algunos jabs claros, pero añadió un falso positivo, dividió una
  secuencia prolongada y confundió un puño con `kick_leg`.

Decisión: conservarlo como candidato A/B en Gradio, sin promoverlo todavía.

Vista previa guardada:

```text
outputs/action-recognition/gradio/31b65d4eae164a4b9183c4e2bb110162/action_preview.mp4
```

## Qué funciona y qué no está resuelto

Funciona:

- Carga de rounds y selección de prefijo temporal hasta 9.000 frames.
- Detección de peleadores, tracking unido y pose.
- Strike/no-strike global con resultado visual útil.
- Anotación de múltiples técnicas y atacantes por fragmento.
- Modelo TCN de técnicas ejecutable en Gradio.
- HUD más corto y legible, sin múltiples etiquetas simultáneas ilegibles para
  el mismo ID.
- Exportación de JSON, probabilidades, eventos y CSV temporal.

Pendiente:

- Mejorar precisión y recall de clases minoritarias.
- Reducir falsos `punch_head` durante fintas, guardia y preparación.
- Recuperar jabs, rectos y cross rápidos sin saturar la salida.
- Corregir confusiones puño/patada.
- Evitar división o unión incorrecta de combinaciones.
- Evaluar atribución correcta al ID y fallos por árbitro/oclusiones.
- Medir falsos eventos por minuto, desfase temporal y rendimiento por pelea,
  sexo y estilo.
- Entrenar un modelo final congelado y evaluarlo sobre peleas completamente
  independientes antes de hablar de producción.

## Plan de desarrollo fortalecido

No repetir el torneo ni entrenar inmediatamente. Primero se debe aumentar y
auditar el corpus con el protocolo temporal consolidado. Cada etapa tiene una
condición de salida para evitar entrenar con anotaciones incompletas o aplicar
criterios distintos entre rounds.

### Etapa 1: cerrar la prueba de anotación actual

1. Completar los cinco rounds de Zhang vs Joanna con Gradio, respetando los
   bloques que indique el usuario y sin saltar fragmentos.
2. Reproducir completos todos los fragmentos, registrar acciones simultáneas y
   validar caja, pose e identidad antes de terminar cada uno.
3. Al finalizar cada round, exportar el conteo por clase e ID y revisar muestras
   estratificadas. Auditar de forma reforzada `punch_head` con la calibración
   acordada del round 2.
4. Considerar cerrado un round solamente cuando Gradio muestre todos sus momentos
   terminados y no existan fragmentos revisados únicamente por portada.

### Etapa 2: ampliar clases débiles y negativos difíciles

Orden actualizado recomendado:

1. Terminar Zhang vs Joanna, cinco rounds, ya iniciada como prueba de criterio.
2. Joanna vs Andrade, cinco rounds, con prioridad adicional para `kick_leg` y
   ataques al cuerpo.
3. Nunes vs Shevchenko 2, cinco rounds; reservar la pelea completa como test
   independiente y excluirla de entrenamiento y calibración.

Metas orientativas del bloque, nunca cuotas que justifiquen etiquetas dudosas:

- Añadir 80–120 `punch_body`.
- Añadir 80–120 `kick_body`.
- Añadir 80–120 `kick_head`.
- Añadir al menos 100 correcciones `no_strike` difíciles: fintas, amagos,
  cambios de guardia, pasos y entradas sin golpe.
- Conservar `punch_head` reales bajo el criterio acordado, sin inflar la clase
  dominante ni eliminar jabs y rectos válidos para equilibrar artificialmente.

### Etapa 3: auditoría antes del corpus V3

1. Generar un reporte por pelea, round, clase, atacante y duración de los rangos.
2. Buscar duplicados, solapamientos anómalos, rangos que ocupen todo el fragmento,
   IDs intercambiados y fragmentos con muchas acciones o ninguna acción.
3. Auditar una muestra aleatoria y otra dirigida por clase minoritaria, además de
   todos los casos `unknown` y una muestra amplia de `ambiguous`.
4. Comparar distribuciones entre anotadores o sesiones para detectar deriva de
   criterio. Usar la auditoría del round 2 como referencia cualitativa de
   `punch_head`, no como objetivo numérico.
5. Corregir en Gradio los errores confirmados y preservar una copia/versionado de
   las anotaciones previas antes de cualquier transformación masiva.

La etapa termina cuando el usuario apruebe la calidad de las muestras y los
conteos sean reproducibles desde los JSON guardados.

### Etapa 4: construir V3 y entrenar un candidato controlado

1. Congelar el manifiesto del corpus V3 y documentar exclusiones.
2. Mantener Nunes vs Shevchenko 2 completamente fuera del entrenamiento.
3. Entrenar un solo candidato TCN controlado con semillas, configuración y
   umbrales registrados. Los entrenamientos largos los ejecuta el usuario.
4. No lanzar otro Optuna ni un torneo general sin evidencia de que el nuevo corpus
   mejora cobertura y consistencia.

### Etapa 5: evaluación de promoción

- Medir macro-F1 y F1 por clase, pero también cobertura, falsos eventos por
  minuto, desfase temporal, atribución de ID y rendimiento por pelea/estilo.
- Revisar visualmente errores de `punch_head`, clases corporales, patadas y
  acciones simultáneas sobre peleas no usadas en entrenamiento.
- Comparar contra el candidato vigente en exactamente los mismos clips.
- Promover un modelo solo si mejora métricas y calidad visual sin aumentar de
  manera inaceptable falsos positivos o pérdida de acciones rápidas.

## Vía alternativa cuando la interacción de Gradio no permite anotar con fiabilidad

Esta vía se puede usar cuando Gradio carga el round pero el control del video,
el avance cuadro a cuadro o la automatización de los componentes falla. No es
una excusa para omitir la revisión visual: cambia el mecanismo de escritura, no
el criterio de anotación.

### Revisión visual fuera del reproductor

1. Generar hojas ordenadas con **todos los cuadros consecutivos** de cada
   fragmento, conservando en cada cuadro el número absoluto de frame, el número
   de fragmento y la superposición de pose/tracking. En la revisión del round 3
   de Zhang vs Joanna se usaron las hojas `tmp_round3_audit/full_<evento>_<hoja>.jpg`.
2. Revisar cada fragmento completo, desde el primer hasta el último cuadro. Para
   cada intento se debe localizar preparación/inicio, extensión o contacto y
   recuperación. No decidir únicamente con la primera imagen ni con la hoja de
   resumen `event_<n>.jpg`.
3. Revisar a las dos peleadoras en cada secuencia. Si atacan simultáneamente,
   guardar dos filas con rangos solapados y su atacante correspondiente.
4. Cuando el tracker salte al árbitro, al público o intercambie colores, usar la
   identidad visual de las peleadoras para decidir quién atacó. Si ni siquiera
   con los cuadros consecutivos se puede resolver atacante, técnica u objetivo,
   usar `ambiguous`/`unknown`; no inventar una clase.
5. Marcar una corrección `no_strike` sólo después de comprobar el intervalo
   completo y confirmar que no hay ningún intento ofensivo.

### Escritura mediante el mismo backend de Gradio

El anotador de Gradio guarda mediante
`src/ufc_tracker/annotations/actions.py::ActionStore`. Si la UI no permite
registrar de forma estable muchas decisiones, se puede usar directamente esa
clase sobre el JSON de salida separado. No se debe editar el JSON a mano.

Para cada acción, llamar `ActionStore.commit()` con la revisión vigente,
`event_id`, atacante, frames inclusivos y clase. Registrar primero todas las
acciones del fragmento y después cerrarlo con `complete=True`. Para un falso
positivo confirmado, usar `source_correction=True` y `complete=True`. Leer de
nuevo el estado antes de cada commit conserva el control de revisión optimista y
evita clics/operaciones duplicadas.

Controles obligatorios antes de declarar el round terminado:

- trabajar sobre un directorio de salida separado y no sobrescribir las
  anotaciones originales;
- comprobar que cada rango está dentro de los límites del evento;
- comprobar duplicados exactos, acciones simultáneas y correcciones
  `no_strike`;
- comparar `len(completed)` con el número de eventos de `ActionStore.events`;
- recargar el mismo round en Gradio y confirmar el mensaje **Round terminado.
  Todas las anotaciones están guardadas**;
- calcular los conteos desde el JSON persistido, no desde memoria ni desde una
  estimación visual.

### Aplicación en Zhang vs Joanna, round 3

Para completar los fragmentos 50-81 se revisaron hojas de cuadros consecutivos,
se escribieron las decisiones con `ActionStore` y luego se recargó el round en
Gradio. El resultado persistido fue 81/81 fragmentos, 138 acciones y 16
correcciones `no_strike`. El script de sesión fue
`tmp_round3_finish_50_81.py`; debe tratarse como herramienta de auditoría de esa
sesión, no como anotación genérica reutilizable sin volver a mirar los cuadros.

Los conteos reproducibles del round completo quedaron así:

| Clase | Registros |
|---|---:|
| `punch_head` | 96 |
| `kick_body` | 19 |
| `kick_leg` | 12 |
| `ambiguous` | 6 |
| `kick_head` | 2 |
| `other_strike` | 2 |
| `punch_body` | 1 |
| **Total** | **138** |

Desde el fragmento 40 hasta el 81 hay 81 acciones: 56 `punch_head`, 10
`kick_leg`, 9 `kick_body`, 3 `ambiguous`, 2 `other_strike` y 1 `punch_body`.
Además hay siete correcciones `no_strike` en ese tramo; estas correcciones no se
incluyen en el total de acciones.

## Archivos principales

```text
docs/PLAN-ACTION-RECOGNITION.md
docs/STRIKE-GRADIO-TESTER.md
docs/STRIKE-ML-MANUAL.md
configs/models/action_recognition_v1.yaml
configs/models/action_recognition_v2.yaml
configs/models/action_training_v1.yaml
configs/models/action_training_v2.yaml
scripts/annotation/run_action_annotator.py
scripts/ml/run_action_inference_app.py
scripts/ml/run_action_recognition.py
scripts/ml/run_action_tournament.ps1
src/ufc_tracker/action_recognition/
src/ufc_tracker/ui/action_annotation_app.py
src/ufc_tracker/ui/action_inference_app.py
```

## Estado del repositorio

La implementación de action recognition y varios documentos/configuraciones
siguen sin commit y aparecen como archivos nuevos en `git status`. También hay
cambios en `.gitignore` y `src/ufc_tracker/ui/action_annotation_app.py`. Antes de
borrar, resetear o preparar un commit, revisar el diff y preservar anotaciones,
modelos y artefactos que el usuario haya decidido conservar.

## Actualización del 28 de octubre: primera ampliación con mujeres

Se terminaron los cinco rounds de Zhang Weili vs Joanna Jedrzejczyk en
`data/annotations/strike_actions_zhang_joanna_trial`. Todos los fragmentos están
completos y los hashes corresponden a sus fuentes binarias.

La configuración V3 combina esa carpeta con `strike_actions_v1` sin copiar ni
sobrescribir anotaciones. Conserva el test anterior y los folds de desarrollo;
`zhang_joanna_1` entra únicamente al entrenamiento. Esto permite comparar contra
V2 sobre exactamente las mismas 1.149 muestras de validación del fold 0.

El entrenamiento fold 0 crece de 943 a 1.486 positivos y de 2.829 a 4.458
muestras después del muestreo de negativos. Aporte de etiquetas positivas al
entrenamiento: +430 `punch_head`, +62 `kick_body`, +50 `kick_leg`, +6
`kick_head`, +4 `punch_body` y +3 `other_strike`. La ampliación aporta variedad
femenina y `kick_body`, pero aumenta el desequilibrio hacia `punch_head` y casi
no refuerza `punch_body`/`kick_head`.

Archivos V3:

```text
configs/models/action_recognition_v3.yaml
configs/models/action_training_v3.yaml
data/processed/datasets/action_recognition_v3/
```

### Corrección crítica del caché temporal

El 28 de octubre se detectó que `build_pose_feature_cache` agrupaba muestras por
archivo de pose, mientras el entrenamiento temporal asumía que el arreglo seguía
en orden `train + validation`. Esto mezcló ambos subconjuntos en los TCN
anteriores y produjo reportes/comparaciones inválidos. Los valores históricos de
TCN no deben utilizarse para seleccionar un modelo hasta reentrenar V2 y V3 con
el orden corregido. El caché ahora conserva el orden solicitado, existe una
prueba de regresión y el comparador rechaza artefactos creados con el contrato
antiguo.

### Comparación limpia V2 vs V3 después de corregir el caché

Se reentrenaron ambos candidatos desde cero con la misma arquitectura,
hiperparámetros, semilla y las mismas 1.149 muestras de validación:

- V2 limpio: macro-F1 0,3146; macro-AP 0,2332.
- V3 con Zhang–Joanna: macro-F1 0,3452; macro-AP 0,2481.
- Mejora absoluta: +0,0305 macro-F1; mejora relativa aproximada: +9,7 %.

F1 V2 -> V3: `punch_head` 0,55 -> 0,58; `punch_body` 0,23 -> 0,25;
`kick_leg` 0,36 -> 0,35; `kick_body` 0,12 -> 0,16; `kick_head` 0,32 ->
0,38. `other_strike` permanece en 0 por su soporte escaso.

En los primeros 900 frames de Du Plessis–Usman, V2 limpio produjo 24 eventos
y V3 produjo 30. V3 recupera acciones y elimina alguna activación dudosa, pero
también añade falsos/eventos discutibles. La ampliación de datos ayuda, aunque
el modelo todavía no está listo para producción. Continuar con anotación
dirigida a clases minoritarias y negativos difíciles; evitar otra tanda dominada
por `punch_head`.

## Regla de entrega por round (29 de octubre de 2026)

Cada round anotado debe cerrarse con dos entregables obligatorios:

1. Resultados y tabla de auditoría: fragmentos completados, acciones por clase,
   acciones por peleador, correcciones `no_strike`, simultaneidades y detalle por
   fragmento.
2. PDF visual de control con los fragmentos catalogados por clase. Debe incluir
   una imagen representativa de cada acción, sus frames, atacante y fragmento;
   además debe mostrar en una sección propia los fragmentos corregidos como
   `no_strike`.

El PDF se renderiza a imágenes y se inspecciona antes de entregarlo. Esta regla
aplica de ahora en adelante a cada round, aunque el usuario no vuelva a pedir el
PDF explícitamente.

## Actualización del 30 de octubre: V4 con Joanna–Andrade

Se incorporaron como entrenamiento los cinco rounds completos de Joanna
Jedrzejczyk vs Jessica Andrade desde
`data/annotations/strike_actions_joanna_andrade_trial`. El preparador oficial
validó completitud, correspondencia con las fuentes binarias y contratos de los
cinco rounds.

La pelea aporta 409 acciones anotadas: 292 `punch_head`, 46 `kick_leg`, 42
`kick_body`, 25 `other_strike`, 3 `kick_head` y 1 `punch_body`, además de 79
correcciones explícitas a `no_strike`. El corpus V4 queda con 44 rounds, 10
peleas, 2.729 positivos, 40.688 muestras confirmadas `no_strike` y 894
`ambiguous` excluidos del aprendizaje.

Archivos V4:

```text
configs/models/action_recognition_v4.yaml
configs/models/action_training_v4.yaml
data/processed/datasets/action_recognition_v4/
```

En fold 0, V4 utiliza 5.685 muestras de entrenamiento frente a 4.458 en V3.
Las 1.149 muestras de validación son exactamente las mismas y tienen el mismo
SHA-256 de IDs (`b3550bb841911798a22219c61809ea17be6e855dfc9cda7e21c4e6160f286996`).
`joanna_andrade` y `zhang_joanna_1` son exclusivamente de entrenamiento. La
pelea Nunes–Shevchenko 2 debe permanecer independiente y nunca entrar al
entrenamiento; se reserva para evaluación externa posterior.

### Comparación controlada V3 vs V4

V4 se reentrenó con el mismo TCN y la misma sintonización ganadora de V3 (96
canales, 4 bloques, `dropout=0.1930`, `batch_size=16`, misma semilla) y sobre
las mismas 1.149 muestras de validación. Por tanto, esta es una comparación
válida del aporte de Joanna–Andrade:

- V3: macro-F1 0,3452; macro-AP 0,2481.
- V4: macro-F1 0,3528; macro-AP 0,2784.
- Diferencia: +0,0076 macro-F1 (+2,2 %) y +0,0304 macro-AP (+12,2 %).

Por clase, F1 V3 -> V4: `punch_head` 0,581 -> 0,571; `punch_body` 0,255 ->
0,224; `kick_leg` 0,350 -> 0,409; `kick_body` 0,161 -> 0,197; `kick_head`
0,378 -> 0,364. Sin embargo, el AP de `punch_head` y `kick_head` también
mejora (0,548 -> 0,592 y 0,208 -> 0,256); sus pequeños descensos de F1 son de
umbral, no una evidencia de que el ordenamiento de confianza haya empeorado.

El candidato líder actual es
`outputs/action-recognition-v4/tcn-women-v4-fold0-cachefix`. La pelea restante
se debe anotar y mantener completamente fuera del entrenamiento y de la
sintonización: es la primera prueba externa honesta del candidato V4.


## Continuidad de anotacion directa: Volkanovski–Holloway I, round 1

Instruccion explicita vigente del usuario: completar el round sin cerrar respuestas por tandas arbitrarias. Guardar puntos de control durante el trabajo y continuar. Una actualizacion de progreso no es un motivo para finalizar el turno. Ante compactacion, recuperar el punto de control y seguir; no reiniciar ni inventar revision. No es posible cambiar el tamano de la ventana de contexto mediante este archivo.

Estado comprobado: hojas 1–475 de 562 revisadas y guardadas; siguiente hoja 476 (frame 7600). Quedan 87 hojas. Fuente de verdad: JSON en data/annotations/action_strikes_direct_v1 y sus reviewed_ranges; los reportes anteriores pueden estar desactualizados.

Descartar las detecciones de pose del arbitro; no detener la anotacion por ellas, no asignarlas a atletas y no fabricarlas como poses validas. Conservar acciones simultaneas como eventos independientes. Revisar todos los cuadros de cada hoja. No usar el clasificador v4 para inventar etiquetas. No declarar listo para entrenamiento sin verificar el adaptador y la geometria. Entregar conteo final por clase solamente tras completar y validar cobertura hasta frame 8990. Sin PDF en esta tanda por preferencia vigente.

Actualizacion: revision visual completada hasta hoja 562, frame 8990. Fuente y conteos comprobados en output/annotation_audits/volkanovski_holloway_i/round1_reporte_final.json. Integracion de poses para entrenamiento pendiente.

### Continuidad: Volkanovski-Holloway I, round 2 (2026-11-05)

- Tanda solicitada completada: hojas 1-144 de 576, cuadros originales 0-2303 inclusive, 2304 cuadros revisados visualmente en hojas consecutivas de 16 imagenes.
- Siguiente hoja: 145 (frame 2304). Quedan 432 hojas del round; no declarar el round completo.
- Fuente: data/annotations/action_strikes_direct_v1/alexander_volkanovski_vs_max_holloway_i_ufc_245__t_5G7bGTPxs__round2.json, revision 177.
- Conteo: punch_head 16, punch_body 3, kick_leg 7, kick_body 1, kick_head 0, other_strike 0; ambiguous 5. Total 32 registros, 27 acciones confirmadas.
- Reportes y punto de reanudacion: output/annotation_audits/volkanovski_holloway_i/round2_001_144_reporte.md, round2_001_144_reporte.json y round2_001_144_progress.json.
- Conservar acciones simultaneas como registros separados. No transformar medicion con palma abierta o amagos en golpes. No forzar objetivo de patadas fuera del encuadre.
- Las hojas de esta tanda son RGB sin pose superpuesta. track_slot=null: enlace geometrico y validacion de poses pendientes, training_ready=false. Descartar detecciones del arbitro al integrar poses, segun regla del usuario. No afirmar que los errores de tracking estan corregidos o auditados sobre estas hojas sin overlay.
- Validado: 144 rangos de hoja sin huecos 0-2303, sin acciones duplicadas exactas y evidencia existente. Sin PDF en esta tanda.


## Continuidad: Volkanovski-Holloway I R2, hojas 145-284

Tanda de 140 hojas completada con revision visual de todos sus 2240 cuadros (2304-4543). Acumulado 284/576; continuar desde hoja 285, quedan 292. Reporte: output/annotation_audits/volkanovski_holloway_i/round2_145_284_reporte.md y .json. Revision 373. Conteos acumulados: {"punch_head": 56, "punch_body": 6, "kick_leg": 14, "kick_body": 1, "kick_head": 0, "other_strike": 0, "ambiguous": 10}. Golpes simultaneos en registros separados. Sin PDF en esta tanda. Poses aun sin vincular ni validar geometricamente: training_ready=false, track_slot null; descartar poses del arbitro.


## Continuidad 2026-11-06 - Volkanovski Holloway I R2, hojas 305-444

Tanda de 140 hojas completada mediante revision visual de todos los 16 cuadros por hoja. Cobertura acumulada 444/576 (frames 0-7103); continuar en hoja 445, frame 7104. Pendientes 132 hojas. Reporte: `output/annotation_audits/volkanovski_holloway_i/round2_305_444_reporte.md` y JSON equivalente. Progreso: `round2_305_444_progress.json`. Sin PDF por instruccion vigente de tandas.

Conteos tanda: {'kick_leg': 2, 'punch_head': 26, 'ambiguous': 3, 'kick_body': 1, 'punch_body': 1}; acumulados: {'punch_head': 84, 'ambiguous': 14, 'kick_leg': 16, 'punch_body': 7, 'kick_body': 2}.

Hojas 305-444 revisadas en RGB por identidad fisica; sin overlay de pose. Vinculacion de track_slot y auditoria de pose pendientes; descartar capturas del arbitro. No declarar datos listos para entrenamiento v4.


## Continuidad 2026-11-06: Volkanovski-Holloway I, round 2 completo en RGB

Revision visual completada hasta la hoja 576/576 (9201 cuadros). Tanda final 445-576: 132 hojas. Totales: punch_head=113, punch_body=10, kick_leg=22, kick_body=3, kick_head=0, other_strike=1, ambiguous=14. Reporte: `output/annotation_audits/volkanovski_holloway_i/round2_completo_reporte.md`; JSON de acciones en `data/annotations/action_strikes_direct_v1/alexander_volkanovski_vs_max_holloway_i_ufc_245__t_5G7bGTPxs__round2.json`. Acciones simultaneas separadas por identidad fisica. Pendiente vinculacion a poses y validacion de tracking: training_ready=false; no afirmar listo para v4. Descartar poses del arbitro. No se inicio round 3.


## Avance 2026-11-06: Volkanovski-Holloway I, round 3, primeras 150 hojas

Revision visual completada de hojas 1-150/570, cuadros 0-2399 (2400 cuadros). Restan 420 hojas; continuar en hoja 151, cuadro 2400. Conteos: punch_head=22, punch_body=2, kick_leg=6, kick_body=2, kick_head=0, other_strike=0, ambiguous=2. Total 34 registros, 32 acciones clasificadas. Acciones simultaneas independientes; sin PDF para esta tanda. Reporte: output/annotation_audits/volkanovski_holloway_i/round3_001_150_reporte.md y .json. Guardado mediante DirectActionStore, revision 185. Cobertura continua, evidencia existente y ausencia de duplicados exactos comprobadas.

IMPORTANTE: anotacion visual RGB; track_slot=null y training_ready=false. Pendiente vincular/verificar poses por identidad para entrenamiento v4; descartar poses del arbitro. No afirmar que tracking o keypoints esten validados. No usar modelo v4 para generar estas etiquetas.


## Volkanovski-Holloway I R3: hojas 151-290 completadas

Revision visual de 140 hojas adicionales y sus 2240 cuadros (2400-4639). Avance acumulado 290/570; restan 280; siguiente hoja 291, cuadro 4640. Conteos de tanda: {"punch_head": 28, "punch_body": 0, "kick_leg": 4, "kick_body": 1, "kick_head": 0, "other_strike": 0, "ambiguous": 4}; acumulados: {"punch_head": 50, "punch_body": 2, "kick_leg": 10, "kick_body": 3, "kick_head": 0, "other_strike": 0, "ambiguous": 6}. Reporte output/annotation_audits/volkanovski_holloway_i/round3_151_290_reporte.md y .json. Cobertura continua y evidencia comprobadas; sin duplicados exactos. Sin PDF por preferencia de tandas. Poses pendientes, track_slot=null, training_ready=false; descartar poses del arbitro al vincular.


### 2026-11-06 — Volkanovski–Holloway I, R3: hojas 291–430

Se revisaron visualmente las 140 hojas completas (cuadros 4640–6879), conservando acciones simultáneas por identidad física. Acumulado 430/570 hojas; continuar en 431, cuadro 6880; faltan 140 hojas.

Conteos tanda: {"punch_head": 39, "punch_body": 2, "kick_leg": 4, "kick_body": 1, "kick_head": 0, "other_strike": 1, "ambiguous": 3}. Acumulado: {"punch_head": 89, "punch_body": 4, "kick_leg": 14, "kick_body": 4, "kick_head": 0, "other_strike": 1, "ambiguous": 9}. Revisión 554.

Reporte: output/annotation_audits/volkanovski_holloway_i/round3_291_430_reporte.md y .json. Sin PDF para esta tanda. Poses no visibles: track_slot null, training_ready false; vinculación de poses y validación de tracking pendientes. Descartar poses del árbitro. No convertir ambigüedad en positivo.


## 2026-11-06 - Volkanovski-Holloway I R3: revision RGB completa

Hojas 431-570 terminadas; acumulado 570/570 (cuadros 0-9109). 176 registros: punch_head 129, punch_body 6, kick_leg 22, kick_body 6, kick_head 1, other_strike 2, ambiguous 10. 166 acciones positivas. Simultaneas separadas. Reporte: output/annotation_audits/volkanovski_holloway_i/round3_completo_reporte.md y JSON. JSON canonico mediante DirectActionStore. Asociacion con poses y validacion de tracking pendientes: track_slot null, training_ready false. Descartar poses del arbitro. Revision RGB completa no equivale a dataset v4 listo.


## 2026-11-06 - Volkanovski-Holloway I R4: hojas 1-140 completas

Revision visual de las primeras 140/579 hojas y sus 2240 cuadros (0-2239). Continuar desde hoja 141, cuadro 2240; restan 439 hojas. Conteos: {"punch_head": 20, "punch_body": 1, "kick_leg": 5, "kick_body": 2, "kick_head": 1, "other_strike": 0, "ambiguous": 1}. 29 acciones positivas y 1 ambigua excluida. Simultaneas separadas. Reporte: output/annotation_audits/volkanovski_holloway_i/round4_001_140_reporte.md y JSON. Revision 171. Cobertura continua, evidencia existente y cero duplicados exactos comprobados. Sin PDF para esta tanda. RGB sin overlay: track_slot=null, training_ready=false; asociacion de poses y auditoria de tracking pendientes. Descartar poses del arbitro.


## 2026-11-06 - Volkanovski-Holloway I, R4: hojas 141-280 completadas

Revision visual de 140 hojas completas, frames 2240-4479. Cobertura acumulada 280/579 hojas (frames 0-4479). Proxima hoja 281, frame 4480; restan 299.

| Clase | Esta tanda | Acumulado |
|---|---:|---:|
| punch_head | 32 | 52 |
| punch_body | 0 | 1 |
| kick_leg | 4 | 9 |
| kick_body | 1 | 3 |
| kick_head | 0 | 1 |
| other_strike | 0 | 0 |
| ambiguous | 2 | 3 |


39 registros nuevos: 37 positivos y 2 ambiguos. Acumulado: 69 registros, 66 positivos y 3 ambiguos. Acciones simultaneas separadas por identidad fisica. No contar medicion, paradas, amagos ni pummeling como golpes.

JSON canonico revision 351. Cobertura continua, evidencias verificadas y cero duplicados exactos. Asociacion con poses y validacion de tracking pendientes, track_slot=null y training_ready=false; descartar poses del arbitro. No producir negativos automaticos.

Reportes: output/annotation_audits/volkanovski_holloway_i/round4_141_280_reporte.md y .json. Sin PDF por tratarse de tanda parcial.


## 2026-11-06 - Volkanovski-Holloway I R4: hojas 281-420 completas

Revision visual de 140 hojas completas, 2240 cuadros (4480-6719). Acumulado 420/579; continuar en hoja 421, frame 6720. Restan 159 hojas.

| Clase | Nuevas | Acumuladas |
|---|---:|---:|
| punch_head | 43 | 95 |
| punch_body | 1 | 2 |
| kick_leg | 5 | 14 |
| kick_body | 1 | 4 |
| kick_head | 0 | 1 |
| other_strike | 0 | 0 |
| ambiguous | 2 | 5 |


51? Registros verificados en reporte JSON; revision 544. Acciones simultaneas separadas. Cobertura continua y evidencia verificadas, cero duplicados exactos. RGB sin overlay: track_slot=null, training_ready=false; poses y tracking pendientes. Descartar poses del arbitro. Sin PDF para tanda parcial. Reportes: output/annotation_audits/volkanovski_holloway_i/round4_281_420_reporte.md y .json.


## 2026-11-06 - Volkanovski-Holloway I R4 completo, 579/579

Ultimas 159 hojas (421-579), cuadros 6720-9260, revisadas visualmente. Cobertura RGB total 9261 cuadros. Restan 0 hojas.

| Clase | Ultimas 159 hojas | Total round |
|---|---:|---:|
| punch_head | 42 | 137 |
| punch_body | 5 | 7 |
| kick_leg | 3 | 17 |
| kick_body | 1 | 5 |
| kick_head | 0 | 1 |
| other_strike | 0 | 0 |
| ambiguous | 5 | 10 |

177 registros, 167 positivos y 10 ambiguos. Revision 760. Simultaneas separadas; evidencia y cobertura verificadas, sin duplicados exactos. Poses y tracking pendientes, track_slot=null, training_ready=false; descartar poses del arbitro. Reporte: output/annotation_audits/volkanovski_holloway_i/round4_completo_reporte.md y .json. PDF clasificado: output/pdf/volkanovski_holloway_i_round4_clasificado.pdf. No iniciar R5 sin orden.


## 2026-11-06 - Volkanovski-Holloway I R5: hojas 5-144

Round 5: hojas 5-144 revisadas (140 hojas, frames 64-2303). Acumulado 144/562. Siguiente hoja 145.

- kick_leg: 7
- kick_body: 1
- punch_head: 32
- punch_body: 4
- kick_head: 1
- ambiguous: 2

Pose y tracking pendientes, training_ready=false.


## 2026-11-06 - Volkanovski-Holloway I R5: hojas 145-284

140 hojas completas; 2240 cuadros consecutivos (2304-4543). Acumulado: 284/562 hojas. Siguiente: 285. Restan 278.

| Clase | Tanda | Acumulado round |
|---|---:|---:|
| punch_head | 42 | 74 |
| punch_body | 3 | 7 |
| kick_leg | 3 | 10 |
| kick_body | 2 | 3 |
| kick_head | 0 | 1 |
| other_strike | 1 | 1 |
| ambiguous | 3 | 5 |

Tanda: 54 registros, 51 positivos y 3 ambiguos. Acumulado: 101 registros, 96 positivos y 5 ambiguos.

Pose y tracking pendientes; track_slot=null, training_ready=false. Simultaneas separadas. Cobertura continua y evidencia verificadas; cero duplicados exactos. Reportes: output/annotation_audits/volkanovski_holloway_i/round5_145_284_reporte.md y .json. Continuar en hoja 285, frame 4544.


## 2026-11-06 - Volkanovski-Holloway I R5: hojas 285-424

140 hojas completas; 2240 cuadros consecutivos (4544-6783). Acumulado: 424/562 hojas. Siguiente: 425. Restan 138.

| Clase | Tanda | Acumulado round |
|---|---:|---:|
| punch_head | 32 | 106 |
| punch_body | 3 | 10 |
| kick_leg | 2 | 12 |
| kick_body | 0 | 3 |
| kick_head | 0 | 1 |
| other_strike | 1 | 2 |
| ambiguous | 3 | 8 |

Tanda: 41 registros, 38 positivos y 3 ambiguos. Acumulado: 142 registros, 134 positivos y 8 ambiguos.

Pose y tracking pendientes; track_slot=null, training_ready=false. Simultaneas separadas. Cobertura continua y evidencia verificadas; cero duplicados exactos. Reportes: output/annotation_audits/volkanovski_holloway_i/round5_285_424_reporte.md y .json. Continuar en hoja 425, frame 6784.


## 2026-11-06 - Volkanovski-Holloway I R5: hojas 425-562

138 hojas completas; 2207 cuadros consecutivos (6784-8990). Acumulado: 562/562 hojas. Round completo en revision visual RGB.

| Clase | Tanda | Acumulado round |
|---|---:|---:|
| punch_head | 34 | 140 |
| punch_body | 4 | 14 |
| kick_leg | 2 | 14 |
| kick_body | 2 | 5 |
| kick_head | 0 | 1 |
| other_strike | 2 | 4 |
| ambiguous | 2 | 10 |

Tanda: 46 registros, 44 positivos y 2 ambiguos. Acumulado: 188 registros, 178 positivos y 10 ambiguos.

Pose y tracking pendientes; track_slot=null, training_ready=false. Simultaneas separadas. Cobertura continua y evidencia verificadas; cero duplicados exactos. Reportes: output/annotation_audits/volkanovski_holloway_i/round5_425_562_reporte.md y .json. Revision RGB del round terminada: 562/562 hojas. Sin PDF por instruccion del usuario.


## 2026-11-06 - Round 1: auditoria geometrica automatica

Generadas mascaras para 155 acciones en output/annotation_audits/volkanovski_holloway_i/round1_geometry_masks. 107 candidatas con cobertura articular del atacante >=0.65. Controles de confianza, caja, limites, segmentos y saltos temporales. Revision automatica, no aprobacion visual. training_mask=false y training_ready=false; falta revision manual y adaptador v4 con contexto auditado. Se excluyeron tramos dudosos del sidecar de las ultimas 26 acciones: no inferir identidad global por track_id entre planos. Script reproducible scripts/annotation/build_round1_geometry_masks.py. Originales intactos; sin PDF.

## 2026-11-06 - Volkanovski-Holloway I R3: refinamiento post autoanotación

- RGB de origen en revisión 750, con 570/570 hojas, 9.110 cuadros y 176 registros (166 clasificados y 10 ambiguos). El inventario detectó 49 pares de acciones clasificadas superpuestas entre ambos atletas.
- Extracción de tracking y poses completa en 534,48 s. Tracking en RTX 3060 (303,47 s), poses en CPU (230,24 s). Los JSONL y la caché están en `data/processed/poses_direct_actions/alexander_volkanovski_vs_max_holloway_i_ufc_245__t_5G7bGTPxs__round3/`.
- En `output/annotation_audits/volkanovski_holloway_i/round3_refinement/` están las 269 hojas de evidencia, los inventarios, las decisiones de identidad con filas de pose, el reporte y las máscaras. La auditoría visual de identidad abarca 463/3.332 cuadros únicos de contexto y 24/176 ventanas completas (17 `punch_head`, 4 `kick_leg`, 1 `punch_body` y 2 `ambiguous`). Una ventana completa puede contener cuadros excluidos.
- Se verificaron 856 referencias por peleador y cuadro. Se excluyeron 53 por persona incorrecta, 12 por falta de detección del atleta y 5 por identidad sin resolver. En el intercambio de los cuadros 1211–1219 se descartaron detecciones del árbitro y se registraron los cambios de ranura de Volkanovski.
- Las máscaras geométricas filtran únicamente poses con identidad verificada. `frame_mask` indica al menos una articulación retenida y `training_mask` permanece falso. La aprobación visual de articulaciones y la validación del adaptador v4 siguen pendientes. El JSON de anotaciones conserva su revisión de origen.
- Continuar la auditoría en la ventana **1847–1882**, acción `kick_body` de cuadros **1859–1870**. Guardar decisiones con `scripts/annotation/save_refinement_identity_spans.py --round 3` y regenerar el reporte y el NPZ con la misma ejecución.

### Punto de continuación actualizado del round 3

Auditoría de identidad ampliada a **44/176 ventanas y 876/3.332 cuadros**. Desde la ventana 1847–1882 se completaron 20 ventanas y se añadieron 413 cuadros únicos. Las decisiones nuevas contienen 724 referencias verificadas, 98 exclusiones por persona incorrecta (árbitro, público o rival) y 4 casos sin resolver. El intercambio simultáneo en 2020–2032 mantiene sus dos etiquetas RGB, pero la pose de Holloway se excluyó en ese intervalo por seguimiento del público.

Se regeneró el NPZ y se comprobó la coincidencia de cada referencia con las decisiones de identidad y la ausencia de puntos activos en cuadros excluidos o pendientes. `training_ready=false`. Aún faltan la revisión articular y la integración con la entrada temporal de v4, que usa 32 pasos y normalización con el cuerpo del atacante. Retomar en **2934–2968** (`punch_head`, 2946–2956).

## 2026-11-07 - Volkanovski-Holloway I R2 y R3: cierre de identidad y máscaras

La revisión de identidad por cuadro cubre el contexto completo de las 339 ventanas. Las poses del árbitro, del público o del peleador equivocado se descartaron. Las poses ausentes o mezcladas quedaron sin referencia cuando no se pudo asignar una fila fiable. Se conservan por separado los registros RGB simultáneos.

| Round | Ventanas | Cuadros únicos | Referencias verificadas | Persona incorrecta | Ausentes | No resueltas | Pares simultáneos |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 | 163/163 | 2.834/2.834 | 5.002 | 322 | 181 | 163 | 62 |
| 3 | 176/176 | 3.332/3.332 | 5.939 | 467 | 167 | 91 | 49 |

Se regeneraron `geometry_report.json` y `geometry_masks.npz` en los directorios `round2_refinement` y `round3_refinement`. Hay 102 y 132 positivos, respectivamente, con cobertura articular del atacante de al menos 65 %. El script `scripts/annotation/validate_refinement_v4.py 2 3` valida las filas referenciadas y ejercita el extractor temporal y el TCN sin entrenar. La velocidad se invalida si falta una transición auditada entre cuadros muestreados.

| Clase | R2 RGB | R2 prueba v4 | R3 RGB | R3 prueba v4 |
|---|---:|---:|---:|---:|
| punch_head | 113 | 105 | 129 | 123 |
| punch_body | 10 | 9 | 6 | 6 |
| kick_leg | 22 | 22 | 22 | 21 |
| kick_body | 3 | 3 | 6 | 6 |
| kick_head | 0 | 0 | 1 | 1 |
| other_strike | 1 | 1 | 2 | 2 |
| ambiguous | 14 | 0 | 10 | 0 |
| Total | 163 | 140 | 176 | 159 |

La prueba técnica excluyó 9 positivos en R2 y 7 en R3 por ausencia de pose del atacante utilizable durante el golpe. Los ambiguos quedan fuera de la supervisión.

`scripts/annotation/render_refinement_masks.py 2 3` generó 515 hojas para R2 y 551 para R3 bajo `masked_overlays/<SHA-256 del NPZ>/`. Cada manifiesto vincula hojas por `action_id` y rango de cuadros. Verde indica atacante y azul rival. La revisión puntual de las hojas enmascaradas produjo exclusiones manuales para ambas muñecas de Volkanovski en R2, cuadro 8165, y el tobillo derecho de Holloway durante la patada alta en R3, cuadros 8712–8722. `joint_exclusions.json` conserva los motivos y la evidencia de cada exclusión. Se regeneraron las máscaras y la prueba v4 mantuvo los mismos totales.

**Punto de continuación.** La identidad está cerrada. Queda revisar exhaustivamente las articulaciones que muestran las hojas de máscaras, registrar sus correcciones y conectar los ejemplos aprobados al constructor de corpus de v4. Ambos rounds siguen con `training_ready=false`. Los 299 casos que pasan la prueba técnica aún no son ejemplos aprobados.

## 2026-11-07 - Volkanovski-Holloway I R4 y R5: refinamiento post autoanotación

Se verificaron los inventarios RGB de origen antes de extraer tracking y pose. El round 4 tiene 579 hojas, 9.261 cuadros, 177 registros y 53 pares de positivos simultáneos. El round 5 tiene 562 hojas, 8.991 cuadros, 188 registros y 57 pares. Los manifiestos separan las etiquetas ambiguas y guardan la procedencia por SHA-256.

La extracción se ejecuta con `configs/app/pose_pipeline_direct_actions.yaml`, GPU RTX 3060 para detección y tracking, MediaPipe CPU para pose, sin vista previa y con caché verificada. En este equipo `strikevision_ML` tiene PyTorch CPU. Se usó el Python de `strikevision_McByte` para cargar su PyTorch CUDA, con las dependencias de pose ya instaladas en `strikevision_ML` añadidas al final de la ruta de importación del proceso. Una prueba aislada de 16 cuadros confirmó las etapas completas antes de procesar ambos videos.

La auditoría utiliza las hojas `overlays/` y `save_refinement_identity_spans.py --round 4` o `--round 5`. El comando registra el próximo cuadro pendiente. Las máscaras y la prueba v4 distinguen auditoría de identidad, elegibilidad técnica y aprobación visual.

### Cierre de identidad y validación técnica

| Round | Ventanas auditadas | Cuadros únicos de contexto | Referencias verificadas | Persona incorrecta | Ausentes | No resueltas | Duplicadas |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | 177/177 | 3.315/3.315 | 5.862 | 534 | 163 | 65 | 6 |
| 5 | 188/188 | 3.438/3.438 | 5.844 | 708 | 262 | 51 | 11 |

Cada cuadro tiene una decisión por atleta. Se descartaron las detecciones del árbitro y del público. El mapa conserva cambios de ranura y cada acción simultánea mantiene su propio atacante. Los vínculos exactos están en `identity_decisions.json` y en el eje atacante/rival de `geometry_masks.npz`.

| Clase | R4 RGB | R4 pasa v4 | R5 RGB | R5 pasa v4 |
|---|---:|---:|---:|---:|
| punch_head | 137 | 134 | 140 | 134 |
| punch_body | 7 | 7 | 14 | 14 |
| kick_leg | 17 | 17 | 14 | 14 |
| kick_body | 5 | 5 | 5 | 5 |
| kick_head | 1 | 1 | 1 | 1 |
| other_strike | 0 | 0 | 4 | 3 |
| ambiguous | 10 | 0 | 10 | 0 |
| **Total** | **177** | **164** | **188** | **171** |

`validate_refinement_v4.py 4 5` verificó referencias, máscaras, continuidad de velocidades y paso por el extractor de 32 pasos y el TCN sin entrenar. Tres positivos de R4 y siete de R5 quedaron fuera por falta de una pose utilizable del atacante durante el golpe. Hubo 125 y 135 positivos, respectivamente, con cobertura articular del atacante de al menos 65 % en los cuadros de acción.

Se inspeccionaron las ventanas enmascaradas de ambas patadas altas y se excluyó el tobillo derecho de Volkanovski en R4 (1591–1595) y el de Holloway en R5 (927–930). `joint_exclusions.json` registra los cuadros y las imágenes que motivaron la corrección. La prueba de v4 mantuvo sus totales tras regenerar las máscaras. Para localizar la revisión vigente, usar el SHA-256 de `v4_validation.json` bajo `masked_overlays/` en cada directorio `round4_refinement` y `round5_refinement`.

Durante esa revisión aparecieron dos posibles golpes de mano fuera de los registros RGB vigentes. Revisar el de Volkanovski en R4 (1577–1583) y el de Holloway al inicio de la patada alta en R5 (885–890) si se reabre la anotación RGB. Estas observaciones quedan fuera del conteo hasta resolverlas.

**Punto de continuación.** Identidad, vínculos, geometría y prueba técnica cerrados para R4 y R5. Quedan la revisión exhaustiva de las articulaciones retenidas y la incorporación de ejemplos aprobados al constructor de corpus. `training_ready=false` en ambos rounds.

## 2026-11-09 - Round 1: preparación de auditoría de contexto v4

Se verificó la cobertura RGB del round 1 filtrando los 562 rangos con estado `reviewed`. Los 30 rangos adicionales corresponden a decisiones `no_strike` o `ambiguous`, por lo que no deben contarse como hojas adicionales. Se generaron 247 hojas de tracking y pose en `round1_refinement/overlays/` usando la extracción con caché verificada de `poses_direct_actions`.

La nueva auditoría por cuadro y atleta cubre 178/3.128 cuadros de contexto y 6/155 ventanas. En 600–643 la segunda ranura sigue al árbitro y se descarta para Holloway; desde el corte en 644 se identificaron ambos peleadores. Las decisiones y máscaras parciales están en `round1_refinement/identity_decisions.json` y `geometry_masks.npz`. Continuar en el cuadro 997, ventana 997–1029. El contexto del round 1 aún no está auditado completamente, la aprobación visual de articulaciones de los cinco rounds y la integración al corpus v4 siguen pendientes. `training_ready=false`.

La auditoría avanzó a 36/155 ventanas y 788/3.128 cuadros únicos. Se excluyeron capturas del árbitro y del público, incluso cuando la ranura cambió durante el mismo intercambio. Las poses del otro atleta se conservaron en los cuadros donde pudieron verificarse. El siguiente cuadro pendiente es el 2654, en la ventana 2654–2691.

La auditoría avanzó a 76/155 ventanas y 1.564/3.128 cuadros únicos. Se guardaron las reasignaciones durante los cruces y se excluyeron las capturas del árbitro y del público. Las máscaras parciales se regeneraron con las decisiones nuevas. El siguiente cuadro pendiente es el 4769, en la ventana 4769–4803.

### Cierre de la auditoría de identidad del round 1

Se completaron las 79 ventanas restantes. La cobertura final es **155/155 ventanas y 3.128/3.128 cuadros únicos de contexto**. Se guardaron 5.426 referencias verificadas y se excluyeron 522 detecciones de persona incorrecta, 155 ausencias y 153 casos sin identidad resoluble. Las detecciones del árbitro y del público quedaron excluidas. En el cierre del round, los cuadros con poses mezcladas se dejaron sin referencia cuando no se pudo separar a los atletas con claridad. La revisión RGB 874 conserva sus 51 pares de acciones positivas simultáneas.

| Clase | Registros RGB | Pasan prueba técnica v4 |
|---|---:|---:|
| punch_head | 120 | 114 |
| punch_body | 3 | 3 |
| kick_leg | 14 | 14 |
| kick_body | 2 | 2 |
| kick_head | 1 | 1 |
| other_strike | 2 | 2 |
| ambiguous | 13 | 0 |
| **Total** | **155** | **136** |

Seis positivos `punch_head` quedaron fuera de la prueba por falta de una pose utilizable del atacante durante el golpe. Las máscaras geométricas dejan 112 positivos con cobertura articular del atacante de al menos 65 %. Se ejecutó `validate_refinement_v4.py 1` con el extractor de 32 pasos y un TCN sin entrenar. `render_refinement_masks.py 1` generó 503 hojas de evidencia en `round1_refinement/masked_overlays/<SHA-256 de geometry_masks.npz>/`. El SHA vigente y el resultado por acción están en `round1_refinement/v4_validation.json`.

**Punto de continuación.** Falta la revisión visual de las articulaciones retenidas y la integración de los ejemplos aprobados al corpus v4. El estado permanece en `training_ready=false`.


### Primera tanda de revisión visual de articulaciones del round 1

Revisadas cuadro por cuadro cinco ventanas (18 hojas y 156 cuadros únicos de contexto). Se priorizaron las dos patadas al cuerpo y la patada a la cabeza, el golpe simultáneo de Volkanovski y el golpe siguiente en el clinch. Las ventanas del manifiesto son 119 (6712–6756), 152 (8856–8902), 153 (8926–8968), 154 (8937–8968) y 155 (8957–8989).

`round1_refinement/joint_exclusions.json` registra las exclusiones por atleta, articulación y cuadro, con motivo y evidencia. Entre ellas están la rodilla y el tobillo de Holloway proyectados sobre Volkanovski en 8943–8945, y puntos del cuerpo de Volkanovski colapsados sobre su cabeza cuando el árbitro tapa el resto en 8878. Las exclusiones se aplican también cuando ese mismo cuadro aparece en otra ventana. El renderizador deja las leyendas fuera del cuadro para que los pies y los puntos de la parte inferior se puedan revisar.

La prueba técnica de v4 tras regenerar las máscaras se mantiene en 136 acciones, seis positivos excluidos y 13 ambiguos. **Revisión visual en curso.** La primera tanda cubrió cinco de las 162 ventanas; las siguientes priorizaron diez `kick_body`, dos `kick_leg` del solape 7640–7673 y diez `kick_leg` adicionales. El estado acumulado vigente se actualizó a 27/162 revisadas y 135 pendientes, como se detalla abajo. `training_ready=false`.


### Piloto del round 1 conectado al corpus de v4

La configuración de v4 incorpora el JSON de anotación directa del round 1 con una fuente explícita para el manifiesto, los vínculos de pose y las máscaras. El constructor comprueba procedencia y cobertura, y el cargador de entrenamiento reconstruye la secuencia con las articulaciones retenidas y la continuidad auditada. La pelea queda solo en entrenamiento en los tres folds. Se generó un corpus piloto separado bajo `round1_refinement/v4_corpus_pilot/`.

El cargador real recorrió **136 acciones en 5 lotes**, con 32 pasos y 206 características por ejemplo. Conteo por clase principal del evento: 114 `punch_head`, 3 `punch_body`, 14 `kick_leg`, 2 `kick_body`, 1 `kick_head` y 2 `other_strike`. Quedaron fuera 6 `punch_head` sin pose utilizable durante el golpe y 13 ambiguos. De los 51 pares simultáneos anotados, 48 conservan ambos ejemplos en el piloto. Los objetivos son positivos solamente. Los intervalos explícitos sin golpe requieren una auditoría de poses propia para ingresar como negativos.

El informe `round1_loader_validation.json` distingue conteos por evento y por objetivo multietiqueta. Esta validación habilita el subconjunto piloto con el criterio de identidad auditada, geometría y pose del atacante durante la acción. La revisión visual exhaustiva de articulaciones sigue registrada por separado. Los rounds 2 a 5 todavía no se incorporaron al corpus. No se ejecutó entrenamiento.


### Round 2 incorporado al corpus piloto de v4

Se incorporó el round 2 de Volkanovski–Holloway I a la configuración de anotación directa. El corpus piloto bajo `round2_refinement/v4_corpus_pilot/` conserva los 136 ejemplos del round 1 e incorpora 140 del round 2. Los 276 ejemplos de la pelea quedaron exclusivamente en entrenamiento en los tres folds.

El cargador de entrenamiento leyó los 140 ejemplos nuevos en cinco lotes, con 32 pasos y 206 características por ejemplo. Conteo por acción: 105 `punch_head`, 9 `punch_body`, 22 `kick_leg`, 3 `kick_body`, 0 `kick_head` y 1 `other_strike`. Quedaron fuera 14 ambiguos y nueve acciones sin pose utilizable del atacante (ocho `punch_head` y una `punch_body`). Se conservan ambos ejemplos en 54 de los 62 pares simultáneos del round. El informe reproducido con el cargador está en `round2_loader_validation.json`. El piloto incorpora objetivos positivos del round 2 y no se ejecutó entrenamiento.


### Round 3 incorporado al corpus piloto de v4

El corpus piloto de `round3_refinement/v4_corpus_pilot/` añade 159 ejemplos del round 3 y conserva los 276 de los rounds 1 y 2. Los 435 ejemplos de la pelea se seleccionan exclusivamente para entrenamiento en los tres folds.

El cargador de entrenamiento leyó los 159 ejemplos nuevos en cinco lotes de secuencias de 32 pasos y 206 características. Conteo por acción: 123 `punch_head`, 6 `punch_body`, 21 `kick_leg`, 6 `kick_body`, 1 `kick_head` y 2 `other_strike`. Quedaron fuera 10 ambiguos y siete acciones sin pose utilizable del atacante (seis `punch_head` y una `kick_leg`). Se conservaron ambos ejemplos en 44 de los 49 pares simultáneos. `round3_loader_validation.json` contiene los identificadores de los pares conservados y los hashes de procedencia. El piloto añade solo positivos del round 3. No se ejecutó entrenamiento.


### Round 4 incorporado al corpus piloto de v4

El corpus piloto de `round4_refinement/v4_corpus_pilot/` añade 164 ejemplos positivos del round 4 y conserva los 435 de los rounds 1 a 3. Los 599 ejemplos de la pelea se seleccionan exclusivamente para entrenamiento en los tres folds.

El cargador de entrenamiento leyó los 164 ejemplos nuevos en seis lotes de secuencias de 32 pasos y 206 características. Conteo por acción: 134 `punch_head`, 7 `punch_body`, 17 `kick_leg`, 5 `kick_body`, 1 `kick_head` y 0 `other_strike`. Quedaron fuera 10 ambiguos y tres `punch_head` sin pose utilizable del atacante. Se conservaron ambos ejemplos en los 53 pares simultáneos. `round4_loader_validation.json` contiene los identificadores de los pares y los hashes de procedencia. No se ejecutó entrenamiento.


### Volkanovski–Holloway I completo en el corpus piloto de v4

El corpus consolidado de `round5_refinement/v4_corpus_pilot/` conserva los 599 positivos de los rounds 1 a 4 y añade 171 del round 5. El cargador real recorrió los 770 ejemplos en 25 lotes de secuencias de 32 pasos y 206 características. Se verificó que los cinco rounds se seleccionan exclusivamente para entrenamiento en los tres folds.

| Clase | Round 5 | Pelea completa |
|---|---:|---:|
| punch_head | 134 | 610 |
| punch_body | 14 | 39 |
| kick_leg | 14 | 88 |
| kick_body | 5 | 21 |
| kick_head | 1 | 4 |
| other_strike | 3 | 8 |
| **Total** | **171** | **770** |

Se conservaron ambos ejemplos en 51 de los 57 pares simultáneos del round 5 y en 250 de 272 en toda la pelea. Se excluyeron diez ambiguos y siete acciones sin pose utilizable del atacante en el round 5. En total quedaron fuera 57 ambiguos y 32 acciones sin pose utilizable. El piloto incorpora únicamente positivos de esta pelea. `fight_loader_validation.json` contiene conteos por round, identificadores de pares y hashes de procedencia. No se ejecutó entrenamiento.


### Corpus definitivo de v4 publicado con Volkanovski–Holloway I

El comando `scripts/ml/run_action_recognition.py prepare --config configs/models/action_training_v4.yaml` publicó los cinco rounds en `data/processed/datasets/action_recognition_v4`. El corpus pasó de 43.417 a 44.187 ejemplos. Se comprobó la igualdad de los 43.417 ejemplos previos y que los archivos de muestras y auditoría publicados coinciden con los del piloto. El respaldo previo está en `round5_refinement/v4_previous_corpus_895b8225305b/`.

Desde la ruta oficial, el selector de entrenamiento incluyó las 770 acciones de la pelea en los tres folds y las excluyó de validación y prueba. El cargador volvió a leer los 770 positivos en 25 lotes y se verificaron los 250 pares simultáneos conservados. `round5_refinement/v4_official_loader_validation.json` registra los hashes y el conteo. No se ejecutó entrenamiento.


### Volkanovski–Holloway I aporta solo punch_head al corpus de v4

Los cinco rounds configuran `supervised_classes: [punch_head]`. El corpus oficial contiene 44.027 ejemplos, incluidos 610 positivos de esta pelea con solo el objetivo `punch_head` activo. Los otros 160 ejemplos previamente utilizables se conservan en la auditoría con `excluded_by_class_scope` y el piloto completo preserva sus muestras. La publicación se verificó contra el corpus de prueba. Las 43.417 muestras de las demás peleas son idénticas a las de la versión anterior.

El cargador oficial leyó los 610 positivos en 20 lotes. El fold 0 selecciona 6.295 muestras de entrenamiento y las mismas 1.149 muestras de validación de la referencia `tcn-women-v4-fold0-cachefix`. Nunes–Shevchenko II permanece fuera del corpus. El reporte está en `round5_refinement/v4_punch_head_only/official_loader_validation.json`. No se ejecutó entrenamiento.

## 2026-11-12 - Corrección geométrica de Volkanovski–Holloway II, round 1

La revisión visual confirmó una pose fusionada en las ventanas 32–34, cuadros 2110–2127: la cabeza y los brazos siguen al peleador del fondo mientras torso y caderas siguen al del frente. Se excluyeron conservadoramente las 17 articulaciones de Volkanovski en ese intervalo; no se interpolaron ni inventaron coordenadas. `joint_exclusions.json` guarda el motivo, el hash de las decisiones de identidad y las hojas de evidencia. Las fuentes `pose.jsonl`, `tracking.jsonl`, anotaciones RGB e `identity_decisions.json` permanecen intactas.

Se amplió `prepare_round2_refinement.py` y los scripts de construcción, validación y render para seleccionar explícitamente `--fight ii`; el valor predeterminado `i` conserva las rutas de Volkanovski–Holloway I. Para el round 1 de Holloway II se reconstruyó `geometry_masks.npz`, se repitió la comprobación técnica del extractor v4/TCN sin entrenar y se generaron 510 hojas bajo `masked_overlays/5fd5030caaae9a536628b7a14288c40d81307d6cdae79cb607926b1bcab2af39/`. Las nuevas hojas muestran 0/17 articulaciones en el intervalo fusionado.

La comprobación abarcó 162 acciones: 142 pasan la comprobación técnica, 16 son ambiguas y 4 `punch_head` no tienen pose utilizable del atacante durante la acción. Dos de estas cuatro son las acciones simultáneas anotadas de Holloway (2112–2122) y Volkanovski (2114–2124); ambas etiquetas permanecen en la anotación, pero se excluyen de entrenamiento porque sus poses no son fiables. Las otras dos acciones sin pose están en 254–262 y 7320–7327. `training_ready=false`: falta resolver las ventanas marcadas para inspección a resolución completa, completar la aprobación visual y conectar solo ejemplos aprobados al corpus v4. No se entrenó.

El reporte de la revisión está en `output/annotation_audits/volkanovski_holloway_ii/round1_refinement/geometry_mask_visual_review.md`. Se conservaron los archivos anteriores de geometría con el sufijo `.pre_fusion_correction_20261112`.

### Actualización 2026-11-12 — segunda corrección geométrica y carga v4 aislada

La segunda pasada priorizada revisó los tramos de alto riesgo listados en `geometry_mask_visual_review.md`. En la ventana 155 se renderizaron y revisaron individualmente los 42 cuadros 8248–8289. Se confirmó que las caderas, rodillas y tobillos de Holloway quedaban proyectados sobre Volkanovski en el clinch de 8276–8289. Se excluyeron solo esas seis articulaciones para Holloway en ese rango; cabeza, tronco y brazos verificables se conservaron. No se cambió pose/tracking fuente ni anotación RGB.

`joint_exclusions.json` ahora tiene 23 exclusiones: 17 articulaciones de Volkanovski en 2110–2127 y seis de Holloway en 8276–8289. Las máscaras se reconstruyeron, validaron y renderizaron bajo el SHA `7afd08d15653d83b460c2b7ff3d5ae5654df7855665105dd25a81a2e0162fd31`. La comprobación v4 mantuvo 142 `model_smoke_pass`, 16 `ambiguous` y 4 `no_usable_attacker_during_action`. `training_ready=false`; no se entrenó.

Se ejecutó el cargador real de corpus en un scratch aislado: 162 acciones leídas, con 142 positivas, 16 ambiguas excluidas y 4 sin pose utilizable; extracción v4 de 32 pasos, contexto 0,8 s y 206 características. Configuración, muestras y reporte diagnósticos: `output/annotation_audits/volkanovski_holloway_ii/round1_refinement/v4_loader_validation_20261112/`. No se cambió la configuración oficial de v4 ni su corpus y no se ejecutó entrenamiento. El scratch no es publicable: para construirlo se omitieron sus cinco entradas directas de Volkanovski–Holloway I.

**Incidencia de reproducibilidad:** la configuración `configs/models/action_recognition_v4.yaml` aún apunta a manifiestos de Volkanovski–Holloway I bajo `output/annotation_audits/volkanovski_holloway_i/`, pero ese directorio no está presente en este checkout. Antes de regenerar el corpus oficial, restaurar esas auditorías o corregir las rutas verificando hashes y equivalencia de fuentes.

**Punto de continuación:** resolver las rutas faltantes del corpus oficial; completar la aprobación visual de las articulaciones que se vayan a entrenar y decidir el alcance de supervisión de Holloway II R1. Solo entonces integrarlo a la configuración definitiva. Mantener `training_ready=false`, `training_mask=false` y no entrenar.

### Avance 2026-11-12 — primera tanda de revisión visual de poses, Holloway II R1

Se inspeccionaron en mosaicos RGB con máscara los contextos completos de cinco eventos: `77b9f3ef` (98–107), `09015095` (271–284), `d93ae105` (353–365), `df4dcb9c` (7550–7567) y `dbd2ada8` (8422–8439). Los tres primeros también se contrastaron contra pose/tracking fuente. La revisión cubrió los cuadros consecutivos de cada contexto, pero los mosaicos muestran cada cuadro a 480×270; no se declara revisión nativa individual de cada cuadro.

Los tres `kick_leg` no se aprueban para pose: el primero pierde la identidad del atacante en 103–107 y además carece del tobillo izquierdo desde 98; los otros dos tienen tobillos ausentes en tramos del evento desde la fuente. Los dos `kick_head` conservan visualmente cabeza, rodillas y tobillos del atacante durante el evento y quedan como candidatos geométricos; el segundo pierde solo el codo izquierdo en el último cuadro. Ninguna de estas decisiones cambia etiquetas ni `training_mask`; los cinco eventos no se superponen con otra acción anotada.

Registro exacto: `output/annotation_audits/volkanovski_holloway_ii/round1_refinement/visual_pose_review_batch_20261112.json`; resumen integrado en `geometry_mask_visual_review.md`. Restan 157 de 162 ventanas por revisar con este criterio. El round sigue con `training_ready=false`. Para reconstruir el corpus oficial también siguen faltando los cinco manifiestos de Volkanovski–Holloway I apuntados por la configuración v4.


### Avance 2026-11-12 — segunda tanda visual de poses, Holloway II R1

Se amplió la pasada a diez acciones `kick_body` (ventanas 15, 40, 60, 69, 83, 84, 122, 145, 152 y 156 del manifiesto). Se contrastaron todos los cuadros de sus mosaicos consecutivos con las decisiones de identidad y las máscaras por articulación. La nueva tanda elevó el total a **15/162 ventanas**: ocho candidatos geométricos y siete eventos retenidos por gaps de pose, identidad u oclusión. Ningún candidato está aprobado todavía, `training_mask` sigue en falso y `training_ready=false`.

Se confirmaron y conservaron dos solapes simultáneos entre rivales: Holloway `kick_body` / Volkanovski `kick_leg` en 7640–7655, y Holloway `kick_body` / Volkanovski `punch_head` en 7904–7908. También se registraron los solapes internos de acciones de Holloway (2551–2564 y 3325–3328) sin fusionarlas, y el cruce con un `ambiguous` de Volkanovski (3729–3738). No se cambió el JSON de anotaciones ni las máscaras.

El desglose y los IDs están en `output/annotation_audits/volkanovski_holloway_ii/round1_refinement/visual_pose_review_batch_20261112.json`; resumen de ventanas en `geometry_mask_visual_review.md`. Restan **147 ventanas** para esta revisión. Mantener todas las poses dudosas enmascaradas, no publicar el round al corpus oficial y no entrenar.


### Avance 2026-11-12 — auditoría de ambos lados del solape, Holloway II R1

Al revisar `kick_body` de Holloway en 7639–7658, inspeccioné además las dos acciones solapadas `kick_leg` de Volkanovski. La primera, 7640–7655, coincide en todo el intervalo: Volkanovski queda ausente en 7648 y pierde el tobillo derecho en 7645; Holloway presenta su gap inferior en 7646. Se conservan ambas acciones con sus máscaras vacías en los cuadros dudosos. La segunda `kick_leg`, 7658–7673, mantiene las articulaciones de pierna pero se solapa con `kick_body` un solo cuadro; se registra por separado para revisión antes de aprobación.

El total de la revisión visual acumulada llega a **17/162 ventanas**: 10 candidatos de geometría y 7 retenidas; **ninguna** aprobada para entrenamiento. Restan 145 ventanas. Los IDs, rangos, hallazgos y hashes están en el manifiesto `visual_pose_review_batch_20261112.json` y el resumen está en `geometry_mask_visual_review.md`. La anotación RGB y las máscaras no cambiaron; `training_mask=false`, `training_ready=false` y no se entrena.


### Avance 2026-11-12 — tercera tanda visual de poses, Holloway II R1

Se inspeccionaron diez ventanas `kick_leg` (11, 21, 23, 31, 37, 44, 45, 51, 54 y 62) con sus secuencias consecutivas y se contrastaron identidades y máscaras de las articulaciones críticas. Siete quedaron como candidatas geométricas y tres retenidas; ninguna se aprobó para entrenamiento. La leyenda de las hojas usa verde para el actor del evento y azul para el rival; con esa lectura, el `kick_leg` de Volkanovski en 2966–2979 es coherente. Se retira la sospecha anterior de actor invertido. El JSON fuente sigue sin cambios. El solape de 3443–3448 entre `kick_leg` de Volkanovski y `punch_head` de Holloway se conserva por separado.

El estado total de la pasada es 27/162 ventanas revisadas (17 candidatas, 10 retenidas, 0 aprobadas); restan 135. Informe y registro: `output/annotation_audits/volkanovski_holloway_ii/round1_refinement/geometry_mask_visual_review.md` y `visual_pose_review_batch_20261112.json`. No se alteraron acciones, poses, tracking ni máscaras, no se activó `training_mask` y el round sigue `training_ready=false`.


### Avance 2026-11-12 — cuarta tanda visual de poses, Holloway II R1

Se revisaron otras diez ventanas `kick_leg` (64, 66, 71, 75, 86, 87, 88, 89, 95 y 103), incluidas las secuencias consecutivas y la geometría inferior. Seis quedaron como candidatas y cuatro se retuvieron por faltantes o errores de identidad. Se confirmó el par simultáneo de `kick_leg` entre Volkanovski y Holloway en 4836–4847: se conservan ambos IDs, pero la pose de Holloway se retiene por `wrong_person` en 4842–4843 y tobillos ausentes en 4844. También se conservan separados los solapes con `punch_head`/`punch_body` en 3683–3685, 3823–3836, 5125 y 5548–5556.

La leyenda cromática de los mosaicos es relativa al evento: verde para el actor y azul para el rival. La revisión previa interpretó de forma incorrecta los colores en 2966–2979; una vez aclarada la leyenda, se confirma que Volkanovski ejecuta el kick anotado y el evento queda como candidato geométrico. El conteo total vigente es 37/162 ventanas revisadas (24 candidatas, 13 retenidas y 0 aprobadas); restan 125. No se alteraron las fuentes ni se activó `training_mask`; `training_ready=false`.


### Avance 2026-11-12 — quinta tanda visual de poses, Holloway II R1

Se inspeccionaron cinco ventanas `kick_leg` (117, 121, 131, 139 y 149) cuadro a cuadro en hojas RGB consecutivas a 480×270. Dos quedan como candidatas geométricas y tres se retienen por tracking o falta de articulaciones de pierna. Se conservan los solapes simultáneos: `kick_leg` de Volkanovski con dos `punch_head` de Holloway en 6276–6286, el solape con su `punch_head` en 6274, y la concurrencia con `other_strike` de Holloway en 7027–7033. El solape `punch_head` de Volkanovski de 7831–7834 también permanece separado.

El acumulado de esta pasada llega a **42/162 ventanas: 26 candidatas, 16 retenidas, 0 aprobadas; restan 120**. Detalle por frame e IDs: `output/annotation_audits/volkanovski_holloway_ii/round1_refinement/visual_pose_review_batch_20261112.json`; resumen: `geometry_mask_visual_review.md`. Se mantienen intactos el JSON de acciones, tracking y `geometry_masks.npz`; `training_mask=false`, `training_ready=false`, sin publicación ni entrenamiento. La próxima tanda debe continuar con las acciones de mayor riesgo restantes y registrar por separado cualquier solape o error de identidad.


### Avance 2026-11-12 — sexta tanda visual, pares de `punch_head` de alto riesgo

Se inspeccionaron siete ventanas priorizadas por pérdidas de identidad, máscara vacía o simultaneidad (acciones 3, 33, 34, 46, 78, 97 y 98). Todas quedan retenidas para pose. Se identificaron cruces de tracking en 254–262, máscaras vacías en el bloque 2112–2124 y pérdidas de pose durante intercambios simultáneos en 5162–5177. Se conservaron todos los IDs de `punch_head` y de `ambiguous`, sin fusionar acciones ni reconstruir cuadros ausentes.

El acumulado visual es **49/162: 26 candidatas, 23 retenidas, 0 aprobadas; quedan 113 ventanas**. Revisión y evidencia: `output/annotation_audits/volkanovski_holloway_ii/round1_refinement/visual_pose_review_batch_20261112.json` y `geometry_mask_visual_review.md`. No se modificaron anotaciones, tracking ni geometría/máscaras; `training_mask=false`, `training_ready=false`, sin entrenamiento.


### Avance 2026-11-12 — séptima tanda visual, secuencias con cambio de identidad

Se revisaron tres `punch_head` (ventanas 126, 141 y 142). Los tres se retienen: el actor queda `wrong_person` y enmascarado durante casi todo o todo el evento, y en 7313–7327 también falla la pose/identidad del rival. Se conservan separados los pares de puños simultáneos en 6729–6736 y los dos eventos que comparten el cuadro 7320; no se corrigen IDs por inferencia visual.

Avance acumulado: **52/162 ventanas revisadas, 26 candidatas, 26 retenidas, 0 aprobadas; quedan 110**. Evidencia y decisiones por ventana constan en el registro de pose y el reporte de máscaras. Anotaciones fuente, tracking y máscaras siguen sin cambios; no se activa `training_mask` ni se entrena.


### Avance 2026-11-12 — octava tanda visual, pares simultáneos

Se revisaron las ventanas 47, 77, 79 y 80. Se retienen las tres poses de `punch_head` por codo/muñeca incompletos o por huecos de identidad/máscara del oponente. La ventana 80 sigue como `ambiguous`, fuera de positivos. Se conservaron los solapes entre los golpes de ambos peleadores y los registros `ambiguous` como acciones separadas.

Acumulado visual: **56/162 ventanas, 26 candidatas, 30 retenidas, 0 aprobadas; restan 106**. Registro detallado: `output/annotation_audits/volkanovski_holloway_ii/round1_refinement/visual_pose_review_batch_20261112.json`; reporte visual: `output/annotation_audits/volkanovski_holloway_ii/round1_refinement/geometry_mask_visual_review.md`. No se cambiaron el JSON de acción, tracking ni las máscaras; `training_mask=false`, `training_ready=false`, sin entrenamiento.


### Avance 2026-11-12 — novena tanda visual, cruce simultáneo temprano

Se revisaron la ventana `ambiguous` 249–257 y los dos `punch_head` simultáneos de 569–583. Se mantienen las etiquetas e IDs fuente; los tres registros quedan sin pose de entrenamiento por máscara/identidad incompleta o falta de puntos de brazo.

Acumulado: **59/162 ventanas, 26 candidatas, 33 retenidas, 0 aprobadas; quedan 103**. Registro: `output/annotation_audits/volkanovski_holloway_ii/round1_refinement/visual_pose_review_batch_20261112.json`; reporte: `output/annotation_audits/volkanovski_holloway_ii/round1_refinement/geometry_mask_visual_review.md`. No se cambió el JSON de acciones, tracking ni máscaras; `training_mask=false`, `training_ready=false`.


### Avance 2026-11-12 — décima tanda visual, ventana 4

La ventana 4 queda retenida: identidades y máscaras de ambos peleadores están vacías en 263–267; solo vuelven a verificarse en 268–269. No se rellenaron poses ni se cambiaron anotaciones.

Punto de parada solicitado: **60/162 ventanas visualmente revisadas, 26 candidatas, 34 retenidas, 0 aprobadas; quedan 102**. El registro JSON y el reporte `geometry_mask_visual_review.md` reflejan el conteo. `training_mask=false`, `training_ready=false`, sin entrenamiento.


### Avance 2026-11-13 — undécima tanda visual

Se inspeccionaron las ventanas 7, 10, 12, 13 y 14. Las ventanas 10, 13 y 14 quedan como candidatas geométricas con los huecos por cuadro anotados; la ventana 7 continúa `ambiguous`, y la 12 se retiene por ausencia de ambas muñecas en la mayor parte del evento.

Total: **65/162 revisadas, 29 candidatas, 36 retenidas, 0 aprobadas; restan 97**. El registro JSON y el reporte de auditoría reflejan el avance. No se editaron las anotaciones de acción, identidades ni máscaras fuente; `training_mask=false` y no se entrenó.


### Avance 2026-11-13 — duodécima tanda visual

Se inspeccionaron las ventanas 16–20. La ambigua permanece excluida; tres `punch_head` se retienen por huecos de brazo; una queda como candidata geométrica del atacante con máscara del oponente vacía.

Avance: **70/162 revisadas, 30 candidatas, 40 retenidas, 0 aprobadas; quedan 92**. JSON y reporte visual actualizados. Las anotaciones de acción, identidad y geometría fuente permanecen intactas; no se habilitó `training_mask`.


### Avance 2026-11-13 — decimotercera tanda visual

Se inspeccionaron ocho ventanas, incluidas las dos etiquetas simultáneas de Holloway (puño y patada) en 1379–1381. Ambas se mantienen por separado; el puño queda retenido por falta de codo/muñeca. Dos etiquetas `ambiguous` siguen excluidas. Las demás poses `punch_head` se retienen por huecos críticos o máscara insuficiente.

Avance: **78/162 revisadas, 30 candidatas, 48 retenidas, 0 aprobadas; quedan 84**. El reporte y el registro JSON están actualizados; no se modificaron acciones, tracking ni geometría fuente.


### Avance 2026-11-13 — decimocuarta tanda visual

Se revisaron ocho ventanas. Se conservaron por separado los cruces de Holloway `kick_body`/`punch_head` (2563–2564) y los puños simultáneos de ambos peleadores (2567–2572), además del solape `punch_head`/`kick_leg` de Volkanovski (2659–2662). La mayoría de las poses queda retenida por falta de codo/muñeca; una ventana se mantiene como candidata del atacante con oponente incompleto.

Avance: **86/162 revisadas, 31 candidatas, 55 retenidas, 0 aprobadas; quedan 76**. Reporte y JSON actualizados. No se alteraron las anotaciones fuente, tracking o máscaras.


### Avance 2026-11-13 — decimoquinta tanda visual

Se revisaron diez ventanas (48–59 en el inventario; frames 2862–3341). Ocho quedaron como candidatas geométricas del atacante cuando el brazo de golpeo se conserva, aunque el brazo contrario tenga huecos; dos se retienen por falta del codo de golpeo o por seguir `ambiguous`. Se registraron explícitamente la patada de Volkanovski simultánea al puño de Holloway en 2966–2967, los puños solapados de Holloway en 3237–3245 y el puño/patada del mismo peleador en 3325–3328. Los huecos de tracking/identidad en 3244 y las articulaciones faltantes siguen sin interpolar.

Avance acumulado: **96/162 ventanas, 39 candidatas, 57 retenidas, 0 aprobadas; restan 66**. Registro JSON y reporte `geometry_mask_visual_review.md` actualizados. No se modificaron las anotaciones fuente, las decisiones de identidad ni `geometry_masks.npz`; `training_mask=false` y no se entrenó.


### Avance 2026-11-13 — decimosexta tanda visual

Se inspeccionaron diez eventos (61, 63, 65, 67, 68, 70, 72, 73, 74 y 76) con láminas de todos sus cuadros. Se anotaron por separado los golpes simultáneos de Holloway y Volkanovski en 3443–3448 y 3827–3836, los eventos solapados de Holloway en 3683–3685 y los dos puños que coinciden en 4001. Los casos con identidad rival `wrong_person`/`unresolved` y los cuadros sin articulaciones permanecen enmascarados. Seis ventanas son candidatas geométricas del atacante y cuatro quedan retenidas por ambigüedad o brazo de golpeo incompleto; ninguna se aprueba para entrenamiento.

Acumulado: **106/162 revisadas, 45 candidatas, 61 retenidas, 0 aprobadas; quedan 56**. Registro y reporte actualizados. No se modificaron anotaciones, identidad ni máscaras fuente; `training_mask=false` y no se entrenó.


### Avance 2026-11-13 — decimoséptima tanda visual

Se revisaron diez ventanas (81, 82, 85, 90, 91, 92, 93, 94, 96 y 99), inspeccionando todos los cuadros de cada evento. Se mantuvo `ambiguous` en las ventanas 82 y 90, donde también hay pose/identidad incompleta. Se conservaron por separado el intercambio simultáneo de puños 92/93 en 5057–5060 y el puño/patada de Volkanovski 94/95 en 5125. En los otros eventos se documentaron huecos de brazos contrarios, oclusión y pérdida temporal de articulaciones; las poses candidatas siguen sin aprobación para entrenamiento.

Avance: **116/162 revisadas, 53 candidatas, 63 retenidas, 0 aprobadas; quedan 46**. JSON y reporte actualizados; no se modificaron acción, identidad ni geometría fuente y `training_mask=false`.


### Avance 2026-11-13 — decimoctava tanda visual y punto de parada

Se revisaron las seis ventanas finales acordadas (100, 101, 102, 104, 105 y 106), inspeccionando todos los cuadros de cada evento. Se retuvieron el primer puño 101 por falta de su codo derecho de golpeo y la ventana 105 por `ambiguous`/`wrong_person` con máscara vacía. Se preservaron por separado los puños 101/102, el puño/patada de Volkanovski 102/103 y el intercambio opuesto de Holloway/Volkanovski 104/103. Ningún hueco se interpoló.

Punto de parada solicitado: **122/162 ventanas visualmente revisadas; 57 candidatas geométricas, 65 retenidas, 0 aprobadas; quedan 40**. La tanda nueva contiene exactamente 62 ventanas desde el punto inicial de 60/162. JSON y reporte visual están actualizados; anotaciones, identidad y máscaras fuente no se modificaron; `training_mask=false`, `training_ready=false`, sin entrenamiento.


## Cierre de auditoría visual de pose — 162/162 ventanas (2026-11-13)

- Se completó la revisión visual de las 40 ventanas pendientes; el total de la pasada queda en 162/162. Se inspeccionaron consecutivamente los cuadros de evento de cada ventana mediante hojas RGB con pose y máscara.
- Resultado acumulado tras la corrección posterior de la ventana 124: 82 candidatas geométricas, 80 retenidas por huecos de articulaciones, oclusión, identidad/tracking o etiqueta `ambiguous`; 0 aprobadas para entrenamiento.
- Se mantuvieron separados los pares simultáneos de ambos peleadores y las combinaciones de acciones del mismo peleador. Los detalles por ventana, cuadros, articulaciones ausentes y solapes están en `output/annotation_audits/volkanovski_holloway_ii/round1_refinement/visual_pose_review_batch_20261112.json` y el reporte `geometry_mask_visual_review.md`.
- No se modificaron las anotaciones, decisiones de identidad ni máscaras geométricas. `training_mask` sigue en falso para las 162 ventanas y `training_ready=false`; no se entrenó el modelo.

### Corrección de evidencia y validación posterior — ventana 124 (2026-11-13)

La hoja de revisión 124 etiquetó el primer mosaico como frame 6703, pero colocó las filas de pose 13402/13401 de frame 6700; eso creó una falsa asignación de Volkanovski al árbitro. Lo verifiqué contra `identity_decisions.json` y `geometry_masks.npz`: en el frame 6703 las referencias correctas son 13408 para Volkanovski y 13407 para Holloway, con ambas identidades verificadas y 17/17 puntos del atacante. La hoja alineada con los diez cuadros 6703–6712 es `output/annotation_audits/volkanovski_holloway_ii/round1_refinement/review_contact_sheets_20261113_correction/124_b1a5b47d_6703_6712_aligned.jpg`.

El hallazgo falso se retiró; la ventana 124 pasa de retenida a candidata geométrica del atacante. Los huecos del codo y muñeca derechos de Holloway se mantienen; no se inventaron puntos. No se cambiaron las etiquetas de acciones, el tracking, las decisiones de identidad ni las máscaras. El recuento vigente queda en **82 candidatas, 80 retenidas y 0 aprobadas**. `training_mask=false`.

Se ejecutó `scripts/annotation/validate_refinement_v4.py 1 --fight ii` con el cargador y extractor v4: **142 `model_smoke_pass`, 16 `ambiguous`, 4 `no_usable_attacker_during_action`**, sobre las 162 acciones. La comprobación técnica no es aprobación de entrenamiento; `training_ready=false` y no se entrenó. La anotación conserva su SHA-256 `37dc0b3adafad370b177d6cb07b8aa6feaaad35acfecdb661d69b1a504300cc5`; las decisiones de identidad y la máscara activa siguen con SHA `b3367141480d501e29879f641df2e0d24d00e92ad4eb53b1b49614bb96b0dd07` y `7afd08d15653d83b460c2b7ff3d5ae5654df7855665105dd25a81a2e0162fd31`, respectivamente.

**Siguiente etapa:** decidir explícitamente qué candidatas geométricas reciben aprobación de pose para el subconjunto de entrenamiento y registrar cada decisión. Hasta entonces no publicar este round en el corpus oficial ni activar `training_mask`.

### Revisión de preparación de las 82 candidatas — 2026-11-13

Se cruzaron las 82 candidatas con identidad, máscara y cuadros de evento. La auditoría anterior ya cubría visualmente todas las ventanas; en esta segunda pasada se revisaron otra vez los 17 casos raros o con huecos críticos. El informe reproducible es `output/annotation_audits/volkanovski_holloway_ii/round1_refinement/candidate_pose_readiness_review_20261113.md`; sus láminas están en `candidate_review_20261113/`.

Resultado de priorización: **58** con ambas identidades estables y cadena de golpe disponible; **13** con pose del atacante utilizable pero algún cuadro de identidad del rival dudoso; **11** que deben retenerse por pérdida de identidad/pose del atacante o huecos en la extremidad de golpe. Por clase, el orden es `punch_head` 40/7/5; `punch_body` 2/2/0; `kick_leg` 13/2/3; `kick_body` 2/1/3; `kick_head` 1/1/0 (prioridad A/condicional/retener). En dos condicionales el rival está mal identificado durante todo el evento (ventanas 84 y 127), por lo que no sirven como ejemplos pareados.

No se marcaron acciones como aprobadas. Las 82 conservan `training_approved=false`, `training_mask=false` y `training_ready=false`; anotaciones, identidad y máscaras siguen intactas. La recomendación es presentar las 58 de prioridad A para aprobación final, tratar las 13 condicionales por separado y mantener retenidas las 11 señaladas hasta resolver los huecos.

### Política permanente de limpieza de artefactos por round — 2026-11-16

Después de cerrar por completo la autoanotación y el refinamiento visual de un round, eliminar las hojas RGB renderizadas, overlays, crops, mosaicos/contact sheets, imágenes a resolución completa, renders de máscaras, PDFs ya entregados, scratch de validación/corpus, cachés temporales, inventarios exclusivos de esos renders y copias de respaldo `.pre_*` obsoletas. Confirmar rutas bajo el workspace antes de borrar y registrar fecha, conteos, bytes liberados y hashes en `output/annotation_audits/<pelea>/roundN_cleanup_YYYYMMDD.json`.

Conservar siempre el MP4 original, anotación JSON canónica, manifiesto compacto frame/hoja, tracking/pose fuente y metadatos, decisiones de identidad y exclusiones vigentes, NPZ final, reportes geométrico/v4, auditorías finales JSON/Markdown, conteos y registro de limpieza. No borrar etiquetas ni fuentes canónicas. Las rutas `evidence` que apuntaban a JPG purgados permanecen como referencias históricas; si se reabre el round, regenerar los JPG desde el video original y el manifiesto antes de usar una herramienta que los requiera. La purga no significa aprobación del dataset.

**Aplicación en Holloway II R1:** el 16-11-2026 se eliminaron 2.708 imágenes (hojas RGB y renders de revisión), ocho respaldos anteriores, un scratch de validación v4 y el inventario temporal de overlays; no había PDF de esta pelea. Se liberaron 1.635.879.630 bytes (1.560,1 MiB). Se preservaron el JSON de acciones (SHA-256 `37dc0b3adafad370b177d6cb07b8aa6feaaad35acfecdb661d69b1a504300cc5`), manifiesto RGB (SHA-256 `98334676d55e9e472f537805cc757d4e81b87f4eaba59fe6a18266759a927b82`), video original, poses/tracking, máscara final y auditorías. Registro: `output/annotation_audits/volkanovski_holloway_ii/round1_cleanup_20261116.json`.

**Continuación:** la siguiente pelea/round autorizada en el orden operativo es Volkanovski–Holloway II R2. Aún no hay anotación directa ni pose/tracking procesados para R2; preparar el video, contar cuadros/hojas y continuar en tandas con la revisión visual completa, anotando por separado acciones simultáneas. No inferir etiquetas con v4 ni entrenar como parte de la anotación.

## Cierre de anotación directa — Volkanovski–Holloway II R2 (2026-11-16)

Esta entrada **reemplaza el estado de continuación anterior** para el round 2. La anotación directa quedó completa: se revisaron las 538/538 hojas y los 8602 cuadros (índices 0–8601), sin huecos de cobertura. El registro de progreso está en `output/annotation_audits/volkanovski_holloway_ii/round2_progress.json` (revisión 490); las acciones canónicas están en `data/annotations/action_strikes_direct_v1/alexander_volkanovski_vs_max_holloway_ii_ufc_251__rXVF_mTnTbc__round2.json`.

Conteo final: 218 acciones — `punch_head` 127, `punch_body` 45, `kick_leg` 17, `kick_body` 19, `kick_head` 2 y `other_strike` 8. Se preservan 65 intervalos de acciones simultáneas; las tres parejas añadidas al cerrar las hojas 520–538 están en 7690–7712, 7790–7812 y 7876–7884, con cada peleador registrado como acción independiente. El contacto cercano de los cuadros 7415–7423 quedó como ambiguo y no se etiquetó como golpe por falta de evidencia visual suficiente.

La anotación del round está completa, pero **no está lista para entrenamiento**: los 218 registros aún tienen `track_slot` sin vincular y falta ejecutar el refinamiento post-autoanotación de poses/tracking, auditoría de identidad, geometría y máscaras, validación visual y validación con el cargador de v4. No se entrenó el modelo. Continuar con el plan `docs/Plan de refinamiento post Autoanotacion.md`; limpiar los artefactos temporales únicamente al concluir el refinamiento y preservar antes sus reportes finales.

## Refinamiento parcial y conservador — Volkanovski–Holloway II R2 (2026-11-17)

Se procesaron tracking y pose sobre los 8.602 cuadros (16.499 registros visibles; 16.218 poses válidas; 98,3 % de cobertura por ranura visible; CPU, 659,3 s). Esa cobertura no demuestra identidad física. La asociación global experimental por color/shorts se rechazó porque contradijo la evidencia entre ángulos; no se propagó identidad por `fighter_id`, `track_id` ni continuidad.

Se sustituyeron esas decisiones por 18 anclas visuales de cuadro único tomadas de las láminas de acciones 01–02. Las restantes 3.813 decisiones por peleadora (7.626 en total) quedaron `unresolved`, sin enlace de pose. El archivo `output/annotation_audits/volkanovski_holloway_ii/round2_refinement/identity_decisions.json` conserva líneas, ranuras, tracks y hashes de evidencia para las anclas. El JSON canónico de acciones no cambió.

Se regeneraron geometría y máscaras conservadoras: 218 acciones, 17 articulaciones, 0 ventanas con ambas identidades enlazadas durante todo el contexto y `training_mask=false` para todas. La prueba v4 quedó bloqueada con 218 `identity_unresolved`; no ejecutó un forward de modelo ni entrenamiento. La clase y simultaneidad se mantienen en 127 `punch_head`, 45 `punch_body`, 17 `kick_leg`, 19 `kick_body`, 2 `kick_head`, 8 `other_strike` y 65 intervalos simultáneos.

Reportes: `output/annotation_audits/volkanovski_holloway_ii/round2_refinement/round2_refinement_final.md` y `.json`. **R2 sigue sin estar listo para entrenamiento.** La revisión visual exhaustiva de las ventanas/contexto no se completó; por eso se retienen las hojas RGB y overlays para continuar, en vez de purgarlos. Se descartaron únicamente el script y el JSON de la heurística de color que se comprobó no fiable. Próximo paso: resolver visualmente las 3.813 decisiones restantes por peleadora, regenerar las máscaras y repetir la validación v4.

## Cierre de auditoría de identidad y validación técnica — Volkanovski–Holloway II R2 (2026-11-17)

Este cierre sustituye el punto de reanudación anterior de R2. El JSON RGB conserva la revisión 490 y sus 218 acciones. La auditoría de identidad cubrió **3.831/3.831 cuadros de contexto y 218/218 ventanas de acción**. Se descartaron referencias al árbitro y quedaron registradas las ausencias y correcciones de ranura. Una decisión de Volkanovski en el cuadro 2295 quedó sin resolver y enmascarada.

La prueba técnica sobre las máscaras vigentes obtuvo **91 ventanas con `model_smoke_pass` y 127 con `identity_unresolved`**. La segunda cifra expresa falta de enlace suficiente para el criterio técnico de la ventana completa, aunque sus cuadros se hayan revisado. El round sigue con `training_ready=false` y cero acciones aprobadas en `training_mask`. Si se autoriza preparar un corpus de este round, el trabajo pendiente es validar los ejemplos elegibles con el cargador real y, si se requiere recuperar ventanas excluidas, comprobar una política de máscaras parciales o reparar la pose con evidencia.

Se retiraron 3.640 derivados temporales (1.996,7 MiB). Se conservaron el video, la anotación, el manifiesto RGB, pose y tracking, las decisiones de identidad, las máscaras y los informes. Consultar `output/annotation_audits/volkanovski_holloway_ii/round2_refinement/` para `round2_refinement_final.md`, `v4_validation.json` y `round2_cleanup_20261117.json`. La evidencia borrada puede regenerarse con el video y manifiesto retenidos. El siguiente encargo se determina por la instrucción del usuario.

## Seguimiento: máscaras parciales explícitas para las 127 ventanas de R2 (2026-11-17)

Se cerró la validación técnica de las 127 ventanas que el criterio de enlace completo dejaba como `identity_unresolved`. No se inventaron identidades: `geometry_masks.npz` ahora añade `identity_verified_mask`, separado de `point_mask`. Cada cuadro-persona sin identidad verificada conserva la ranura con máscara falsa y coordenadas cero; la máscara de entrenamiento sigue falsa para las 218 acciones.

El validador ahora puede reconstruir su inventario a partir de la anotación canónica después de purgar los overlays. El modo estricto sigue reportando 91 ventanas con contexto completamente enlazado y 127 sin enlace completo. El modo `--allow-partial-identity` ejecutó el forward técnico del v4 con las 218 ventanas: 121 de las 127 restantes tenían pose verificada del atacante en parte del evento; seis conservaron al atacante completamente enmascarado durante el golpe. Esas seis no se cuentan como acciones utilizables. El pase demuestra compatibilidad técnica con máscaras por cuadro, no calidad predictiva ni aprobación de entrenamiento.

Conteo explícito de `identity_verified_mask` dentro de ventanas no-padding: 13.353 pares identidad-cuadro verificados de 14.610; 1.257 quedan enmascarados. Informe: `output/annotation_audits/volkanovski_holloway_ii/round2_refinement/v4_validation_masked_context.json`; resumen final: `round2_refinement_final.md` y `.json`. Scripts actualizados: `scripts/annotation/build_round2_refinement_masks.py` y `scripts/annotation/validate_refinement_v4.py`. R2 continúa con `training_ready=false`; no se entrenó.

## Avance — Volkanovski–Holloway II R5, hojas 145–160 (2026-11-17)

Se revisaron en RGB, en orden y cuadro por cuadro, las hojas 145–160 (frames 2304–2559; 256 cuadros). La anotación canónica está en `output/annotation_audits/volkanovski_holloway_ii/round5_direct_actions.json`, revisión 84. El siguiente punto es la hoja 161, frame 2560; acumulado 160/546 hojas y 2560/8722 cuadros. Progreso: `output/annotation_audits/volkanovski_holloway_ii/round5_progress.json`; reporte de tanda: `round5_145_160_reporte.md` y `.json` en la misma carpeta de auditoría.

Conteo acumulado: `punch_head` 44, `punch_body` 5, `kick_leg` 3, `kick_body` 6, `kick_head` 1, `other_strike` 3 y `ambiguous` 1 (63 registros). Hay 18 pares de intervalos solapados entre peleadores distintos, calculados con intersección de rangos inclusivos; esto cuenta solapamientos temporales, no necesariamente 18 intercambios únicos. En esta tanda se añadieron ataques simultáneos en los cruces de frames 2438–2444 y 2550–2559. El clinch de 2448–2463 quedó revisado; no se forzaron etiquetas cuando el movimiento de brazos no se distinguía de agarre/control.

El SHA-256 del MP4 coincide con el punto de progreso; el manifiesto confirma 8722 cuadros a 29.97002997 FPS y la evidencia de las 16 hojas está presente. El round sigue en anotación RGB incompleta; poses, tracking, refinamiento v4, limpieza y PDF no se han ejecutado. No entrenar ni declarar listo.

## Avance — Volkanovski–Holloway II R5, hojas 161–176 (2026-11-17)

Se revisaron consecutivamente las hojas 161–176 (frames 2560–2815; 256 cuadros). Se añadieron cinco secuencias: rodilla de Holloway al cuerpo (`other_strike`, 2560–2575), patada baja de Holloway (`kick_leg`, 2576–2581), respuesta de Volkanovski a la cabeza (`punch_head`, 2584–2591), ráfaga alta de Holloway (`punch_head`, 2722–2735) y golpe corto al cuerpo de Volkanovski (`punch_body`, 2740–2743). No se etiquetaron como golpes los contactos de control de manos/clinch revisados en 2664–2689 ni el marco de cabeza posterior.

El JSON canónico queda en revisión 90, con 68 acciones: `punch_head` 46, `punch_body` 6, `kick_leg` 4, `kick_body` 6, `kick_head` 1, `other_strike` 4 y `ambiguous` 1. Por peleador: Volkanovski 29, Holloway 39. Se mantienen 18 pares de intervalos simultáneos inclusivos; no aumentaron en esta tanda. Avance: 176/546 hojas (2816/8722 cuadros); reanudar en hoja 177, cuadro 2816. Reportes: `output/annotation_audits/volkanovski_holloway_ii/round5_161_176_reporte.md` y `.json`. RGB sigue incompleto; no hay PDF, refinamiento, limpieza ni entrenamiento.

## Avance — Volkanovski–Holloway II R5, hojas 177–192 (2026-11-17)

Se revisaron consecutivamente las hojas 177–192 (frames 2816–3071; 256 cuadros). Quedaron ocho secuencias: golpes a la cabeza de Volkanovski en 2864–2868 y Holloway en 2872–2876; un intercambio simultáneo de manos a la cabeza en 2916–2923; patada alta de Volkanovski (`kick_head`, 2924–2938); jab de Holloway (2964–2971), contra alta simultánea de Volkanovski (2970–2979) y patada al cuerpo simultánea de Holloway (2972–2983). No se anotaron los contactos de control de cabeza/manos previos al clinch como golpes.

En la revisión 101 se corrigió la atribución visual del jab de 2864–2868 a Volkanovski, se extendió el jab de Holloway hasta 2876 y se retiró el contacto 3052–3055, que corresponde a control de cabeza y no a golpe. El JSON canónico queda en revisión 101, con 76 acciones: `punch_head` 52, `punch_body` 6, `kick_leg` 4, `kick_body` 7, `kick_head` 2, `other_strike` 4 y `ambiguous` 1. Por peleador: Volkanovski 33, Holloway 43. Se mantienen 21 pares de intervalos simultáneos inclusivos, tres añadidos en esta tanda.

Avance: 192/546 hojas (3072/8722 cuadros); reanudar en hoja 193, cuadro 3072. Reportes: `output/annotation_audits/volkanovski_holloway_ii/round5_177_192_reporte.md` y `.json`. El round continúa incompleto; no hay PDF, refinamiento, limpieza ni entrenamiento.

## Avance — Volkanovski–Holloway II R5, hojas 193–208 (2026-11-17)

Se revisaron cuadro por cuadro las hojas 193–208 (frames 3072–3327; 256 cuadros) en RGB. Se añadieron 12 acciones: cinco golpes de mano entre frames 3148–3203, una patada baja de Holloway (3220–3235), cuatro golpes de mano del intercambio 3274–3292, una rodilla al cuerpo de Holloway (3296–3301) y un golpe alto simultáneo de Volkanovski (3296–3305). Los cuadros originales confirman la zona de impacto de la patada en la pierna; el contacto de mano extendida de 3204–3214 se dejó como tanteo/control.

El JSON canónico queda en revisión 114, con 88 acciones: `punch_head` 60, `punch_body` 8, `kick_leg` 5, `kick_body` 7, `kick_head` 2, `other_strike` 5 y `ambiguous` 1. Por peleador: Volkanovski 37, Holloway 51. Se conservan 24 pares de intervalos simultáneos inclusivos; tres pares se añadieron en esta tanda en 3278–3279, 3280–3282 y 3296–3301.

Avance: 208/546 hojas (3328/8722 cuadros); reanudar en hoja 209, cuadro 3328. Reportes: `output/annotation_audits/volkanovski_holloway_ii/round5_193_208_reporte.md` y `.json`. El round continúa incompleto; no hay PDF, refinamiento ni limpieza.
## Avance — Volkanovski–Holloway II R5, hojas 193–208 (2026-11-17)

Se revisaron cuadro por cuadro las hojas 193–208 (frames 3072–3327; 256 cuadros) en RGB. Se añadieron 12 acciones: cinco golpes de mano entre frames 3148–3203, una patada baja de Holloway (`kick_leg`, 3220–3235), cuatro golpes de mano del intercambio 3274–3292, una rodilla al cuerpo de Holloway (`other_strike`, 3296–3301) y un golpe alto simultáneo de Volkanovski (3296–3305). Los cuadros originales confirman la patada a la pierna; el contacto de mano extendida de 3204–3214 se dejó como tanteo/control.

La revisión 115, tras ampliar los cuadros originales, corrigió el golpe de Volkanovski en 3278–3282 de `punch_body` a `punch_head`: la trayectoria apunta a cabeza/guardia. El JSON canónico queda en revisión 115, con 88 acciones: `punch_head` 61, `punch_body` 7, `kick_leg` 5, `kick_body` 7, `kick_head` 2, `other_strike` 5 y `ambiguous` 1. Por peleador: Volkanovski 37, Holloway 51. Se conservan 24 pares de intervalos simultáneos inclusivos; tres pares añadidos en esta tanda: 3278–3279, 3280–3282 y 3296–3301.

Avance: 208/546 hojas (3328/8722 cuadros); reanudar en hoja 209, cuadro 3328. Reportes: `output/annotation_audits/volkanovski_holloway_ii/round5_193_208_reporte.md` y `.json`. El round continúa incompleto; no hay PDF, refinamiento ni limpieza.


## Avance — Volkanovski–Holloway II R5, hojas 209–224 (2026-11-17)

Se revisaron consecutivamente las hojas 209–224 (frames 3328–3583; 256 cuadros) en RGB. La secuencia ampliada de 3528–3583 permitió separar tanteos de golpes: en 3568–3577 se anotaron tres acciones, un golpe de Volkanovski al cuerpo (3568–3574), un golpe de Holloway a la cabeza (3570–3576) y otro golpe alto de Volkanovski (3572–3577). Se conservaron los solapes de ataques entre peleadores; no se etiquetaron como golpes los contactos de distancia y guardia previos.

El JSON canónico queda en revisión 119, con 91 acciones: `punch_head` 63, `punch_body` 8, `kick_leg` 5, `kick_body` 7, `kick_head` 2, `other_strike` 5 y `ambiguous` 1. Por peleador: Volkanovski 39, Holloway 52. Se conservan 26 pares de intervalos simultáneos inclusivos; dos pares se añadieron en esta tanda.

Avance: 224/546 hojas (3584/8722 cuadros); reanudar en hoja 225, cuadro 3584. Reportes: `output/annotation_audits/volkanovski_holloway_ii/round5_209_224_reporte.md` y `.json`. El round continúa incompleto; no hay PDF, refinamiento, limpieza ni entrenamiento.


## Avance — Volkanovski–Holloway II R5, hojas 225–240 (2026-11-17)

Se revisaron consecutivamente las hojas 225–240 (frames 3584–3839; 256 cuadros) en RGB. Se añadieron cinco acciones: golpe al cuerpo de Volkanovski (3664–3671), contra alta de Holloway (3672–3678), jab alto de Holloway (3796–3807), jab alto de respuesta de Volkanovski (3810–3815) y patada baja de Volkanovski (3816–3826). El contacto cercano de 3712–3728 se dejó fuera porque no se distingue con confianza un golpe del control de clinch. Las cinco acciones no crean pares con solape temporal inclusivo entre peleadores.

El JSON canónico queda en revisión 125, con 96 acciones: `punch_head` 66, `punch_body` 9, `kick_leg` 6, `kick_body` 7, `kick_head` 2, `other_strike` 5 y `ambiguous` 1. Por peleador: Volkanovski 42, Holloway 54. Se conservan 26 pares de intervalos simultáneos inclusivos; no se añadieron pares en este lote.

Avance: 240/546 hojas (3840/8722 cuadros); reanudar en hoja 241, cuadro 3840. Reportes: `output/annotation_audits/volkanovski_holloway_ii/round5_225_240_reporte.md` y `.json`. El round continúa incompleto; no hay PDF, refinamiento, limpieza ni entrenamiento.


## Avance — Volkanovski–Holloway II R5, hojas 241–256 (2026-11-17)

Se revisaron consecutivamente las hojas 241–256 (frames 3840–4095; 256 cuadros) en RGB. Se añadieron seis acciones: jab de Holloway a la cabeza (3844–3850), patada baja de Holloway (3848–3855), contra alta de Volkanovski (3856–3868), jab alto de Holloway (3964–3971), gancho alto de Volkanovski (3990–3995) y golpe al cuerpo de Holloway (3992–4000). Se conserva el par simultáneo del final, con solape inclusivo 3992–3995. La entrada de 4040–4072 se clasificó visualmente como clinch/agarre sin golpe claro y se excluyó.

El JSON canónico queda en revisión 132, con 102 acciones: `punch_head` 70, `punch_body` 10, `kick_leg` 7, `kick_body` 7, `kick_head` 2, `other_strike` 5 y `ambiguous` 1. Por peleador: Volkanovski 44, Holloway 58. Se conservan 27 pares simultáneos inclusivos; se añadió uno en esta tanda.

Avance: 256/546 hojas (4096/8722 cuadros); reanudar en hoja 257, cuadro 4096. Reportes: `output/annotation_audits/volkanovski_holloway_ii/round5_241_256_reporte.md` y `.json`. El round continúa incompleto; no hay PDF, refinamiento, limpieza ni entrenamiento.


## Avance — Volkanovski–Holloway II R5, hojas 257–272 (2026-11-17)

Se revisaron consecutivamente las hojas 257–272 (frames 4096–4351; 256 cuadros) en RGB. No se añadieron acciones: predominan desplazamientos, amagues y medición de distancia. El contacto de manos de 4288–4307 no presenta una trayectoria ofensiva clara y no se etiquetó como golpe.

El JSON canónico queda en revisión 133, con 102 acciones: `punch_head` 70, `punch_body` 10, `kick_leg` 7, `kick_body` 7, `kick_head` 2, `other_strike` 5 y `ambiguous` 1. Por peleador: Volkanovski 44, Holloway 58. Se mantienen 27 pares simultáneos inclusivos.

Avance: 272/546 hojas (4352/8722 cuadros); reanudar en hoja 273, cuadro 4352. Reportes: `output/annotation_audits/volkanovski_holloway_ii/round5_257_272_reporte.md` y `.json`. El round continúa incompleto; no hay PDF, refinamiento, limpieza ni entrenamiento.

## Avance — Volkanovski–Holloway II R5, hojas 273–288 (2026-11-17)

Se revisaron consecutivamente en RGB las hojas 273–288 (frames 4352–4607; 256 cuadros). Se añadieron siete acciones: un golpe al cuerpo y uno a la cabeza de Volkanovski en 4426–4438; un golpe alto de Volkanovski en 4472–4482; una rodilla al cuerpo de Volkanovski y un golpe alto de Holloway en simultáneo (4486–4500); y un golpe alto de cada peleador en intercambios separados (4538–4558). La secuencia de 4439–4471 se dejó como control/clinch sin nuevas trayectorias claras.

El JSON canónico queda en revisión 141, con 109 acciones: `punch_head` 75, `punch_body` 11, `kick_leg` 7, `kick_body` 7, `kick_head` 2, `other_strike` 6 y `ambiguous` 1. Por peleador: Volkanovski 49, Holloway 60. Se conservan 28 pares de solapes simultáneos inclusivos; uno se añadió en esta tanda.

Avance: 288/546 hojas (4608/8722 cuadros); reanudar en hoja 289, cuadro 4608. Reportes: `output/annotation_audits/volkanovski_holloway_ii/round5_273_288_reporte.md` y `.json`. El round continúa incompleto; no hay PDF, refinamiento, limpieza ni entrenamiento.

## Avance — Volkanovski–Holloway II R5, hojas 289–304 (2026-11-17)

Se revisaron consecutivamente en RGB las hojas 289–304 (frames 4608–4863; 256 cuadros). Se añadieron 12 acciones: golpes al cuerpo y a la cabeza en el cruce de 4651–4671; y dos cruces simultáneos de puños en 4801–4814, seguidos por tres jabs de Holloway a la guardia alta entre 4818–4839. Los amagues y la recuperación sin trayectoria nueva se excluyeron.

El JSON canónico queda en revisión 154, con 121 acciones: `punch_head` 83, `punch_body` 15, `kick_leg` 7, `kick_body` 7, `kick_head` 2, `other_strike` 6 y `ambiguous` 1. Por peleador: Volkanovski 53, Holloway 68. Se conservan 34 pares de solapes simultáneos inclusivos; 6 se añadieron en este lote.

Avance: 304/546 hojas (4864/8722 cuadros); reanudar en hoja 305, cuadro 4864. Reportes: `output/annotation_audits/volkanovski_holloway_ii/round5_289_304_reporte.md` y `.json`. El round continúa incompleto; no hay PDF, refinamiento, limpieza ni entrenamiento.

## Avance — Volkanovski–Holloway II R5, hojas 305–320 (2026-11-17)

Se revisaron las hojas RGB 305–320 (frames 4864–5119, 256 cuadros). El cruce de 4924–4948 produjo seis golpes individuales de puño, conservando tres cruces simultáneos por peleadora; en 5041–5057 se registró el golpe alto de entrada de Volkanovski y la contra de Holloway. También se anotó una patada de Holloway al cuerpo en 5115–5123. Para cerrar su límite se consultó la hoja 321 como contexto, pero esa hoja queda pendiente de revisión completa. Se descartaron guardias, amagues y desplazamientos sin ejecución clara.

El JSON canónico queda en revisión 164, con 130 acciones: `punch_head` 88, `punch_body` 18, `kick_leg` 7, `kick_body` 8, `kick_head` 2, `other_strike` 6 y `ambiguous` 1. Por peleador: Volkanovski 57, Holloway 73. Se conservan 39 pares de intervalos simultáneos inclusivos; cinco pares adicionales se originan en este lote.

Avance: 320/546 hojas (5120/8722 cuadros); reanudar en hoja 321, cuadro 5120. Reportes: `output/annotation_audits/volkanovski_holloway_ii/round5_305_320_reporte.md` y `.json`. El round continúa incompleto; no hay PDF, refinamiento, limpieza ni entrenamiento.

## Cierre RGB, refinamiento de identidad/poses y limpieza — Volkanovski–Holloway II R4 (2026-11-17)

Se completó de principio a fin el **Round 4** de **Alexander Volkanovski vs Max Holloway II (UFC 251)** (`data/splits/fights_remaining_mixed/alexander_volkanovski_vs_max_holloway_ii_ufc_251__rXVF_mTnTbc__round4.mp4`, SHA-256 `5783d1eff5883d498e07f0521ddc3368b17fe225b2a4ff27cf6df78708d040df`):

- **Anotación visual directa RGB:** **506/506 hojas RGB** (**8 091/8 091 cuadros**, `0–8090`, `29.97003 fps`, `269.97 s`), sin huecos. Revisión canónica **413** en `data/annotations/action_strikes_direct_v1/alexander_volkanovski_vs_max_holloway_ii_ufc_251__rXVF_mTnTbc__round4.json` (SHA-256 `12084ccdb7255f953d324b752c3f7ce57db42c6ba099e67ec661c43822f78ae0`): **197 acciones positivas** (`Alexander Volkanovski: 99`, `Max Holloway: 98` — `161 punch_head`, `15 kick_leg`, `11 kick_body`, `4 punch_body`, `3 kick_head`, `3 other_strike`), **29 pares simultáneos** (**50** acciones involucradas), **39** rangos `reviewed`, **35** rangos `ambiguous`, **142** `tracking_notes`. PDF clasificado entregado en `output/pdf/direct_actions/volkanovski_holloway_ii/round4_clasificado.pdf` (`54` páginas); reporte en `output/reports/direct_actions/volkanovski_holloway_ii/round4.md`.
- **Pose y tracking (CPU):** `481.23 s` tracking + `184.28 s` pose (`665.98 s` totales; `15 327` registros visibles y `14 957` con pose válida, `97.59 %` cobertura bruta de slot).
- **Auditoría visual de identidad y exclusiones:** **3 133/3 133** cuadros de contexto y **197/197** ventanas auditadas (`Volkanovski: 2 950 verified, 118 absent, 17 wrong_person, 1 duplicate, 47 unresolved`; `Holloway: 2 943 verified, 111 absent, 30 wrong_person, 2 duplicate, 47 unresolved`). Se corrigió `5846–5847` (`duplicate:1`), se marcaron `7025` y `7278–7281` como `unresolved` y se excluyeron `12` entradas (`34` articulaciones-cuadro) en `joint_exclusions.json`. `geometry_masks.npz` (`[197, 39, 2, 17, 2]`, SHA-256 `d9bd3e229a21f535385c818491273b667ebc6bd9f56709d88bb1b87278dc60e6`) deja **11 393/12 034** pares identidad-cuadro verificados y `training_mask=0/197`.
- **Validación técnica v4:** estricta (`v4_validation.json`) = **110** `model_smoke_pass`, **87** `identity_unresolved`; parcial con máscaras (`v4_validation_masked_context.json`) = **110** `model_smoke_pass`, **85** `masked_context_model_smoke_pass`, **1** `masked_no_usable_attacker_pose_during_action` (`f2198–2204`) y **1** `masked_no_verified_attacker_during_action` (`f7266–7269`). **`training_ready=false`; no se entrenó ni se publicaron ejemplos.**
- **Limpieza:** purgados **1 893 archivos** temporales (`1 063.7 MiB`) según `output/annotation_audits/volkanovski_holloway_ii/round4_refinement/round4_cleanup_20261117.json` y verificada la regeneración y validación v4 post-limpieza. Reportes finales: `output/annotation_audits/volkanovski_holloway_ii/round4_refinement/round4_refinement_final.md` y `.json`.



## Avance round 5 — Volkanovski–Holloway II (checkpoint)

Revisadas en RGB las hojas 321–352 (32 hojas; cuadros 5120–5631), revisión canónica 179. El lote añadió 14 acciones y dejó 144 acumuladas; siguiente hoja 353, cuadro 5632. Conteo acumulado: {"punch_head": 101, "punch_body": 19, "kick_leg": 7, "kick_body": 8, "kick_head": 2, "other_strike": 6, "ambiguous": 1}. Solapes simultáneos inclusivos acumulados: 44. Reportes: output/annotation_audits/volkanovski_holloway_ii/round5_321_352_reporte.md y .json. La anotación RGB sigue incompleta; tracking/poses, auditoría de identidad, máscaras/geometría, validación v4 y limpieza siguen pendientes.
## Punto de continuación: Volkanovski–Holloway II, round 5

Revisión RGB guardada hasta hoja 440/546 (cuadros 0–7039), revisión canónica 201. Continuar en hoja 441, cuadro 7040. Hay 160 registros: punch_head 113, punch_body 19, kick_leg 9, kick_body 8, kick_head 2, other_strike 8, ambiguous 1; 47 pares de acciones de distintos peleadores con intervalos solapados. Los lotes 353–440 constan en los reportes JSON round5_353_368, round5_369_384, round5_385_400, round5_401_416, round5_417_432 y round5_433_440. Falta terminar RGB, vincular y auditar tracking e identidad, poses, geometría y máscaras, validar con cargador v4 y limpiar temporales tras el cierre; no declarar listo para entrenamiento.


## Entrega pendiente del round 4 de Volkanovski vs. Holloway II (2026-11-19)

El usuario solicitó detener el trabajo y dejarlo preparado para otro agente. El round 4 continúa incompleto; no entrenar ni borrar sus materiales de revisión. El estado exacto, archivos, validaciones y comandos para retomar están en [HANDOFF-ROUND4-VOLKANOVSKI-HOLLOWAY-II.md](HANDOFF-ROUND4-VOLKANOVSKI-HOLLOWAY-II.md). Ese documento y los archivos de progreso del round prevalecen sobre cifras anteriores de esta sección.

## Cierre final de geometría punto por punto y limpieza — Volkanovski–Holloway II R4 rev 414 (2026-11-19)

Se completó el flujo de revisión visual de geometría pendiente del Round 4 (revisión canónica **414**, **195** acciones, `sha256: c603b7d64b2d64c0d422fb57c64746b5f40f9d12c1abfdbe0594e98997eee516`):
- Primera pasada completada en **251/251 hojas** (`3 102/3 102` cuadros, `geometry_next_sheet_index: null`) e inspección ampliada de **167/167 intervalos** (`0` pendientes, incluyendo `Volkanovski 5095–5103`, `Holloway 1044–1050` y la revisión visual de puntos reactivados tras reconstruir máscaras), sumando `3 176` entradas en `joint_exclusions.json`.
- Máscaras finales `geometry_masks.npz` (`[195, 39, 2, 17, 2]`, `sha256: 3a6d77d273251faa70a3cb7917c95ac12ec627c70af6a81b527fbb610640d9dc`): `12 086` apariciones de puntos excluidas y `30` reactivadas verificadas visualmente sobre `joint_review_base_masks_e49b...npz`; `point_mask = 153 776`, `frame_mask = 11 136`, `velocity_mask = 141 462`, `training_mask = 0`.
- Validación técnica v4 post-limpieza: estricta (`v4_validation.json`) = **110** `model_smoke_pass` y **85** `identity_unresolved`; con máscaras parciales (`v4_validation_masked_context.json`) = **110** `model_smoke_pass`, **80** `masked_context_model_smoke_pass` (**190/195** utilizables) y **5** `masked_no_usable_attacker_pose_during_action` (`06c5101a`, `99d7de8a`, `6bb0611d`, `51e51970`, `179d6d92`).
- Limpieza (`round4_cleanup_20261119.json`): purgados **644 archivos** (`318.4 MiB`) de `joint_review_overlays/`, `joint_details/`, `discrepancy_review/` y `overlay_inventory.json`. `training_ready=false`, `real_loader_validated=false`; no se entrenó ni se generó nuevo PDF. Ver `output/annotation_audits/volkanovski_holloway_ii/round4_refinement/round4_refinement_final.md` y `.json`.



## Limpieza de Volkanovski–Holloway II y estado local de R5 (2026-11-19)

Por solicitud del usuario se retiraron los PDF de revisión de R3 y R4 y el render obsoleto `round5_refinement/masked_overlays` (máscara base `b422...`, distinta de la vigente). Se eliminaron 555 archivos y se liberaron 330,82 MiB. Registro: `output/annotation_audits/volkanovski_holloway_ii/cleanup_20261119_user_parcial.json`; incluye hashes de 30 fuentes conservadas. El estado local de R5 todavía indica revisión de articulaciones incompleta: 174/258 hojas, 2285/3325 cuadros de contexto y 80 intervalos pendientes. Se conservan sus hojas RGB, overlays de identidad, hojas de revisión y detalles para no interrumpir el trabajo. No se entrenó ni se cambió la aprobación para v4.
