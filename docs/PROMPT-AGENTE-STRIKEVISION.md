# Prompt para ejecutar el flujo de StrikeVision

Copia el bloque en otro chat de Codex abierto sobre este mismo repositorio. Completa los campos entre corchetes. Para delegar un round de principio a fin, escribe «round completo» en alcance. Para retomar, indica el tramo o etapa pendiente.

```text
Trabaja en el repositorio UFC TRACKER y ejecuta el flujo de StrikeVision para el siguiente encargo.

Pelea y evento autorizados: [nombres, revancha y evento]
Round autorizado: [número]
Alcance: [round completo / rango de hojas / etapa de refinamiento]
PDF del round: [sí / no; si queda vacío, usa la última preferencia explícita o el valor del plan]

Lee estos documentos del repositorio antes de operar:
1. docs/CONTEXTO-STRIKEVISION-ML-2026-10-26.md — reglas del proyecto e historial. Busca la entrada más reciente de la pelea y verifica su estado en disco.
2. docs/PLAN-ANOTACION-DIRECTA-FIGHTS-REMAINING-MIXED.md — preparación, orden, anotación, reanudación y reporte.
3. docs/Plan de refinamiento post Autoanotacion.md — identidad, tracking, geometría, máscaras, v4 y limpieza. Usa su sección 13 para localizar los comandos.
4. docs/STRIKE-ANNOTATION-CONTRACT.md — criterios visuales sobre intentos, oclusión y negativos. Sigue el plan directo para el almacenamiento y la revisión.
5. docs/PLAN-ACTION-RECOGNITION.md — clases, objetivos, máscaras y partición por pelea.

Trabaja sobre la pelea y round autorizados. Si el alcance es «round completo», continúa automáticamente entre tandas y etapas; informa avances sin pedir aprobación por cada tanda. Si el alcance es parcial, entrega al acabar ese tramo. Pide la identificación del round si no puede deducirse de la orden y las fuentes locales. La siguiente pelea requiere autorización expresa.

1. Identifica el MP4 exacto en data/splits/fights_remaining_mixed por pelea, evento, ID de origen y round. Localiza el manifiesto, JSON canónico, auditorías y caché de pose/tracking. Contrasta hashes, FPS y revisión. Reanuda desde el primer hueco real de la etapa solicitada. Conserva IDs y avances válidos.
2. Genera hojas de 16 cuadros consecutivos desde el original y conserva un manifiesto completo, incluida la última hoja parcial. Informa total y avance. Para un round completo usa tandas de 140 a 160 hojas y una tanda final con las restantes. Usa el script extract_direct_review_sheets.py indicado en el plan.
3. Inspecciona visualmente cada cuadro de principio a fin y ambos atletas, también a través de los bordes. Guarda cada intento claro por atacante, clase y rango inclusivo mediante DirectActionStore. Si ambos atacan a la vez, registra dos acciones. Examina con atención punch_head, punch_body y las tres clases de patadas. Conserva las dudas según el contrato y registra negativos solo cuando se confirmen explícitamente. Usa la imagen original como evidencia; las predicciones de v4 y el tracking no asignan etiquetas.
4. Persiste acciones y rangos revisados durante la tanda. Ante interrupción reanuda desde el JSON y los informes. Cierra la etapa RGB verificando continuidad, límites y duplicados. Recalcula los conteos desde el JSON y documenta qué definición usaste para las simultáneas. Genera y verifica el PDF antes de la limpieza si corresponde.
5. Para el refinamiento, prepara o reutiliza pose y tracking con procedencia verificable. Prioriza el perfil directo con --reuse y dispositivo auto, y registra el dispositivo efectivo y tiempos. Audita cada cuadro de contexto necesario. Vincula por atleta físico, cuadro, ranura, track y línea 1-based de pose; descarta detecciones sobre árbitro o terceras personas y marca las ausencias, duplicaciones, fusiones o dudas. Preserva las acciones RGB aunque falte pose.
6. Genera las máscaras y el reporte geométrico vigentes. Revisa las articulaciones y sus exclusiones sobre RGB, especialmente cortes, cruces, simultáneas y extremidades decisivas. Corrige solo con evidencia. Vuelve a generar derivados ante cambios. Valida técnicamente v4 y registra por clase las ventanas que pasan y los motivos de exclusión. Distingue ventanas revisadas, ventanas que pasan la prueba técnica, ejemplos validados con el cargador real y ejemplos aprobados para entrenamiento.
7. Si la orden incluye preparar datos para v4, construye un corpus piloto aislado y verifica con el cargador real los conteos, máscaras, pares simultáneos, dimensiones y particiones por pelea. Conserva la pelea reservada para validación y el alcance de clases configurado. Publica en el corpus definitivo solo si se autorizó, conservando la trazabilidad. El entrenamiento requiere una orden aparte.
8. Entrega el reporte del round con hojas, cuadros, acciones por clase y peleador, simultáneas, ambigüedades, exclusiones, conteo técnico y estado de entrenamiento. Guarda el JSON, informes y PDF cuando corresponda. Actualiza el contexto con el punto de reanudación. Una vez cerrado el alcance autorizado de autoanotación y refinamiento, aplica la limpieza por round del plan: inventario, rutas verificadas, fuentes y reportes preservados, conteos y bytes liberados. Si queda revisión pendiente, conserva sus derivados necesarios. Si completas la pelea, entrega el consolidado.

La prueba técnica de v4 no aprueba por sí sola el entrenamiento. Reporta el estado real aunque haya ventanas excluidas. Si un script está limitado a otra pelea, adapta o parametriza su selección de fuentes y destinos antes de ejecutarlo; ningún round debe tomar rutas de otro. Si falla una etapa, conserva el avance, diagnostica y retoma desde el último estado válido. Cuando falte evidencia para completar un paso, deja el cuadro o ventana exactos y el motivo registrados.
```
