# Hoja de ruta

Este plan es para continuar el prototipo en sesiones posteriores. Mantener el
alcance de apoyo a investigación; no presentar el clasificador como diagnóstico
autónomo de Alzheimer.

## Fase 1 — Baseline 3D y resultados iniciales

**Estado: cerrada para la presentación inicial.**

- ResNet18 3D con `zscore_clip`, augmentation `light` solo en Train, checkpoint
  seleccionado en Validation y umbral congelado `0.42147454619407654`.
- Evaluación interna de Test ya realizada una vez (34 sujetos); no repetirla ni
  usarla para elegir nuevas variantes.
- Grad-CAM exploratorio para las capas `layer2`, `layer3` y `layer4`, con dos
  ejemplos fijos de Validation. Para la presentación se prefiere visualmente
  `layer3` en el plano axial; esto no es una conclusión de mayor fidelidad.
- Resultados y limitaciones en
  [`experiments/004_final_evaluation_2026-11-21.md`](experiments/004_final_evaluation_2026-11-21.md)
  y [`experiments/005_gradcam_demo_2026-11-22.md`](experiments/005_gradcam_demo_2026-11-22.md).

## Fase 2 — Chatbot explicativo del baseline

**Estado: demo local con modo guardado y flujo de inferencia 3D en vivo.**

1. Leer `PROJECT_CONTEXT.md`, `PROJECT_STATUS.md` y
   [`chatbot_prompt.md`](chatbot_prompt.md).
2. Definir un esquema versionado que contenga solo ID/version del modelo,
   tarea, clase, score sigmoid sin calibrar, umbral y disponibilidad/referencia
   de Grad-CAM. Validar tipos, rangos y coherencia de clase y umbral en el
   servidor.
3. La UI conserva dos predicciones y figuras `layer3` precomputadas de
   Validation. Añade un flujo de inferencia que admite un MRI de Test preparado
   desde carpetas numeradas `demo/subjects/subject_NNN` o una carga manual de
   T1, máscara alineada y, opcionalmente, `aseg.mgz`; requiere el
   dataset/checkpoint para selección Test y
   aplica el pipeline congelado. Las carpetas son symlinks locales generados
   por `src.data.prepare_demo_subjects`, no copias versionadas. No calcula
   métricas ni muestra etiquetas Test. Cuando se carga `aseg`, permite
   visualizar contornos anatómicos y agrega Grad-CAM por estructura de forma
   descriptiva, sin interpretar esas cantidades como hallazgos.
4. Probar datos ausentes/inválidos, umbrales incoherentes, solicitudes de
   diagnóstico o tratamiento, preguntas sobre hallazgos no presentes e intentos
   de ignorar las instrucciones. Validar el formato de salida y usar una
   respuesta fija si falla. No prometer cero alucinaciones.
5. Si vuelve a montarse el dataset, ampliar la demo a más ejemplos de Validation
   y calcular mapas por sujeto; permitir navegación axial y vistas/capas
   alternativas. Mantener el ground truth separado de la explicación del modelo.
6. El adaptador opcional de LLM local ya está implementado para Ollama,
   incluyendo recuperación de fragmentos curados, citas y validación de salida.
   Ollama 0.40.19 y `qwen2.5:3b` están instalados en el usuario de este equipo;
   una respuesta real pasó el adaptador y Streamlit. El modo determinista sigue
   por defecto. El LLM recibe resultados validados, resumen regional agregado
   y texto, no imágenes, volúmenes de segmentación ni identificadores.
   Pendiente: probar respuestas variadas, abstenciones y
   prompt injection antes de demo. No inferir regiones afectadas desde una
   figura Grad-CAM.
7. Preferir procesamiento local y no registrar MRI, identificadores ni
   conversaciones que contengan información sensible.

**Criterio de cierre:** demo que explica fielmente campos validados, declara
explícitamente lo que no sabe y pasa las pruebas adversas documentadas. El LLM
es opcional si la plantilla determinista basta.

## Fase 3 — Comparación de mecanismos de atención

**Estado: futura; no empezar hasta fijar el protocolo.**

1. Mantener el checkpoint y los resultados actuales como baseline inmutable.
2. Elegir una sola variante 3D de atención para una comparación acotada; no
   cambiar al mismo tiempo resolución, normalización, augmentation ni
   entrenamiento.
3. Comparar baseline y variante con los mismos folds `StratifiedGroupKFold`
   por participante, configuración, criterio de selección y varias semillas.
   Ajustar cualquier parámetro solo dentro del Train de cada fold.
4. Reportar métricas por fold/semilla, variabilidad, tiempo y memoria; no
   seleccionar una variante por una figura Grad-CAM visualmente atractiva.
5. Usar Validation solo como parte del desarrollo y declarar esa reutilización.
   **No volver a evaluar el Test ya consumido.** Una afirmación independiente
   requeriría una cohorte externa o un conjunto realmente nuevo y bloqueado.

## Fase 4 — Viabilidad de VLM (opcional)

**Estado: exploración futura, no requisito de la demo.**

- Tratar VLM como una pregunta de investigación separada, no como una capa de
  chatbot ni una sustitución directa del clasificador.
- Antes de implementarlo, definir datos pareados MRI-texto disponibles,
  tamaño/alcance del modelo, privacidad, cómputo y evaluación. Verificar que
  sus entradas y preentrenamiento sean compatibles con MRI 3D; no asumir que
  un modelo visual 2D o un texto generado ofrece evidencia médica.
- Comparar contra el baseline con un protocolo independiente y salvaguardas
  equivalentes; mantener CDR distinto de diagnóstico de Alzheimer.

## Continuidad entre sesiones

- Leer primero `PROJECT_CONTEXT.md` y `PROJECT_STATUS.md`.
- Actualizar `PROJECT_STATUS.md` y `changes/README.md` al cerrar cada tarea.
- No afirmar métricas que no se hayan obtenido ejecutando el experimento.
- No usar Test para seleccionar modelos, umbrales, capas o ejemplos.
