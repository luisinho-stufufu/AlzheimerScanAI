# Guion de presentación — 10 minutos

La presentación tiene nueve diapositivas y dura aproximadamente **9:40**. Las
notas siguientes orientan la exposición; no hace falta leerlas literalmente.

## 1. De una MRI 3D al resultado explicable — 0:30

Presentar el objetivo: construir un prototipo local que reciba una MRI T1
completa, prediga la categoría de CDR definida para el estudio y permita
inspeccionar la salida con Grad-CAM y una interfaz conversacional. La imagen es
un ejemplo de Validation, no una prueba clínica.

## 2. De 416 sujetos a 226 MRI utilizables — 1:15

OASIS-1 parte de 416 sujetos basales. En 181 no había CDR registrado; esos
casos quedan desconocidos, no se convierten en controles. De los 235 con CDR,
nueve no tenían T1 procesado disponible localmente. La cohorte preparada tiene
226 personas: 133 con CDR 0 y 93 con CDR mayor que 0. La tarea agrupa 0.5, 1 y
2 en una sola clase positiva. El reparto por persona es Train 158, Validation
34 y Test 34.

## 3. El reto de preparación — 1:10

El control de calidad encontró intensidad no nula fuera de la máscara en los
158 sujetos de Train. `brainmask.mgz` no se trató como una máscara binaria por
su nombre: se generó una máscara explícita y se puso el fondo a cero. La
normalización `zscore_clip` aplica clipping P1/P99 y estadísticas aprendidas
solo con Train; después cada volumen completo se lleva a 64³. Las visitas se
mantienen agrupadas por sujeto para evitar fuga entre particiones.

## 4. Elección del modelo — 1:20

La red recibe los voxels del volumen 3D; los tres cortes que se enseñan son
vistas de control, no tres ejemplos de entrada. ResNet18 3D se priorizó tras
comparaciones controladas con DenseNet121, variantes de preprocesamiento,
regularización, resolución y semillas. La selección de checkpoint se hizo con
ROC-AUC de Validation y el umbral con Youden J en la misma partición. No se
presenta esta elección como una comparación universal entre arquitecturas.

## 5. Resultados — 1:00

Validation obtuvo ROC-AUC 0,7893, sensibilidad 0,7143 y especificidad 0,9000
al umbral seleccionado. Test se evaluó una sola vez: ROC-AUC 0,7500,
sensibilidad 0,5714 y especificidad 0,8500; 25 de 34 decisiones coinciden con
la etiqueta. La muestra es pequeña y estas cifras tienen incertidumbre; no
volver a usar Test para ajustar el umbral o seleccionar variantes.

## 6. Grad-CAM — 1:05

Enseñar los dos mapas `layer3` de Validation. El de la izquierda es un falso
positivo: CDR 0 real y score 0,4976, por encima del umbral 0,4215. El ejemplo
derecho tiene CDR > 0 y score 0,9597. La resolución de activación es 8³ y se
interpola para superponerla en la MRI nativa. Esto facilita la inspección, pero
no recupera detalle espacial ni demuestra que una región esté alterada. La
segmentación FreeSurfer de la demo da contexto anatómico; la media de CAM por
estructura es descriptiva, no validación de localización.

## 7. Interfaz — 0:55

La interfaz conecta entrada de MRI, inferencia 3D y visualización. Para
segmentación FreeSurfer se puede activar `aseg` y elegir contornos; si está
alineada, también se calcula un resumen regional. El asistente local puede
explicar el score, umbral y resumen disponibles. No ve la MRI ni la
segmentación; recibe datos estructurados y el texto de la pregunta.

## 8. Demostración en directo — 1:45

1. Abrir la app y elegir **Live 3D MRI inference**.
2. Seleccionar Test subject #1 si la unidad de datos está montada y las
   carpetas demo están actualizadas; si no, cargar un T1 y máscara alineada.
3. Ejecutar predicción y Grad-CAM; señalar score, umbral y diferencia entre
   score y decisión.
4. Si hay `aseg.mgz`, activar contornos y mostrar el resumen por estructura.
5. Activar el LLM local, preguntar por qué se asignó la clase y qué no se puede
   inferir. Comparar la explicación con los datos visibles.

La lista completa de preguntas está en `demo/demo_questions.txt`. Antes de
presentar, comprobar que el disco esté montado, generar enlaces locales de
sujetos Test con `.venv/bin/python -m src.data.prepare_demo_subjects`, iniciar
`ollama serve` y `qwen2.5:3b`, y abrir la app con
`.venv/bin/streamlit run src/chatbot_app.py`. Si falla el modelo local o no
hay datos, utilizar los ejemplos guardados de Validation y el modo
determinista.

## 9. Cierre — 0:40

Resumir el resultado: pipeline 3D reproducible, evaluación interna reservada,
saliencia visual y demo local. Los siguientes pasos son estudiar
sistemáticamente las respuestas del chat, ampliar la muestra y validar en otra
cohorte. Cerrar enfatizando que una predicción interpretable sigue siendo una
predicción que debe evaluarse, no una explicación causal.
