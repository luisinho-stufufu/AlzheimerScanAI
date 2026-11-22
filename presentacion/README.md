# Material de presentación

Esta carpeta es una copia autocontenida para preparar y modificar la
presentación sin depender de otros directorios del repositorio.

## Estado actualizado — 2026-11-22

- Evaluación final inicial: Test ROC-AUC 0.7500, 34 sujetos. Test ya se usó;
  no debe reutilizarse para reajustar el modelo.
- Comparación Grad-CAM `layer2`/`layer3`/`layer4` para dos ejemplos de
  Validation, sobre las MRI nativas con cortes comunes. Se añadió una prueba
  limitada de estabilidad al ruido; los mapas siguen siendo exploratorios y
  los scores sigmoidales no están calibrados.
- El guion y los informes 004/005 se actualizaron con los resultados y límites.

## Contenido

- `PresentacionProyecto.md`: guion completo en español, con explicaciones
  técnicas y no técnicas, cifras, argumentos, limitaciones y roadmap. Los
  enlaces a las figuras son relativos y funcionan desde esta carpeta.
- `figuras/`: copias actualizadas de diagramas SVG y seis mapas Grad-CAM
  (dos sujetos y tres capas).
- `informes/`: copias del informe de evaluación final y de la demo Grad-CAM.
- `figuras/experimentos/`: copias de las figuras de resultados exploratorios,
  incluidas las curvas de entrenamiento y el resumen comparativo.

Los SVG son vectores y se pueden insertar o editar con PowerPoint reciente,
Inkscape, Illustrator u otro editor compatible. Las gráficas PNG se pueden
insertar directamente; para cambiarlas, edita el experimento/código fuente y
vuelve a generarlas.

## Figuras recomendadas para la presentación

1. `figuras/CDR_distribution.svg`: distribución original de CDR.
2. `figuras/dataset_journey.svg`: de 416 sujetos de referencia a 226 elegibles
   y la división en particiones.
3. `figuras/binary_split_distribution.svg`: clases en Train, Validation y
   Test.
4. `figuras/data_preparation_pipeline.svg`: preparación, normalización sin
   fuga de información, entrada 3D y evaluación.
5. `figuras/experimentos/005_experiment_results_summary.svg`: resumen de
   experimentos y sus métricas exploratorias.
6. `figuras/experimentos/001_3d_augmentation_comparison.png`: comparación de
   augmentation para dos semillas.
7. `figuras/project_phases.svg`: evaluación y demo Grad-CAM completadas; LLM
   y otras mejoras quedan como trabajo futuro.
8. `figuras/gradcam/layer2/`: Grad-CAM de Validation en la capa `layer2`
   (mapa 16³), para los mismos sujetos/cortes que en las otras capas.
9. `figuras/gradcam/layer3/` y `figuras/gradcam/layer4/`: mapas de 8³ y 4³
   respectivamente; la interpolación a la MRI nativa no añade detalle.
10. `figuras/final_project_vision.svg`: demo Grad-CAM existente y asistente
    lingüístico futuro con límites y salvaguardas.

`figuras/3d_experiment_pipeline.svg` ofrece otra vista general. Las curvas de
`001_baseline_pilot_curves.png` corresponden a un piloto inicial supersedido:
ese protocolo incluía intensidad fuera de la máscara y no debe presentarse
como comparación válida de rendimiento. Está incluido solo para conservar el
registro histórico; si se muestra, debe identificarse explícitamente como
obsoleto/no comparable.

## Cautelas para las diapositivas

- Los picos de CV son exploratorios. La evaluación final en Test obtuvo
  ROC-AUC 0.7500 y otras métricas para 34 sujetos; no es validación externa.
- El checkpoint y umbral se eligieron con Validation; el Test ya se evaluó una
  vez y no debe reutilizarse para selección.
- El último estado remoto del Sweep W&B no se ha consultado; verifica antes
  de reanudarlo para evitar agentes duplicados.
- La tarea es CDR 0 frente a CDR > 0. CDR no confirma por sí solo Alzheimer y
  las etiquetas ausentes no representan controles sanos.
- Grad-CAM se muestra como saliencia exploratoria; interpolar a la cuadrícula
  MRI nativa no recupera detalle, ni es localización clínica o evidencia de
  que una región esté afectada.
- El chatbot/LLM aún no está implementado; debe explicar salidas estructuradas
  sin diagnosticar ni inventar hallazgos.

Para actualizar los datos o las figuras, contrasta primero las fuentes del
proyecto: `docs/experiments/001_normalization_comparison.md`,
`docs/experiments/004_final_evaluation_2026-11-21.md`,
`docs/experiments/005_gradcam_demo_2026-11-22.md`,
`docs/PROJECT_STATUS.md` y `docs/PresentacionProyecto.md`.
