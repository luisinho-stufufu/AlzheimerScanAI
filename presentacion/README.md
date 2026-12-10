# Material de presentación

## Presentación de 10 minutos

- `AlzheimerScanAI_10min.pptx`: deck de nueve diapositivas en inglés, duración
  prevista 9:40.
- `AlzheimerScanAI_10min.pdf`: copia exportada para uso local.
- `Guion_10min.md`: notas en español por diapositiva, tiempos y preparación de
  la demo.
- `build_10min_deck.py`: genera el gráfico de métricas y el PPTX usando los
  resultados documentados y las figuras Grad-CAM de Validation.
- `figuras/result_metrics_10min.png`: gráfico con etiquetas en inglés; métricas
  de Validation y Test del informe 004.
- `requirements.txt`: dependencia adicional para construir el PPTX.

Para regenerar con el entorno del proyecto:

```bash
.venv/bin/python -m pip install -r presentacion/requirements.txt
.venv/bin/python presentacion/build_10min_deck.py
libreoffice --headless --convert-to pdf --outdir presentacion \
  presentacion/AlzheimerScanAI_10min.pptx
```

La presentación usa el checkpoint/umbral del informe
`informes/004_final_evaluation_2026-11-21.md` y los ejemplos Grad-CAM
`layer3` de Validation descritos en el informe 005. No reporta métricas nuevas.
El Test ya se evaluó una vez; no se reutiliza para seleccionar decisiones.

El PPTX y PDF incluyen imágenes derivadas de MRI de Validation. Mantener esos
artefactos en almacenamiento autorizado del proyecto y no enviarlos a modelos
o servicios externos sin autorización.

## Figuras y material de referencia

`figuras/` conserva diagramas SVG, gráficas experimentales y los ejemplos
Grad-CAM de Validation. `informes/` contiene copias de los informes 004 y 005.
`PresentacionProyecto.md` es un guion de referencia más extenso; puede incluir
detalles históricos que no aparecen en la charla breve.

Figuras reutilizables incluyen `dataset_journey.svg`,
`binary_split_distribution.svg`, `3d_experiment_pipeline.svg`,
`figuras/experimentos/001_3d_augmentation_comparison.png` y los ejemplos de
`figuras/gradcam/layer2/`, `layer3/` y `layer4/`. Revisar el texto y su vigencia
antes de reutilizar figuras históricas: `data_preparation_pipeline.svg` aún
contiene una nota antigua sobre métricas y `final_project_vision.svg` presenta
el chatbot como trabajo futuro.

## Cautelas

- El problema modelado es CDR 0 frente a CDR > 0; CDR ausente no equivale a
  control sano y CDR > 0 no confirma por sí solo una etiología.
- Los resultados son de una cohorte pequeña y una partición interna; no
  acreditan generalización externa.
- Grad-CAM es saliencia exploratoria; interpolar el mapa no añade detalle.
- El resumen regional de CAM es descriptivo, no localización anatómica
  validada.
