# Evaluación final del candidato 3D — 2026-11-21

## Resumen

Se completó una tercera réplica de CV agrupada por sujeto, se entrenó el
candidato con todo Train y se seleccionaron checkpoint y umbral con Validation.
Después se ejecutó Test una sola vez, con las decisiones congeladas. La tarea
es clasificar `CDR = 0` frente a `CDR > 0`; no diagnostica Alzheimer.

## Datos y protocolo

- OASIS-1 preparado: Train 158 sujetos, Validation 34 y Test 34; las
  particiones son disjuntas por participante. Train contiene 93 sujetos CDR 0
  y 65 CDR > 0.
- Entrada del modelo: volumen MRI T1 3D completo redimensionado a 64³; los
  tres planos se usan para QC visual, no como tres ejemplos separados.
- Preprocesamiento `zscore_clip`: clipping P1/P99 y estadísticas globales
  ajustados solo con Train. Para el entrenamiento final, límites
  `(13.0, 112.0)`, media `68.0451`, desviación estándar `29.8796`.
- Modelo ResNet18 3D; AdamW, LR `1.412560273897142e-4`, weight decay `0.001`,
  dropout `0.2`, batch size 1, 12 épocas, `pos_weight = 93/65`, augmentation
  `light` solo para Train, seed de modelo 44 y seed de augmentation 10042.
- La búsqueda y las tres semillas de réplica utilizaron folds agrupados
  idénticos (`fold_seed=42`), únicamente con la partición Train. Preprocesamiento
  ajustado dentro del Train de cada fold.

## Réplica adicional de CV

Se repitió el líder del Sweep con `model_seed=44`, sin W&B. La AUC reportada es
el máximo de AUC media entre folds y épocas; no es una estimación independiente
de generalización.

| Model seed | Máxima AUC CV | Época máxima |
|---:|---:|---:|
| 42 | 0.76847 | según el run del Sweep |
| 43 | 0.74536 | según la réplica registrada |
| 44 | 0.75490 | 6 |

La réplica seed 44 terminó con AUC CV 0.73656 en la época 12. La variación entre
semillas aconseja cautela: el candidato se conserva para el cierre experimental,
pero no se considera estable ni validado clínicamente.

Artefactos locales de la réplica:
`outputs/cross_validation/ResNet18_zscore_clip_20261121T082959401816Z/`

## Entrenamiento final y selección en Validation

Se reentrenó con los 158 sujetos de Train. Validation seleccionó el checkpoint
con mayor ROC-AUC: época 11 de 12, ROC-AUC `0.78929`. El último epoch obtuvo
`0.78571`; se conservó el checkpoint de la época 11.

El umbral operativo se seleccionó en Validation maximizando Youden J
(`sensibilidad + especificidad - 1`), que pondera sensibilidad y especificidad
por igual. El umbral congelado fue `0.42147454619407654`. Validation contiene
solo 34 sujetos, por lo que este umbral es una decisión operativa exploratoria
y puede ser sensible a la muestra.

| Split | Umbral | TP | TN | FP | FN | Accuracy | Precision | Sensitivity | Specificity | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation | 0.42147 (Youden J) | 10 | 18 | 2 | 4 | 0.8235 | 0.8333 | 0.7143 | 0.9000 | 0.7692 | 0.7893 |
| Test | 0.42147 (congelado) | 8 | 17 | 3 | 6 | 0.7353 | 0.7273 | 0.5714 | 0.8500 | 0.6400 | 0.7500 |

Test se evaluó una sola vez, con el checkpoint y umbral ya fijados. No se
reajustará ninguna decisión a partir de estos resultados. Con 34 sujetos, las
métricas tienen incertidumbre considerable; no implican utilidad clínica ni
generalización a otra población o centro.

## Artefactos y reproducibilidad

- Checkpoint:
  `outputs/training/final_seed44/ResNet18_zscore_clip_44_20261121T085326181171Z/best_model.pt`
- Configuración y curvas del entrenamiento:
  `outputs/training/final_seed44/ResNet18_zscore_clip_44_20261121T085326181171Z/`
- Informe JSON de Validation:
  `outputs/evaluation/final_seed44/ResNet18_zscore_clip_44_20261121T085326181171Z_validation.json`
- Informe JSON de Test:
  `outputs/evaluation/final_seed44/ResNet18_zscore_clip_44_20261121T085326181171Z_test.json`
- Preprocesamiento y pesos usan los 158 sujetos Train; huella del conjunto
  Train: `0db5a9b404452941497bd0e5620278e03a5972bb5c54e3fdbb5877de35ca4861`.
- Los artefactos de MRI, checkpoints y métricas detalladas permanecen locales
  y no se subieron a W&B.

## Conclusión y siguientes pasos

El candidato obtuvo ROC-AUC `0.7500` en el Test reservado, con sensibilidad
`0.5714` y especificidad `0.8500` al umbral fijado en Validation. Es un primer
cierre experimental reproducible, no evidencia suficiente para afirmar que el
modelo detecta Alzheimer ni que generaliza fuera de esta partición.

Antes de una afirmación de rendimiento más sólida se necesitan más sujetos,
una evaluación externa y análisis de incertidumbre/variabilidad. Grad-CAM 3D
debe tratarse como exploración de las regiones que influyen en el modelo, no
como localización clínica validada. El chatbot LLM es una interfaz futura que
deberá explicar incertidumbre y limitaciones, no convertir la predicción en un
diagnóstico ni recomendar tratamiento.

## Continuidad

La demo mínima de Grad-CAM 3D se completó el 2026-11-22 sobre dos ejemplos
elegidos determinísticamente de Validation (uno por clase). No se usó Test.
Las figuras, valores de salida y limitaciones están en
[`005_gradcam_demo_2026-11-22.md`](005_gradcam_demo_2026-11-22.md).
