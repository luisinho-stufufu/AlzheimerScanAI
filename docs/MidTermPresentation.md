# Presentación de mitad de proyecto

> Instantánea histórica de octubre de 2026. Es anterior a la evaluación final
> en Validation/Test y a la demo 3D de Grad-CAM. Para el estado actual, usa
> [`PresentacionProyecto.md`](PresentacionProyecto.md) y los informes 004/005.

Para un guion actualizado con explicación sencilla y técnica por diapositiva,
resultados finales y figuras de Grad-CAM, consulta
[`PresentacionProyecto.md`](PresentacionProyecto.md).

## Propósito y mensaje central

La presentación debe contar el proyecto como un proceso de investigación:
partimos de una pregunta, construimos un protocolo reproducible, comparamos
opciones y encontramos un candidato que merece evaluación adicional. No debe
presentarse como un detector de Alzheimer ya validado.

**Mensaje central:** hasta ahora se ha construido y probado un pipeline 3D
reproducible para estudiar la asociación entre resonancias T1 y la clasificación
CDR 0 frente a CDR > 0. Los experimentos internos sugieren qué configuración
conviene llevar a la siguiente fase, pero todavía no miden el rendimiento final
ni demuestran utilidad clínica.

## Guion sugerido

1. **Título y pregunta de investigación**<br>
   Presentar Alzheimer AI Scan y plantear la pregunta: *¿podemos explorar
   patrones en resonancias T1 asociados con distintos niveles de deterioro
   cognitivo?* Aclarar que es un prototipo de apoyo a la investigación, no una
   herramienta diagnóstica.

2. **Motivación y alcance**<br>
   Explicar el interés en analizar imágenes cerebrales y el objetivo del
   proyecto: desarrollar un flujo reproducible y resultados revisables que
   puedan apoyar la investigación, sin sustituir la valoración clínica.

3. **Datos y definición de la tarea**<br>
   Introducir OASIS-1 y la tarea exploratoria **CDR = 0 frente a CDR > 0**.
   Hay 226 sujetos elegibles: 158 en Train, 34 en Validation y 34 en Test.
   Explicar que CDR describe el deterioro según esa escala y **no confirma por
   sí solo un diagnóstico de Alzheimer**. Una etiqueta ausente se mantiene como
   desconocida; no equivale a un control sano.

4. **Preparación de datos y control de calidad**<br>
   Resumir la auditoría de 226 volúmenes T1 y máscaras: sin errores de lectura
   o alineamiento, orientación RAS y dimensiones de 256 x 256 x 256 a 1 mm.
   Destacar el hallazgo que afectó el baseline: todos los sujetos de Train
   tenían intensidades no nulas fuera de la máscara. Se corrigió el
   preprocesamiento para que todas las variantes comparadas conservaran solo
   intensidades dentro de la máscara y dejaran el fondo en cero.

5. **Protocolo para evitar fuga de información**<br>
   Mostrar las particiones por sujeto y la validación cruzada agrupada dentro
   de Train. Los parámetros de preprocesamiento se ajustan solo con el Train
   correspondiente a cada fold. Validation se reserva para seleccionar el
   modelo final; Test permanece apartado hasta que las decisiones estén
   congeladas. Si hay visitas repetidas, todas las de una misma persona deben
   permanecer en una sola partición.

6. **Modelos y protocolo experimental**<br>
   Explicar que el modelo recibe volúmenes 3D completos; los cortes axial,
   coronal y sagital se usan para control visual, no como entradas separadas.
   ResNet18 3D es el candidato de trabajo actual, con entrada experimental
   64³. Se implementó también DenseNet121. Las métricas consideradas incluyen
   ROC-AUC y medidas dependientes del umbral, como sensibilidad, especificidad
   y F1.

7. **Evolución de los experimentos**<br>
   Contar que los primeros pilotos sirvieron para comprobar el pipeline. El
   piloto baseline inicial conservó señal fuera de la máscara, por lo que se
   marca como no comparable y no se usa para elegir la configuración. Las
   comparaciones posteriores mantienen la máscara y controlan los demás
   parámetros para estudiar cambios de preprocesamiento, augmentation y
   regularización.

8. **Resultados exploratorios principales**<br>
   Presentar las cifras como resultados de validación cruzada exploratoria
   dentro de Train, no como rendimiento final:

   | Comparación | AUC máxima media observada | Lectura prudente |
   |---|---:|---|
   | Baseline enmascarado vs. `zscore_clip` | 0.5766 vs. 0.7548 | `zscore_clip` es más prometedor bajo este protocolo. |
   | Sin augmentation vs. augmentation ligera, semilla 42 | 0.7291 vs. 0.7679 | Señal favorable en esta repetición. |
   | Sin augmentation vs. augmentation ligera, semilla 43 | 0.7161 vs. 0.7766 | La señal se repite, pero solo se probaron dos inicializaciones. |
   | CLAHE vs. `zscore_clip` | 0.5310 vs. 0.7548 | La configuración probada de CLAHE no fue competitiva. |

   Aclarar que son máximos escogidos entre varias épocas y folds observados
   sobre los mismos datos de CV: son útiles para comparar hipótesis durante el
   desarrollo, pero no constituyen una estimación imparcial de generalización.
   También se observó variabilidad y, en algunas corridas, una brecha entre la
   pérdida de Train y Validation compatible con sobreajuste.

9. **Decisiones vigentes**<br>
   El candidato de trabajo es ResNet18 3D con `zscore_clip` y augmentation
   ligera. Se conserva dropout 0.2 y learning rate `1e-4` como referencia
   sencilla; las pruebas disponibles no mostraron una mejora consistente al
   cambiarlos. CLAHE y DenseNet121 no se priorizan bajo la configuración
   probada, sin concluir que sean inferiores en general.

10. **Limitaciones**<br>
    La cohorte es pequeña; las imágenes se reducen a 64³; el número de folds e
    inicializaciones es limitado; las métricas varían entre corridas; y la
    revisión visual de máscaras fue puntual, no una validación anatómica
    completa. No se ha ejecutado el Sweep W&B ni se ha completado la selección
    oficial con Validation o la evaluación final en Test. Tampoco hay
    validación externa en otros centros o poblaciones.

11. **Próximos pasos**<br>
    Ampliar el control visual de máscaras; configurar y, si procede, ejecutar
    el Sweep; entrenar el candidato con todo Train; seleccionar checkpoint y
    umbral usando Validation; congelar las decisiones y evaluar Test una sola
    vez. Informar matriz de confusión, sensibilidad, especificidad, precision,
    F1 y ROC-AUC, junto con las limitaciones.

12. **Cierre**<br>
    Concluir que existe un pipeline 3D reproducible y que las pruebas internas
    orientan qué configuración evaluar después. Todavía no se ha establecido
    el rendimiento final ni la utilidad clínica del sistema.

## Gráficas recomendadas

| Diapositiva / objetivo | Gráfica disponible | Uso recomendado |
|---|---|---|
| Datos y etiquetas | [`../Graphics/CDR_distribution.svg`](../Graphics/CDR_distribution.svg) | Mostrar la distribución de CDR y explicar que las etiquetas ausentes no son una clase clínica. |
| Cohorte y particiones | [`../Graphics/binary_split_distribution.svg`](../Graphics/binary_split_distribution.svg) | Mostrar el número de sujetos por clase y partición; precisar que el análisis se restringe a sujetos con T1 local disponible. |
| Protocolo | [`../Graphics/3d_experiment_pipeline.svg`](../Graphics/3d_experiment_pipeline.svg) | Explicar el flujo de datos, CV agrupada y evaluación reservada. |
| Comparación de preprocesamiento | [`experiments/figures/001_extended_masked_comparison.png`](experiments/figures/001_extended_masked_comparison.png) | Gráfica principal para contrastar baseline enmascarado con `zscore_clip`; indicar que es CV exploratoria Train-only. |
| Augmentation | [`experiments/figures/001_3d_augmentation_comparison.png`](experiments/figures/001_3d_augmentation_comparison.png) | Mostrar la comparación pareada de augmentation ligera para dos semillas; resaltar que son solo dos inicializaciones. |
| Alternativa descartada por ahora | [`experiments/figures/001_clahe_comparison.png`](experiments/figures/001_clahe_comparison.png) | Opcional: incluir en resultados secundarios o apéndice, no necesariamente en la narrativa principal. |
| Comparación de arquitectura | [`experiments/figures/001_resnet_densenet_architecture_probe.png`](experiments/figures/001_resnet_densenet_architecture_probe.png) | Opcional: apéndice para justificar por qué el Sweep preparado se centra en ResNet18. |
| QC visual de máscaras | `outputs/data_qc/train_brain_mask_visual_check.png` (artefacto local) | Opcional: mostrar como ejemplo de inspección, indicando que solo cubre cuatro sujetos y no es validación anatómica completa. |

Priorizaría las primeras cinco gráficas solo si el tiempo lo permite: distribución
CDR, particiones, pipeline, comparación de preprocesamiento y augmentation. La
gráfica del primer piloto no comparable (`001_baseline_pilot_curves.png`) no
debería aparecer en la narrativa de resultados; si se incluye para explicar la
corrección del pipeline, marcarla claramente como protocolo supersedido.

Todo texto visible en las gráficas —títulos, ejes, leyendas y anotaciones— debe
estar en inglés. Cada gráfica de resultados debe identificar que corresponde a
CV agrupada por sujeto dentro de Train y señalar las limitaciones pertinentes.
No crear una gráfica resumen con métricas que no se hayan obtenido de los
experimentos ejecutados.

---

# Mid-Term Presentation

## Purpose and central message

The presentation should tell the project as a research process: we began with a
question, built a reproducible protocol, compared alternatives, and identified
a candidate that merits further evaluation. It should not be presented as an
already validated Alzheimer’s detector.

**Central message:** so far, a reproducible 3D pipeline has been built and
tested to study the association between T1 MRI scans and the CDR 0 versus CDR >
0 classification. Internal experiments suggest which configuration to take
into the next phase, but they do not yet measure final performance or
demonstrate clinical utility.

## Suggested outline

1. **Title and research question**<br>
   Introduce Alzheimer AI Scan and pose the question: *can we explore patterns
   in T1 MRI scans associated with different levels of cognitive impairment?*
   Clarify that this is a research-support prototype, not a diagnostic tool.

2. **Motivation and scope**<br>
   Explain the interest in analyzing brain images and the project’s goal:
   developing a reproducible workflow and reviewable results that can support
   research without replacing clinical assessment.

3. **Data and task definition**<br>
   Introduce OASIS-1 and the exploratory task **CDR = 0 versus CDR > 0**.
   There are 226 eligible subjects: 158 in Train, 34 in Validation, and 34 in
   Test. Explain that CDR describes impairment according to that scale and
   **does not by itself confirm an Alzheimer’s diagnosis**. A missing label
   remains unknown; it does not mean a healthy control.

4. **Data preparation and quality control**<br>
   Summarize the audit of 226 T1 volumes and masks: no read or alignment errors,
   RAS orientation, and dimensions of 256 x 256 x 256 at 1 mm. Highlight the
   finding that affected the baseline: every Train subject had nonzero
   intensities outside the mask. Preprocessing was corrected so that all
   compared variants retained only in-mask intensities and set the background
   to zero.

5. **Protocol to prevent information leakage**<br>
   Show the subject-level partitions and grouped cross-validation within Train.
   Preprocessing parameters are fitted only on the training portion of each
   fold. Validation is reserved for selecting the final model; Test remains
   held out until decisions are frozen. If repeated visits exist, all visits
   from one person must remain in the same partition.

6. **Models and experimental protocol**<br>
   Explain that the model receives complete 3D volumes; axial, coronal, and
   sagittal slices are used for visual quality control, not as separate
   inputs. 3D ResNet18 is the current working candidate, with an experimental
   64³ input. DenseNet121 is also implemented. Metrics considered include
   ROC-AUC and threshold-dependent measures such as sensitivity, specificity,
   and F1.

7. **How the experiments evolved**<br>
   Explain that the first pilots were used to verify the pipeline. The initial
   baseline pilot retained signal outside the mask, so it is marked
   non-comparable and is not used to choose a configuration. Later comparisons
   keep the mask consistent and control other parameters to study changes in
   preprocessing, augmentation, and regularization.

8. **Main exploratory results so far**<br>
   Present the figures as exploratory cross-validation results within Train,
   not as final performance:

   | Comparison | Best observed mean AUC | Cautious interpretation |
   |---|---:|---|
   | Masked baseline vs. `zscore_clip` | 0.5766 vs. 0.7548 | `zscore_clip` is more promising under this protocol. |
   | No augmentation vs. light augmentation, seed 42 | 0.7291 vs. 0.7679 | Favorable signal in this replication. |
   | No augmentation vs. light augmentation, seed 43 | 0.7161 vs. 0.7766 | The signal repeats, but only two initializations were tested. |
   | CLAHE vs. `zscore_clip` | 0.5310 vs. 0.7548 | The tested CLAHE configuration was not competitive. |

   Clarify that these are maxima selected from multiple epochs and folds
   observed on the same CV data: they are useful for comparing development
   hypotheses, but do not provide an unbiased estimate of generalization.
   Variability was also observed and, in some runs, a gap between Train and
   Validation loss consistent with overfitting.

9. **Current decisions**<br>
   The working candidate is 3D ResNet18 with `zscore_clip` and light
   augmentation. Dropout 0.2 and learning rate `1e-4` are retained as a simple
   reference; available tests did not show a consistent improvement from
   changing them. CLAHE and DenseNet121 are not prioritized under the tested
   configuration, without concluding that they are generally inferior.

10. **Limitations**<br>
    The cohort is small; images are downsampled to 64³; the number of folds and
    initializations is limited; metrics vary between runs; and visual mask
    review was a spot-check, not a complete anatomical validation. The W&B
    Sweep has three valid trials out of 24 planned; it is not complete.
    Official selection with Validation and final evaluation on Test are still
    pending. There is also no external validation across other centers or
    populations.

11. **Next steps**<br>
    Expand visual mask QC; resume the existing Sweep if approved; repeat
    finalists with another seed; train the candidate on all Train data; select
    the checkpoint and threshold using Validation; freeze decisions and
    evaluate Test once. Report the confusion
    matrix, sensitivity, specificity, precision, F1, and ROC-AUC, together
    with limitations.

12. **Closing**<br>
    Conclude that a reproducible 3D pipeline exists and that internal tests
    guide which configuration to evaluate next. Final performance and clinical
    utility have not yet been established.

## Recommended figures

| Slide / purpose | Available figure | Recommended use |
|---|---|---|
| Data and labels | [`../Graphics/CDR_distribution.svg`](../Graphics/CDR_distribution.svg) | Show the CDR distribution and explain that missing labels are not a clinical class. |
| Cohort and partitions | [`../Graphics/binary_split_distribution.svg`](../Graphics/binary_split_distribution.svg) | Show subject counts by class and partition; note that the analysis is restricted to subjects with locally available T1 scans. |
| Protocol | [`../Graphics/3d_experiment_pipeline.svg`](../Graphics/3d_experiment_pipeline.svg) | Explain the data workflow, grouped CV, and held-out evaluation. |
| Preprocessing comparison | [`experiments/figures/001_extended_masked_comparison.png`](experiments/figures/001_extended_masked_comparison.png) | Main figure to compare masked baseline with `zscore_clip`; state that this is exploratory Train-only CV. |
| Augmentation | [`experiments/figures/001_3d_augmentation_comparison.png`](experiments/figures/001_3d_augmentation_comparison.png) | Show the paired light-augmentation comparison for two seeds; emphasize that there are only two initializations. |
| Alternative not prioritized for now | [`experiments/figures/001_clahe_comparison.png`](experiments/figures/001_clahe_comparison.png) | Optional: include in secondary results or an appendix, not necessarily in the main narrative. |
| Architecture comparison | [`experiments/figures/001_resnet_densenet_architecture_probe.png`](experiments/figures/001_resnet_densenet_architecture_probe.png) | Optional: appendix material to explain why the prepared Sweep focuses on ResNet18. |
| Visual mask QC | `outputs/data_qc/train_brain_mask_visual_check.png` (local artifact) | Optional: show as an inspection example, noting that it covers only four subjects and is not a complete anatomical validation. |

If time permits, I would prioritize only the first five figures: CDR
distribution, partitions, pipeline, preprocessing comparison, and augmentation.
The initial non-comparable pilot plot (`001_baseline_pilot_curves.png`) should
not appear in the results narrative; if included to explain the pipeline
correction, clearly label it as a superseded protocol.

All visible figure text—titles, axes, legends, and annotations—must be in
English. Each results figure should identify that it represents subject-grouped
CV within Train and note the relevant limitations. Do not create a summary
figure with metrics that have not been obtained from executed experiments.
