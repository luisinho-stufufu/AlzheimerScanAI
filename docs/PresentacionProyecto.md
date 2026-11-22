# Guion para la presentación del proyecto

Material de apoyo para la presentación del 20 de octubre de 2026. Las frases
"En sencillo" sirven para explicar la idea sin jerga; "Técnicamente" aporta
el detalle metodológico. Los gráficos se guardan en `Graphics/` y sus textos
visibles están en inglés para que puedan insertarse directamente en las
diapositivas.

**Actualización 2026-11-22:** la evaluación final registrada el 21 de noviembre
obtuvo ROC-AUC 0.7500 en Test (34 sujetos), y se compararon Grad-CAM de
`layer2`/`layer3`/`layer4` para dos sujetos de Validation. Las diapositivas 8 y 10-12 y
los gráficos de fases/pipeline se actualizaron; el detalle está en
[`experiments/004_final_evaluation_2026-11-21.md`](experiments/004_final_evaluation_2026-11-21.md)
y [`experiments/005_gradcam_demo_2026-11-22.md`](experiments/005_gradcam_demo_2026-11-22.md).

## Mensaje central

**En sencillo:** hemos preparado un flujo reproducible que analiza resonancias
3D y hemos comparado varias decisiones. Los primeros resultados son
prometedores para seguir investigando, pero todavía no demuestran que el
sistema pueda diagnosticar Alzheimer ni que generalice a pacientes nuevos.

**Técnicamente:** se implementó un pipeline de clasificación binaria
CDR 0 frente a CDR > 0 sobre T1 de OASIS-1, con normalización ajustada en
Train, validación cruzada estratificada y agrupada por sujeto, augmentation
solo en los folds de entrenamiento. Se completó la evaluación interna: el
checkpoint y el umbral se seleccionaron con Validation y Test se evaluó una
sola vez.

> **Límite que debe mantenerse en toda la presentación:** CDR es una medida de
> deterioro cognitivo. CDR > 0 no equivale a diagnóstico etiológico confirmado
> de Alzheimer; una etiqueta CDR ausente se conserva como desconocida, no como
> control sano. El proyecto es un prototipo de apoyo a la investigación.

## Diapositivas sugeridas

### 1. Pregunta, motivación y alcance

**En la diapositiva:** "¿Podemos estudiar patrones asociados al deterioro
cognitivo en resonancias cerebrales 3D?"

**En sencillo:** queremos comprobar si un modelo puede aprender señales en una
RM cerebral que se asocien con las etiquetas clínicas disponibles, y hacerlo
de una forma que podamos revisar y repetir.

**Técnicamente:** prototipo de investigación sobre MRI T1 y etiquetas binarias
derivadas de CDR. No es un dispositivo médico, no sustituye a especialistas y
no confirma enfermedad de Alzheimer.

**Gráfico opcional:** [fases del proyecto](../Graphics/project_phases.svg).

### 2. Qué contiene el dataset original

**En la diapositiva:** "416 sujetos de referencia; 235 con CDR registrado;
226 sujetos elegibles para el experimento."

**En sencillo:** no todos los registros se pueden usar para entrenar. Algunos
no tienen una etiqueta CDR disponible y otros no tienen una imagen T1 local
que podamos vincular al sujeto.

**Técnicamente:** se usó la visita basal MR1 de OASIS-1. En 416 sujetos
basales: 135 tenían CDR 0, 70 CDR 0.5, 28 CDR 1, 2 CDR 2 y 181 tenían CDR
ausente. De los 235 con etiqueta, 9 no tenían un T1 procesado local disponible;
quedaron 226 sujetos con etiqueta e imagen. La tarea agrupa CDR 0.5, 1 y 2
como CDR > 0: 133 CDR 0 y 93 CDR > 0.

![Distribución clínica original de CDR](../Graphics/CDR_distribution.svg)

![Selección de cohorte y particiones](../Graphics/dataset_journey.svg)

**Punto de rigor:** las categorías CDR ausentes no se imputaron como CDR 0 ni
como sanos. Los nueve casos se excluyeron por no tener T1 procesado local
disponible, no por su etiqueta.

### 3. Cómo se repartieron los sujetos

**En la diapositiva:** "70% Train, 15% Validation y 15% Test; partición
estratificada a nivel de sujeto."

**En sencillo:** separamos a las personas antes de entrenar. Así no enseñamos
al modelo una imagen de la misma persona durante el entrenamiento y luego
volvemos a evaluarlo como si fuera alguien nuevo.

**Técnicamente:** particiones fijas, semilla 42, aproximadamente 70/15/15,
estratificadas por clase y sin solapamiento de participantes: Train 158
(93 CDR 0, 65 CDR > 0), Validation 34 (20/14), Test 34 (20/14). La búsqueda
actual usa solo Train y `StratifiedGroupKFold` de 3 folds, agrupado por ID de
participante. En este dataset se seleccionó MR1 por sujeto; la regla de
agrupación protege además contra fuga si hay registros repetidos.

![Distribución de clase por partición](../Graphics/binary_split_distribution.svg)

**Uso correcto de cada conjunto:** Train para ajustar parámetros y pesos;
Validation para escoger checkpoint y umbral del modelo final; Test una sola
vez, después de congelar todas las decisiones.

### 4. Auditoría y preparación de los volúmenes

**En la diapositiva:** "De T1 y máscara cerebral a un tensor 3D comparable."

**En sencillo:** comprobamos que las imágenes se pudieran leer, estuvieran
orientadas y alineadas con su máscara. Luego limitamos el análisis al cerebro
y pusimos el fondo a cero para que el modelo no aprendiera artefactos externos.

**Técnicamente:** se auditaron 226 volúmenes T1 y máscaras: sin errores de
lectura/alineamiento; todos quedaron en orientación RAS, dimensiones
256 × 256 × 256 y resolución 1 mm. Un hallazgo importante fue que los 158
volúmenes de Train tenían intensidades no nulas fuera de la máscara cerebral
(media de 18.21% de los voxels fuera de máscara). Se corrigió el baseline para
usar el mismo soporte cerebral que las demás variantes.

**Matiz:** la auditoría automática cubrió 226 sujetos, pero la inspección visual
de contornos fue puntual: cuatro sujetos, dos por clase, en tres planos. Hay
que ampliar esa revisión antes de considerar cerrado el control anatómico.

### 5. Transformación y normalización

**En la diapositiva:** "La normalización aprende sus parámetros solo con Train."

**En sencillo:** los valores de referencia para normalizar se calculan con los
datos de entrenamiento y luego se reutilizan; no se recalculan con Validation
o Test. Así evitamos que información de evaluación se filtre al entrenamiento.

**Técnicamente:** método de trabajo `zscore_clip`: aplicar límites P1/P99 a
los voxels dentro de la máscara y estandarizarlos con media/desviación
calculadas en Train; fondo cero. Para cada fold de CV los ajustes se vuelven a
estimar solo sobre el Train de ese fold. La implementación usa muestreo
reproducible de hasta 100,000 voxels cerebrales por sujeto al ajustar
estadísticas. Ejemplo del ajuste sobre todo Train (no valores por fold):
P1/P99 = 13/112; media tras clipping = 68.034; desviación estándar = 29.882.

**Comparadores estudiados:** `baseline` enmascarado (intensidades originales
dentro de máscara), `zscore_clip` y CLAHE. CLAHE se mantuvo experimental:
en la configuración probada no fue competitivo.

![Pipeline de preparación y entrenamiento 3D](../Graphics/data_preparation_pipeline.svg)

### 6. Por qué volúmenes 3D y ResNet18

**En la diapositiva:** "El modelo ve el volumen completo; los tres cortes son
vistas de control, no tres entradas independientes."

**En sencillo:** conservar las tres dimensiones permite que la red use la
relación espacial entre regiones del cerebro, en lugar de tratar cada corte
como una fotografía aislada.

**Técnicamente:** la MRI original 256³ se interpola trilinealmente a 64³; la
máscara se remuestrea con vecino más cercano. Se compararon MONAI 3D ResNet18 y
DenseNet121. En la comparación controlada de dos semillas, ResNet18 obtuvo
picos de ROC-AUC 0.7720/0.7766 y DenseNet121 0.6268/0.5643. Por eso el Sweep
se centra en ResNet18, pero la conclusión solo aplica a esta configuración y
no prueba que DenseNet121 sea inferior en general.

**Desequilibrio de clases:** Train tiene 93 CDR 0 y 65 CDR > 0. Se usó
`BCEWithLogitsLoss` con `pos_weight = 93/65 ≈ 1.43`, calculado solo con Train.

### 7. Data augmentation: qué se hizo y por qué

**En la diapositiva:** "Variaciones pequeñas solo en el entrenamiento; no se
transforma Validation."

**En sencillo:** generamos versiones ligeramente modificadas de los volúmenes
de entrenamiento para reducir la dependencia de una única orientación o
intensidad. No son sujetos nuevos y no aumentan el tamaño real de la cohorte.

**Técnicamente:** augmentation 3D ligera y estocástica: rotaciones hasta ±5°,
escala 0.95–1.05, traslación normalizada hasta ±0.04, ganancia 0.9–1.1,
sesgo ±0.05 y ruido Gaussiano con desviación 0.03. Imagen y máscara reciben la
misma transformación espacial; la máscara usa muestreo nearest-neighbor; el
fondo vuelve a cero. Se aplica solo al Train de cada fold. No se usaron flips
ni deformaciones elásticas.

**Resultado pareado:** con seed 42, AUC pico 0.7291 sin augmentation y 0.7679
con augmentation; con seed 43, 0.7161 y 0.7766. Es una señal favorable en dos
inicializaciones, pero no es evidencia independiente ni definitiva.

![Curvas de augmentation ligera](experiments/figures/001_3d_augmentation_comparison.png)

### 8. Experimentos y resultados hasta ahora

**En la diapositiva:** "Búsqueda exploratoria seguida de una evaluación
reservada de tamaño pequeño."

![Resumen comparativo de resultados](experiments/figures/005_experiment_results_summary.svg)

| Experimento | Resultado observado | Interpretación defendible |
|---|---:|---|
| Baseline enmascarado vs `zscore_clip` | 0.5766 vs 0.7548 | El z-score con clipping fue más prometedor en esa comparación. |
| Augmentation ligera, seed 42 | 0.7291 vs 0.7679 | Mejora observada en el par probado. |
| Augmentation ligera, seed 43 | 0.7161 vs 0.7766 | Señal repetida con una segunda inicialización. |
| ResNet18, dos semillas | 0.7720 / 0.7766 | Más alto que DenseNet121 en la comparación controlada. |
| DenseNet121, dos semillas | 0.6268 / 0.5643 | No se prioriza en esta configuración. |
| Dropout 0.3, seeds 42/43 | 0.7798 / 0.7700 | Pico máximo individual, sin mejora consistente entre seeds. |
| ResNet18 20 épocas, sin scheduler | 0.7791 | Referencia de Train-CV; el scheduler cosine no la mejoró (0.7665). |
| ResNet18 96³ + mixed precision | 0.7224 | No mejoró al control 64³ en la prueba realizada. |
| Sweep W&B, 21 runs registradas | mejor AUC CV 0.7685 | Resultado exploratorio; estado remoto actual no comprobado. |
| Evaluación final, Test (34 sujetos) | ROC-AUC 0.7500 | Un único resultado interno; sensibilidad 0.5714 y especificidad 0.8500 al umbral fijado en Validation. |

**Cómo presentar el número más alto:** el mayor pico individual observado es
ROC-AUC 0.7798 (dropout 0.3, seed 42); la referencia sencilla mantenida es
0.7791 (20 épocas sin scheduler, seed 42). Ninguno alcanzó 0.80. No presentar
la diferencia entre ellos como una mejora confirmada.

**Advertencia estadística:** estos picos se seleccionan entre épocas y folds
reutilizando los mismos 158 sujetos de Train. Sirven para comparar hipótesis
durante el desarrollo; son optimistas y no equivalen a rendimiento esperado en
sujetos independientes. No son métricas oficiales de Validation ni Test.

### 9. Qué decisiones se tomaron y por qué

- **`zscore_clip`:** dio mejores resultados que baseline y CLAHE en las
  comparaciones probadas; sus parámetros se ajustan solo en los datos de
  entrenamiento de cada fold.
- **ResNet18 3D:** superó a DenseNet121 bajo dos inicializaciones con los
  mismos folds y configuración. La elección es empírica y local al protocolo,
  no una regla universal sobre arquitecturas.
- **Augmentation `light`:** produjo la señal positiva más consistente en dos
  pares; se conserva porque solo modifica Train y está documentada/reproducida
  con semilla independiente.
- **LR 1e-4 y dropout 0.2 como referencia:** el LR 3e-4 fue peor en la sonda
  probada; dropout 0.3 ganó un seed y perdió otro, así que no hay base sólida
  para cambiar al valor más complejo.
- **Sin scheduler como valor predeterminado:** cosine desde época 6 fue peor
  que no usar scheduler en la comparación pareada disponible.
- **64³ para la búsqueda actual:** 96³ con mixed precision cabía en GPU, pero
  no mejoró el AUC en la prueba de una semilla y además cambió dos factores a
  la vez (resolución y precisión).

### 10. Estado del Sweep y siguiente experimento

**En la diapositiva:** "La búsqueda fue exploratoria; la evaluación inicial ya
está cerrada."

**En sencillo:** se probaron configuraciones con CV agrupada y tres semillas
del candidato líder. La variación entre semillas aconseja prudencia. La
evaluación final en el Test reservado ya se hizo una vez.

**Técnicamente:** búsqueda Bayesiana con Hyperband en ResNet18, `zscore_clip`,
augmentation `light`, tres folds agrupados, 12 épocas y entrada 64³. Se
exploran optimizer, learning rate, batch size, dropout y weight decay. El
Sweep corrió exclusivamente en Train; sus trials no usaron Validation/Test
oficiales. El estado remoto actual del Sweep no se ha consultado recientemente.

**Próximo paso opcional:** hacer una demo informativa con LLM basada en la
predicción estructurada y los mapas exploratorios; no reusar el Test para
seleccionar ni reajustar.

### 11. Limitaciones que conviene decir explícitamente

- Solo 226 sujetos elegibles; Train tiene 158 y la cohorte es pequeña.
- CV de tres folds y pocas inicializaciones; curvas y picos varían.
- 64³ reduce el detalle anatómico; la prueba 96³ no mejoró en la configuración
  ensayada.
- La selección de picos por época/fold sobre los mismos datos produce
  optimismo.
- Se completaron entrenamiento en todo Train, selección del checkpoint y
  umbral en Validation, y una evaluación Test. Es un resultado interno de 34
  sujetos y no una validación independiente.
- No hay validación externa en otro centro, población o protocolo MRI.
- La revisión manual de máscaras fue pequeña; falta ampliarla.
- CDR 0 frente a CDR > 0 no responde a diagnóstico etiológico confirmado de
  Alzheimer.

### 12. Demo Grad-CAM 3D y siguiente objetivo: chatbot

**En la diapositiva:** "Explicar la salida del modelo sin convertir la
explicación en un diagnóstico."

**En sencillo:** ya generamos mapas Grad-CAM para dos MRI de Validation, uno
por clase real. Muestran qué zonas influyeron en la predicción, no qué zonas
están dañadas. Las puntuaciones sigmoidales no están calibradas. Una interfaz
futura podría explicar la salida en lenguaje claro.

**Técnicamente:** se comparan mapas 3D de `layer2` (16³), `layer3` (8³) y
`layer4` (4³) del ResNet18 final para la clase predicha. Se interpolan para
mostrarlos sobre la MRI nativa 256³ en los planos axial, coronal y sagital, con
los mismos cortes centrales por sujeto. El remuestreo no recupera detalle
espacial. Los scores sigmoidales no están calibrados. Los ejemplos, incluyendo
una predicción positiva incorrecta, se eligieron por identificador y etiqueta
real, no por acierto ni apariencia del mapa. La comparación de dos casos no
establece una capa mejor, no segmenta lesiones y no demuestra causalidad o
anatomía afectada.

Como comprobación limitada, se añadió ruido gaussiano en-máscara (σ=0.03) ocho
veces a cada MRI de entrada. `layer2` tuvo similitud coseno media 0.99988 en
`OAS1_0001` y 0.99994 en `OAS1_0031`, sin cambios de predicción. Esto no prueba
fidelidad, localización anatómica ni robustez ante otros cambios.

| Sujeto | `layer2` | `layer3` | `layer4` |
|---|---|---|---|
| CDR 0 (`OAS1_0001`, predicción positiva incorrecta) | ![Grad-CAM layer2, Validation CDR 0](../outputs/gradcam/final_seed44/layer2/gradcam_validation_cdr_0.png) | ![Grad-CAM layer3, Validation CDR 0](../outputs/gradcam/final_seed44/layer3/gradcam_validation_cdr_0.png) | ![Grad-CAM layer4, Validation CDR 0](../outputs/gradcam/final_seed44/layer4/gradcam_validation_cdr_0.png) |
| CDR > 0 (`OAS1_0031`) | ![Grad-CAM layer2, Validation CDR > 0](../outputs/gradcam/final_seed44/layer2/gradcam_validation_cdr_gt_0.png) | ![Grad-CAM layer3, Validation CDR > 0](../outputs/gradcam/final_seed44/layer3/gradcam_validation_cdr_gt_0.png) | ![Grad-CAM layer4, Validation CDR > 0](../outputs/gradcam/final_seed44/layer4/gradcam_validation_cdr_gt_0.png) |

Para una interfaz tipo chatbot, se propone axial con `layer3` como vista inicial
por preferencia visual del usuario. Debe acompañarse con navegación por cortes
y vistas/capas alternativas; es una decisión de legibilidad, no evidencia de
mayor fidelidad, y una rebanada aislada no representa todo el volumen 3D.

Para el chatbot, el diseño prudente es que un servicio local procese la MRI y
el LLM reciba un objeto estructurado con versión del modelo, tarea, score,
incertidumbre y explicaciones/limitaciones permitidas. El LLM debe explicar
esa salida y responder con lenguaje claro, no diagnosticar a partir de la
imagen por su cuenta ni inventar anatomía. Evitar enviar MRI identificable a
servicios externos; aplicar consentimiento, control de acceso, retención
mínima, trazabilidad y revisión humana.

![Arquitectura futura explicable y asistida por LLM](../Graphics/final_project_vision.svg)

**Orden recomendado:** (1) presentar la evaluación interna con sus límites;
(2) explicar el carácter exploratorio de Grad-CAM; (3) prototipar la interfaz
con respuestas ancladas en outputs estructurados; (4) evaluar alucinaciones,
privacidad y comprensión antes de mostrarla a usuarios.

## Gráficos recomendados para mañana

| Orden | Gráfico | Mensaje |
|---:|---|---|
| 1 | [CDR original](../Graphics/CDR_distribution.svg) | Cohorte fuente y etiquetas desconocidas. |
| 2 | [Recorrido del dataset](../Graphics/dataset_journey.svg) | De 416 sujetos a 226 elegibles y sus exclusiones. |
| 3 | [Particiones oficiales](../Graphics/binary_split_distribution.svg) | Conteos por clase en Train/Validation/Test. |
| 4 | [Preparación y pipeline 3D](../Graphics/data_preparation_pipeline.svg) | Máscara, normalización Train-only, tamaño y prevención de leakage. |
| 5 | [Resultados comparativos](experiments/figures/005_experiment_results_summary.svg) | Comparaciones y estado real de las métricas. |
| 6 | [Curvas de augmentation](experiments/figures/001_3d_augmentation_comparison.png) | Justificación de `light` y variabilidad entre seeds. |
| 7 | [Fases del proyecto](../Graphics/project_phases.svg) | Hecho, pendiente y futuro en una sola diapositiva. |
| 8 | [Comparación Grad-CAM CDR 0](../outputs/gradcam/final_seed44/layer2/gradcam_validation_cdr_0.png), `layer3`/`layer4` junto a ella | Mismo sujeto y cortes; incluye una predicción positiva incorrecta. |
| 9 | [Comparación Grad-CAM CDR > 0](../outputs/gradcam/final_seed44/layer2/gradcam_validation_cdr_gt_0.png), `layer3`/`layer4` junto a ella | Mismo sujeto y cortes; saliencia exploratoria, no localización clínica. |
| 10 | [Visión Grad-CAM + LLM](../Graphics/final_project_vision.svg) | Demo Grad-CAM existente y chatbot futuro con salvaguardas. |

El pipeline general actualizado se resume también en
[`3d_experiment_pipeline.svg`](../Graphics/3d_experiment_pipeline.svg).

## Frase de cierre sugerida

> “Hemos construido y evaluado un prototipo 3D reproducible. En un Test interno
> de 34 sujetos obtuvo ROC-AUC 0.75; no es una validación externa ni evidencia
> clínica. Los mapas Grad-CAM son exploratorios. El siguiente paso de clase es
> una interfaz lingüística sencilla y prudente, anclada en la salida del modelo.”
