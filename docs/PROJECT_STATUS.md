# Estado compartido del proyecto

Última actualización: 2026-12-10.

Actualizar este archivo al cerrar cada tarea relevante, junto con
`docs/changes/README.md`. Los resultados de modelos solo se registran después
de ejecutar los experimentos.

## Hecho

- El notebook 03 ahora encuentra la raíz del repo antes de importar `src`; se
  ejecutó completo desde `notebooks/` con el kernel de Python 3.14.
- Preparación reproducible de la tarea binaria CDR 0 frente a CDR > 0, con 226
  sujetos elegibles, particiones aproximadas 70/15/15 estratificadas por sujeto
  y semilla 42. Actualmente solo se usa la sesión MR1.
- Auditoría de los 226 volúmenes T1 y máscaras: sin errores de lectura o
  alineamiento; todos son RAS tras reorientación, `256 x 256 x 256`, `1 mm`.
- Auditoría de intensidades fuera de máscara en Train: no nulas en 158/158
  sujetos; se corrigió el baseline para mantener intensidades originales
  dentro de máscara y ceros fuera, igual que las demás variantes.
- Cargador y dataset de volúmenes 3D completos, más transformaciones
  `baseline`, `zscore_clip` y CLAHE opcional. Percentiles y estadísticas se
  ajustan con Train; informes y checkpoints son artefactos locales.
- Modelos MONAI 3D ResNet18/DenseNet121, pérdida BCE con `pos_weight`, métricas
  y registro W&B por época están implementados.
- Notebook `03_audit_3d_data.ipynb` inspecciona máscaras y los tres planos para
  sujetos de ambas clases en cada partición.
- Las dependencias de modelado están en `.venv/` con Python 3.14 y el kernel
  `AlzheimerScanAI (Python 3.14)` está registrado para Jupyter. PyTorch
  `2.11.0+cu128` detecta la RTX 5070 Laptop (7.57 GiB visibles) con CUDA 12.8.
- Se ajustaron y guardaron localmente parámetros P1/P99 y z-score usando
  exclusivamente Train (158 sujetos); sus valores están anotados en
  `docs/experiments/001_normalization_comparison.md`. No son métricas de modelo.
- El entrenamiento guarda configuración, métricas por época y checkpoint
  seleccionado en un directorio local único bajo `outputs/training/`.
- Pasaron 15 pruebas automatizadas; la auditoría recorrió 226 sujetos sin
  errores; ambos modelos MONAI pasaron forward 3D y el Dataset produjo tensores
  para las tres particiones.
- El ciclo de entrenamiento/evaluación pasó un smoke test de una época con
  tensores sintéticos, incluyendo checkpoint, log de métricas y reporte JSON.
  No se usaron esos valores como resultados del experimento.
- Se añadió selección de hiperparámetros mediante `StratifiedGroupKFold`
  (3 folds) solo dentro de Train y una figura SVG de flujo para presentaciones.
- El smoke test sintético de CV ejecutó 3 folds x 2 épocas y verificó que cada
  fold conserva su modelo entre épocas y genera artefactos.
- ResNet18 y DenseNet121 completaron un paso sintético de entrenamiento con
  entrada 64³ en GPU (pico asignado informado por PyTorch: 0.69 y 0.27 GiB,
  respectivamente). Es una comprobación técnica, no un resultado científico.
- Se validaron la CLI de CV/W&B, el YAML del Sweep y el SVG del diagrama.
- Se ejecutó el primer piloto con MRI reales: ResNet18 3D, baseline, entrada
  64³, batch 1, 3 folds agrupados por sujeto y 3 épocas. ROC-AUC media por fold
  en CV: 0.5674, 0.5173 y 0.4595; es un piloto breve, no rendimiento final.
- El resumen, tabla y gráfica del piloto están en
  `docs/experiments/001_normalization_comparison.md`; configuración y métricas
  completas permanecen localmente bajo `outputs/cross_validation/`.
- La auditoría de máscaras de Train halló voxels no nulos fuera de máscara en
  los 158 sujetos (media: 18.21 % de los voxels externos). Por ello el baseline
  ahora mantiene intensidades originales solo dentro de la máscara y deja
  fondo a cero; el primer piloto queda marcado como no comparable.
- CV ahora registra métricas individuales por fold. Se completó comparación
  controlada baseline enmascarado vs `zscore_clip`, 3 folds x 8 épocas con
  semilla y demás hiperparámetros idénticos. AUC media máxima observada: 0.5642
  (baseline, epoch 6) y 0.6817 (zscore, epoch 8); solo resultado exploratorio.
- La gráfica y análisis se añadieron a
  `docs/experiments/001_normalization_comparison.md`.
- Se completó comparación extendida de 12 épocas y 3 folds: baseline
  enmascarado seed 42 (AUC máxima 0.5766, época 8), `zscore_clip` seed 42
  (0.7548, época 9) y `zscore_clip` seed 43 (0.7451, época 10). La segunda
  semilla también cambia la asignación de folds.
- Las curvas y el análisis comparativo están en
  `docs/experiments/001_normalization_comparison.md`; checkpoints/logs
  completos permanecen en `outputs/cross_validation/`.
- Se completaron pruebas controladas de regularización en los mismos folds
  seed 42: dropout 0.5, LR `3e-5` y dropout 0.5 + weight decay `0.05`. Ninguna
  superó el ROC-AUC del ajuste de referencia; conclusiones y curvas están en
  el informe 001.
- La CLI de CV acepta `--weight-decay` opcional y registra el valor efectivo.
  Se mantienen intactos los defaults actuales de Adam, AdamW y SGD cuando no
  se pasa explícitamente.
- CLAHE fue comparado con `zscore_clip` en ResNet18, 3 folds agrupados por
  sujeto, seed 42 y 12 épocas. AUC máxima media: 0.5310 (CLAHE) frente a
  0.7548 (`zscore_clip`); por ahora no avanzar CLAHE. Se añadió caché local
  por Dataset para evitar recalcular 3D CLAHE cada época.
- Revisión visual puntual de cuatro sujetos Train (dos por clase) en los tres
  planos: no se observó un defecto grosero de máscara; no es una revisión
  anatómica completa. Figura local:
  `outputs/data_qc/train_brain_mask_visual_check.png`.
- Se repitió `zscore_clip` con folds y minibatches fijos (`fold_seed=42`) y dos
  inicializaciones (`model_seed=42/43`). AUC máximas 0.7391 y 0.7161; las
  métricas son cercanas pero las curvas y pérdidas siguen variables. Detalle
  en el informe 001; no usar como estimación final.
- Augmentation 3D suave obtuvo AUC máxima 0.7679 y 0.7766 frente a 0.7291 y
  0.7161 sin augmentation en dos pares con folds fijos. También mejoró AUC a
  época 12; señal prometedora pero aún exploratoria. Comparación y gráfica en
  el informe 001.
- Repetición de dropout 0.3 completada: sus AUC máximas fueron 0.7798 y
  0.7700 para model_seed 42/43, frente a 0.7679 y 0.7766 con dropout 0.2.
  No hay mejora consistente; LR 3e-4 obtuvo 0.7111 en la única semilla
  probada. Se conserva dropout 0.2 y LR 1e-4 como referencia simple.
- Candidato actual de CV en Train: ResNet18 3D, `zscore_clip`, augmentation
  `light` solo en el Train de cada fold, dropout 0.2 y LR 1e-4. La comparación
  es exploratoria, con dos inicializaciones y mismos folds; no es una
  estimación de generalización ni un resultado final. Ver tablas y gráficas en
  `docs/experiments/001_normalization_comparison.md`.
- El entrenamiento final ahora acepta augmentation `light` con semilla
  independiente, la aplica solo a Train y registra modo/semillas en
  configuración y checkpoint. El orden de minibatches también usa un generador
  fijado por semilla.
- Configuración para Sweep amplio preparada: ResNet18, `zscore_clip` y
  augmentation `light` fijos; búsqueda Bayesiana de Adam/AdamW, LR, batch
  size, dropout y weight decay con 3 folds x 12 épocas. El resumen W&B usa el
  mejor AUC medio por época; cada ejecución registra duración y pico de memoria
  GPU asignada. Sweep remoto `1nv9pl1w` creado en `AlzheimerScanAI`; 3 de 24
  trials válidos habían terminado al registrarlo inicialmente; el estado
  actualizado de la reanudación figura más abajo.
- Piloto real de recursos con el candidato, 3 folds x 3 épocas: 400.7 s y pico
  de memoria GPU asignada de 2.48 GB; AUC máxima 0.7468 en época 2, solo como
  smoke/resource test. Después, una corrida local de 12 épocas dio AUC máxima
  0.7720 en época 9 (AUC final 0.7107), duración 1437.6 s y pico de memoria
  GPU asignada de 2.48 GB. Proyección lineal: ~9.6 h para 24 trials sin poda;
  es incierta y depende de arquitectura, batch size y Hyperband.
- Comparación DenseNet121/ResNet18 real-MRI a 64³, mismos folds/ajustes, dos
  semillas: ResNet18 obtuvo picos 0.7720/0.7766; DenseNet121 0.6268/0.5643.
  DenseNet usó 0.88 GB frente a 2.48 GB, pero no mejoró en esta configuración.
  Por ello se excluyó DenseNet121 del Sweep acotado; el modelo sigue
  implementado. Tabla y gráfica en el informe 001.
- Prueba pareada de 20 épocas para cosine decay, mismas folds y model_seed 42:
  sin scheduler AUC máxima 0.7791 (época 19), cosine desde época 6 AUC máxima
  0.7665 (época 14). No justifica fijar cosine en la búsqueda actual.
- Piloto real-MRI a 96³ con mixed precision completó una época en 189.3 s y
  alcanzó un pico asignado de 2.23 GB. La CV de 12 épocas a 96³ terminó con
  AUC máxima 0.7224 (época 4), AUC en época 12 de 0.5646, duración 1613.2 s y
  pico de 2.63 GB (decimal). No mejora el control 64³ en esta prueba.
- El barrido amplió el registro a 21 ejecuciones remotas y 20 triales resueltos
  con 12 épocas en esta tanda: el mejor AUC CV obtenido fue 0.7685
  (`curious-sweep-3`, AdamW, LR 1.41256e-4, dropout 0.2, batch 1, weight decay
  0.001); se mantiene por debajo de la referencia previa de 20 épocas
  (0.7791) y sigue siendo exploratorio. El bloque reanudado el 20-11-2026
  produjo entre 0.7206 y 0.7632; el mejor nuevo trial fue
  `0u1ey9y2` con 0.7632. Una ejecución quedó crasheada y no produjo métrica
  válida. En la última consulta histórica el Sweep seguía registrado como
  RUNNING tras terminar el agente limitado; el estado remoto no se ha
  verificado de nuevo.
- La réplica del líder con `model_seed=43` obtuvo AUC CV máxima 0.74536,
  frente a 0.76847 con seed 42. El resultado no mejora ni estabiliza la
  referencia y no debe presentarse como generalización final.
- El 2026-11-21 se completó localmente la réplica CV `model_seed=44`, con
  `fold_seed=42`: AUC máxima media 0.75490 en época 6 y AUC final 0.73656.
  Las tres semillas del candidato fueron 0.76847/0.74536/0.75490; persiste
  variabilidad y no es una estimación independiente de generalización.
- Se entrenó el candidato en Train completo (158 sujetos) y Validation eligió
  el checkpoint de época 11/12, AUC 0.78929. Se eligió en Validation el umbral
  `0.42147454619407654` maximizando Youden J; la muestra de 34 sujetos puede
  hacer que este umbral sea inestable.
- Test se evaluó una sola vez con checkpoint y umbral congelados: matriz
  TP=8, TN=17, FP=3, FN=6; accuracy 0.7353, precision 0.7273, sensibilidad
  0.5714, especificidad 0.8500, F1 0.6400 y ROC-AUC 0.7500. Es un resultado
  exploratorio de 34 sujetos, no una afirmación diagnóstica ni de generalización.
  Configuración e informes: `docs/experiments/004_final_evaluation_2026-11-21.md`.
- El entrenamiento final conserva weight decay, optimizer y learning rate en
  el checkpoint. La selección de umbral por Youden J y la evaluación con
  umbral congelado están implementadas en las CLIs de evaluación.
- Pasaron 20 pruebas automatizadas, compilación Python, ayuda de la CLI de
  evaluación y `git diff --check`.

- Se creó `docs/MidTermPresentation.md` con un guion bilingüe (español e inglés)
  para presentar el proyecto hasta la fecha, sus resultados exploratorios,
  limitaciones, próximos pasos y gráficas existentes recomendadas. No añade
  métricas experimentales nuevas.
- Se añadió `docs/PresentacionProyecto.md`, un guion en español por diapositiva
  con explicación sencilla y técnica, datos de cohorte, preparación, decisiones,
  resultados actuales, limitaciones y pasos de evaluación final/Grad-CAM/LLM.
  Se crearon gráficos SVG de fases, recorrido del dataset, pipeline de
  preparación, resultados exploratorios y visión futura; no añaden métricas.
- El 2026-11-19 se volvió a montar el disco de datos y se auditó el dataset
  completo: 226/226 MRI y máscaras válidas, sin errores, RAS, 256³ y 1 mm.
  Se generó `outputs/data_qc/expanded_mask_visual_check.png`, una inspección
  visual estratificada de seis sujetos en los tres planos; sigue siendo un
  spot-check, no validación anatómica completa. Pasaron 16 tests.
- Con autorización del usuario, se reanudó el Sweep W&B existente
  `1nv9pl1w` con hasta 21 ejecuciones adicionales. Run `rnz6ad9x` terminó
  12 épocas: AUC CV máxima 0.67556 (época 2), final 0.59861, 1430.9 s y pico
  GPU 2.48 GB. El segundo run `km0k4wcy` terminó con AUC máxima 0.72371
  (época 9), final 0.68845, 1418.6 s y pico GPU 2.48 GB. Ambos están bajo la
  referencia previa 0.7791. En el registro histórico, el tercer run
  `jc36bwuc` estaba activo; comprobar el estado remoto antes de reanudar el Sweep.
  Seguimiento en
  `docs/experiments/003_sweep_execution_2026-11-19.md`.
- El 2026-12-10 se preparó una presentación de nueve diapositivas (9:40) en
  `presentacion/AlzheimerScanAI_10min.pptx`, su PDF y el guion cronometrado
  `presentacion/Guion_10min.md`. El PPTX/PDF se generaron localmente a partir
  del informe 004 y los ejemplos Grad-CAM ya existentes; no se ejecutó un
  experimento ni se añadieron métricas. La exportación generó nueve páginas y
  se revisaron visualmente. El texto visible de diapositivas y gráficos está
  en inglés; las notas de exposición están en español.
- El 2026-12-10 se volvió a conectar la unidad externa y se regeneraron/verificaron
  los enlaces locales de los 34 sujetos Test en `demo/subjects/subject_001`
  a `subject_034`, incluidos `T1.mgz`, `brainmask.mgz` y `aseg.mgz`. La app
  Streamlit se inició en `http://127.0.0.1:8501` para inspeccionar la
  segmentación; los enlaces apuntan a la unidad externa y dejarán de funcionar
  si se desmonta.
- Al comprobar la vista, se confirmó que los labels FreeSurfer de amígdala
  (18/54) sí están presentes, pero los tres cortes centrales originales no
  cruzaban esa estructura. La demo ahora deja centrar los cortes en la
  sección mayor de amígdala, hipocampo o ventrículos, y el valor por defecto
  es amígdala cuando está seleccionada. Se renderizó el sujeto Test #1, se
  vieron contornos de amígdala en los tres planos y pasó un smoke test de UI.
- La inferencia en vivo ahora ofrece LayerCAM, Guided Grad-CAM, sensibilidad
  por oclusión 3D, resumen descriptivo de masa Grad-CAM por región anatómica,
  contexto de scores frente a Validation y variabilidad por MC Dropout. Se
  reutilizan `aseg.mgz` y `aparc+aseg.mgz` disponibles; no se añadió otro
  segmentador ni se reentrenó el clasificador.
- Se añadió el candidato experimental `ViT3D` (MONAI, entrenamiento desde
  cero) a la fábrica de redes, entrenamiento, validación cruzada agrupada y
  evaluación. El ResNet18 sigue siendo el modelo congelado de la demo en vivo;
  no se seleccionará ViT sin comparación en Train/Validation.
- Primera CV agrupada de ViT3D solo con Train: un model seed, tres folds,
  AUC ROC media máxima `0.71282` (época 1; folds `0.76100/0.65396/0.72350`),
  frente al último epoch `0.65141`. Es un resultado exploratorio de un seed,
  menor que la referencia histórica ResNet18 `0.76847` en CV; no es evidencia
  suficiente para comparar arquitecturas ni seleccionar un modelo. No se usó
  Validation oficial ni Test. Configuración y artefactos:
  `docs/experiments/006_vit3d_candidate_2026-12-10.md`.
- El modo Qwen ahora usa una base local allowlisted con búsqueda BM25 y
  expansión de sinónimos español/inglés. Qwen solo selecciona citas literales;
  el adaptador valida que cada cita exista exactamente en una fuente recuperada
  y la app construye la respuesta. Si Qwen se abstiene, se muestran solo los
  extractos; respuestas inválidas van al fallback determinista.
- Pasaron 60 tests, incluyendo rutas de entrenamiento/evaluación de ViT3D,
  ranking RAG bilingüe, rechazo de citas no literales, abstención y validación
  de entradas ROI. AppTest anterior recorrió inferencia, LayerCAM, Guided
  Grad-CAM, oclusión, MC Dropout y contexto Validation. No se usó Test para
  escoger explicación ni arquitectura.
- Un smoke test con Qwen local seleccionó citas exactas para clase/score, ROI,
  límites de Grad-CAM y descripción de ViT3D; también se observó abstención en
  preguntas sin respuesta directa. Tests verifican que la abstención muestre
  solo los extractos recuperados y que una pregunta sin fuente no llame a
  Ollama.
- Se corrigió el error aparente de `ROIAttribution.cam_mass_fraction` en la
  app en vivo: el log confirmó que el proceso Streamlit antiguo arrancó a las
  11:24, antes de que `f13823d` añadiera los campos ROI a las 11:41, y conservó
  en memoria la clase anterior. Ese proceso paró tras el error a las 13:34; el
  servidor nuevo arrancó a las 13:35. Se comprobó el endpoint (`ok`) y pasaron
  los siete tests de inferencia ROI.

## Decisiones vigentes

- No presentar CDR como diagnóstico confirmado de Alzheimer; CDR ausente no es
  una etiqueta de control sano.
- La entrada del modelo es el volumen completo 3D; los tres cortes son vistas
  de control visual.
- `baseline` y `zscore_clip` son comparadores iniciales; CLAHE es una variante
  experimental, no asumida como mejor.
- El desequilibrio moderado (93 frente a 65) se compensa inicialmente con
  `pos_weight`. El piloto inicial no usó augmentation; después, dos
  comparaciones pareadas de augmentation `light` mostraron máximos de AUC
  0.7291→0.7679 y 0.7161→0.7766. Son resultados exploratorios de pocos seeds,
  no evidencia de generalización; se aplica solo a Train dentro de cada fold.
- Las decisiones de preprocesamiento/modelo se toman con Validation; Test se
  reserva para evaluación final una vez fijadas las decisiones.
- Para que los parámetros no se ajusten con datos futuros, el clipping P1/P99
  y la media/desviación del z-score se estiman con Train y se guardan. Se
  reutilizan sin recalcular en Validation/Test.
- El checkpoint se selecciona por ROC-AUC en Validation y el umbral se fija en
  esa misma partición maximizando Youden J (sensibilidad/especificidad con peso
  simétrico). Una vez congelados, Test se ejecuta una sola vez y no modifica
  ninguna decisión.
- Los gráficos y el texto visible de presentaciones se redactan en inglés;
  presentaciones con imágenes MRI derivadas se generan y conservan localmente,
  sin enviarlas a Claude ni a otros servicios externos.
- Hipocampo y amígdala se ofrecen como referencias anatómicas familiares para
  inspección exploratoria, no porque el Grad-CAM haya demostrado que el modelo
  las use o que estén afectadas. Para enseñar una región pequeña, la vista
  selecciona cortes que sí atraviesan su segmentación `aseg`.
- Las futuras mejoras de explicación deben compararse por estabilidad y
  fidelidad, no solo por nitidez. No se debe presentar el porcentaje de CAM
  dentro de una región como validación anatómica ni convertir el score sigmoid
  actual en probabilidad o percentil poblacional.
- LayerCAM, Guided Grad-CAM y oclusión son métodos exploratorios, no una
  validación de la explicación. Guided Grad-CAM puede producir mapas dispersos;
  la oclusión muestra cambios del score bruto al neutralizar bloques, no una
  explicación causal.
- El gráfico de contexto compara el score bruto con los 34 scores de
  Validation, que ya se usó para seleccionar checkpoint y umbral; no es una
  referencia poblacional independiente. MC Dropout presenta variabilidad de
  muestras del modelo, no un intervalo de confianza ni incertidumbre clínica.
- El resumen ROI compara masa de Grad-CAM con tamaño de cada región y su ratio;
  es descriptivo y no demuestra relevancia anatómica. Las parcellations
  FreeSurfer existentes se reutilizan; la inferencia manual solo puede mostrar
  esos contornos cuando se aporta una máscara alineada.
- ViT3D es un candidato from-scratch y no reemplaza el ResNet18 congelado. La
  selección de una arquitectura nueva requiere evaluación agrupada por sujeto
  y comparación en Validation; Test permanece fuera de esa decisión.
- El RAG usa extractos revisados, BM25, expansión bilingüe y citas exactas,
  sin embeddings o búsqueda remota. La salida extractiva y las validaciones
  reducen el riesgo de alucinación, pero no garantizan pertinencia perfecta ni
  verdad de las fuentes.

## Pendiente

- Ampliar el QC visual de máscaras es opcional para el prototipo de clase; la
  inspección existente es un spot-check, no una revisión anatómica exhaustiva.
- El estado remoto actual del Sweep `1nv9pl1w` no se consultó en esta tarea.
  Antes de reanudarlo, verificar W&B para evitar duplicar agentes; el Sweep no
  es requisito para repetir la evaluación final ya registrada.
- Evaluación externa, calibración e intervalos de incertidumbre validados, y
  robustez en cohortes mayores son extensiones de investigación, no requisitos
  para la demo de clase.
- Antes de exponer la demo en vivo, montar la unidad externa de datos y volver
  a generar los enlaces locales de `demo/subjects`; comprobar Ollama,
  `qwen2.5:3b` y Streamlit. La presentación incluye un flujo alternativo con
  carga manual y ejemplos guardados de Validation si Test no está disponible.
- Completar la comparación exploratoria de ViT3D con más de una semilla y
  revisar el checkpoint/curva de Validation antes de considerar cualquier
  promoción. Si se promoviera, faltaría implementar una explicación adecuada
  al transformer; el Grad-CAM actual y la inferencia en vivo solo soportan
  ResNet18.
- Evaluar cobertura, pertinencia de citas, abstenciones e intentos de prompt
  injection del RAG con un conjunto fijo de preguntas revisadas por persona.
  No describir el chatbot como libre de alucinaciones.
- `src/chatbot_app.py` incluye ejemplos guardados de Validation y un flujo de
  inferencia 3D en vivo. Este permite escoger un volumen del Test preparado en
  `demo/subjects/subject_001`, etc., o subir un T1 junto con una máscara
  cerebral alineada; los sujetos son enlaces simbólicos locales, no copias en
  Git. Se generan con `.venv/bin/python -m src.data.prepare_demo_subjects`.
  Usa el checkpoint
  ResNet18 3D congelado, el preprocesamiento `zscore_clip` ajustado en Train,
  el umbral fijo de Validation, Grad-CAM `layer3` y la segmentación FreeSurfer
  `aseg.mgz`. Si está alineada, muestra contornos seleccionables de hipocampo,
  amígdala y ventrículos laterales, además de un promedio descriptivo de CAM
  por estructura identificada; si existe `aparc+aseg.mgz`, incluye la corteza
  entorrinal. Ofrece LayerCAM y Guided Grad-CAM como mapas alternativos, una
  sensibilidad por oclusión de bloques 3D, masa Grad-CAM por ROI frente al
  tamaño de la región, distribución de scores de Validation y MC Dropout.
  Estas vistas son descriptivas; Guided Grad-CAM puede ser disperso y ninguna
  de ellas demuestra fidelidad anatómica, causalidad o incertidumbre calibrada.
  No utiliza etiquetas Test para inferencia ni para responder, no calcula
  métricas ni ajusta parámetros.
  Las cargas manuales se procesan localmente y sus copias temporales en disco
  se eliminan tras inferencia; Streamlit conserva los bytes en la sesión hasta
  que esta termina. No se verifica que pertenezcan a Test.
  el chatbot recibe solo el resultado estructurado, fragmentos recuperados y el
  texto del usuario; no ve la MRI, la segmentación ni el mapa visual, solo el
  resumen numérico regional si está disponible. En modo local, Qwen selecciona
  extractos exactos de una base curada; la aplicación valida y cita las fuentes
  o muestra los extractos recuperados si Qwen se abstiene. Se inicia con
  `.venv/bin/streamlit run src/chatbot_app.py`; el modo guardado no necesita
  datos ni checkpoint, pero el flujo en vivo sí. Guía: `docs/chatbot_prompt.md`;
  preguntas sugeridas: `demo/demo_questions.txt`; instrucciones y mapeo de
  carpetas: `demo/README.md`.
- Si se desmonta la unidad externa, los enlaces locales de `demo/subjects`
  dejarán de resolver. Tras volver a montar `/run/media/luisinho/Datos/Data/images`,
  comprobarlos o regenerarlos con `.venv/bin/python -m
  src.data.prepare_demo_subjects`.
- Se añadió un modo Ollama local opcional con fragmentos curados, citas
  permitidas, validación JSON y fallback determinista. El 2026-11-29 se instaló
  Ollama 0.40.19 en `~/.local/opt/ollama` (sin instalación de sistema por falta
  de privilegios sudo) y se descargó `qwen2.5:3b` (1.9 GB) en el almacenamiento
  local de Ollama. Una respuesta real pasó la validación del adaptador y el
  flujo Streamlit; esto es solo una comprobación funcional, no una evaluación
  de calidad semántica. Para usarlo, iniciar `ollama serve`; la app se conecta
  exclusivamente a `127.0.0.1:11434`. El modo determinista sigue por defecto.
- El 2026-11-22 se compararon Grad-CAM de `layer2` (mapa 16³), `layer3`
  (mapa 8³) y `layer4` (mapa 4³) del mismo checkpoint final en los mismos dos
  sujetos de Validation:
  `OAS1_0001` (CDR 0, predicho CDR > 0, sigmoid score 0.4976) y `OAS1_0031`
  (CDR > 0, predicho CDR > 0, sigmoid score 0.9597). Las figuras muestran la
  MRI nativa 256³ y usan cortes centrales comunes por sujeto. Interpolar el
  mapa a la cuadrícula nativa facilita el contexto, pero no recupera detalle
  espacial ni acredita localización anatómica. `layer2` tiene una cuadrícula
  más fina, aunque el usuario prefiere visualmente `layer3` para la presentación;
  es una decisión de legibilidad, no una conclusión de fidelidad. No se
  establece una capa ganadora. En `layer2`, ocho perturbaciones de
  ruido leve por ejemplo dieron similitud coseno media 0.99988/0.99994 y ningún
  cambio de predicción; esto solo comprueba estabilidad a ese ruido en esos dos
  casos. Comparación limitada a Validation, sin consultar Test.
- Seis figuras y metadatos están en `outputs/gradcam/final_seed44/`; el
  método, límites y comando reproducible están en
  `docs/experiments/005_gradcam_demo_2026-11-22.md`. Las figuras e informe
  actualizados se copiaron a `presentacion/` y `presentacion.zip`.
- Si se implementa el chatbot, la vista axial con `layer3` puede ser la
  presentación inicial por preferencia visual del usuario. Conviene permitir
  recorrer cortes y ofrecer vistas/capas alternativas; no implica que esa
  atribución sea más fiel ni que una captura represente todo el mapa 3D.
- Próximo paso del chatbot: probar el flujo en vivo y el modo LLM con preguntas
  variadas, abstenciones, datos ausentes e intentos de prompt injection;
  revisar respuestas y citas antes de cualquier demo. No volver a usar Test
  para selección ni métricas. No enviar MRI/IDs ni afirmar anatomía a partir
  de Grad-CAM.
- Hoja de ruta compartida para cerrar el baseline, implementar el chatbot y
  planificar atención/VLM sin reutilizar Test:
  `docs/ROADMAP.md`.
- Este estado, `docs/changes/README.md` y el registro
  `docs/experiments/001_normalization_comparison.md` son el punto de continuidad
  compartido que debe actualizarse en las siguientes sesiones.
