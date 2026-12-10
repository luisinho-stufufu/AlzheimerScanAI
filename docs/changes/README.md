# Cambios implementados

Registra aquí cada cambio relevante, idealmente con fecha, objetivo, archivos
afectados y validación realizada. Para cambios grandes, crea un archivo propio
con una descripción detallada.

## 2026-12-10 — Reinicio de Streamlit por objetos ROI obsoletos

- El error `ROIAttribution.cam_mass_fraction` venía de un proceso Streamlit
  antiguo que arrancó antes de que `f13823d` añadiera esos campos y conservaba
  la clase anterior en memoria; la definición actual es correcta.
- El proceso antiguo paró tras el error a las 13:34 y el servidor nuevo arrancó
  a las 13:35. El endpoint de salud respondió `ok` y pasaron los siete tests de
  inferencia ROI; no se calcularon métricas.

## 2026-12-10 — ViT3D experimental y RAG extractivo local

- Se añadió `ViT3D`, un MONAI ViT 3D pequeño inicializado desde cero (patches
  16³, cuatro bloques transformer, sin pesos preentrenados), al pipeline de
  entrenamiento, CV agrupada y evaluación. ResNet18 sigue siendo el modelo
  congelado de la demo; el candidato solo se compara dentro de Train y no usa
  Test para decidir.
- Se reemplazó el solapamiento simple de tokens del chatbot por BM25 local con
  aliases bilingües y una base allowlisted de extractos revisados. Qwen puede
  seleccionar citas exactas, no redactar texto libre; el código verifica
  fuente y substring, construye las referencias y muestra extractos al
  abstenerse. La salida inválida usa el fallback determinista.
- Se añadió `demo/rag_eval_questions.txt` con casos de cobertura, respuesta
  basada en el resultado, falta de evidencia e inyección de prompt. Estos son
  smoke checks y no garantizan cero alucinaciones.
- Se ejecutó una sola CV 3-fold de ViT3D dentro de Train: AUC ROC media máxima
  `0.71282` en época 1. Es exploratoria, de un seed y no usa Validation oficial
  ni Test. El registro reproducible está en
  `docs/experiments/006_vit3d_candidate_2026-12-10.md`.
- Validación: 60 tests, compilación Python y `git diff --check`; smoke test con
  Qwen local para citas de score/clase, ROI, límites Grad-CAM y candidato
  ViT3D.

## 2026-12-10 — Métodos de explicación y contexto para inferencia 3D

- Se añadieron LayerCAM, Guided Grad-CAM, sensibilidad por oclusión 3D y
  muestreo MC Dropout al flujo de inferencia en vivo. Se reutilizan las
  segmentaciones FreeSurfer disponibles, incluida la corteza entorrinal de
  `aparc+aseg.mgz`; no se instaló un segundo segmentador.
- La UI muestra resúmenes descriptivos de masa CAM por región y tamaño ROI,
  score bruto del caso junto a Validation y variabilidad MC Dropout. Guided
  Grad-CAM puede producir mapas dispersos. Estas visualizaciones no prueban
  fidelidad anatómica, causalidad, calibración ni rendimiento.
- Archivos principales: `src/models/explainability_3d.py`,
  `src/models/live_inference.py`, `src/chatbot_app.py`,
  `src/data/prepare_demo_subjects.py`, `src/models/chatbot_responses.py`,
  `requirements.txt`, tests de explicación/inferencia/preparación y
  `demo/README.md`.
- Validación: 51 tests; AppTest de inferencia, LayerCAM, Guided Grad-CAM,
  oclusión, MC Dropout y contexto Validation sin excepciones; smoke test con
  casos de Validation y revisión de visualizaciones. No se reentrenó el modelo
  ni se obtuvieron métricas nuevas; Test no se usó para seleccionar métodos.

## 2026-12-10 — Presentación de diez minutos

- Se creó `presentacion/build_10min_deck.py` para generar un PPTX de nueve
  diapositivas en inglés, un gráfico comparativo Validation/Test y una copia
  PDF. `presentacion/Guion_10min.md` contiene notas en español y tiempos para
  una exposición aproximada de 9:40.
- El contenido usa las métricas ya publicadas en el informe 004 y los dos
  ejemplos Grad-CAM `layer3` de Validation; no se ejecutó ningún experimento ni
  se afirman métricas nuevas. No se envió material a Claude ni a otro servicio.
- PPTX, PDF y gráfico generado se excluyen de Git porque incluyen figuras
  derivadas de MRI; el script y la documentación permanecen disponibles para
  regenerar localmente.
- Validación: conversión a PDF con LibreOffice, comprobación de nueve páginas,
  inspección visual de las nueve diapositivas, comprobación del texto extraído
  y revisión visual de los valores del gráfico.

## 2026-12-10 — Reanudación de demo con disco externo

- Se verificó el montaje de `/run/media/luisinho/Datos/Data/images` y se
  regeneraron/verificaron los enlaces locales a los 34 sujetos Test, cada uno
  con T1, brainmask y FreeSurfer `aseg.mgz`. Los datos permanecen en el disco;
  no se copian al repositorio.
- Se inició la app local en `http://127.0.0.1:8501` y su endpoint de salud
  respondió `ok`. No se ejecutó una nueva inferencia ni se generaron métricas.
- Actualizado `docs/PROJECT_STATUS.md` con el estado del disco, los enlaces y
  el servidor local.

## 2026-12-10 — Centrado de cortes en estructuras aseg

- Se investigó por qué no aparecía la amígdala: los IDs FreeSurfer 18/54 sí
  existen (2,701 voxels en Test #1), pero los cortes centrales de cerebro
  tenían cero voxels de amígdala en los tres planos.
- La UI ahora permite centrar cada plano en el corte con mayor sección de una
  estructura seleccionada; amígdala es la selección predeterminada si está
  entre los contornos activos. Si esa etiqueta no existe, la UI informa que
  usará cortes centrales.
- Se aclaró que hipocampo y amígdala son referencias anatómicas para contexto,
  no regiones demostradas por Grad-CAM como relevantes o afectadas.
- Validación: seis tests focalizados, compilación Python, AppTest de la vista
  Live 3D y render local de Test #1 inspeccionado en axial/coronal/sagital;
  endpoint Streamlit saludable. No se calcularon métricas.

## 2026-12-10 — Evaluación de mejoras de explicación e incertidumbre

- Se revisó la viabilidad de LayerCAM/Guided Grad-CAM, oclusión, cuantificación
  regional, segmentación adicional, distribuciones de scores y TTA/MC Dropout.
- Se confirmó que `aparc+aseg.mgz` ya existe para los 34 sujetos Test preparados
  y contiene etiquetas entorrinales 1006/2006; evita necesitar otro segmentador
  para esa cohorte, sujeto a validar alineamiento/calidad en la partición de
  desarrollo antes de usarla.
- Se documentó como propuesta (no implementada ni evaluada) priorizar
  comparaciones de mapas y slices ROI en Validation, y considerar resúmenes
  regionales/uncertainty solo con controles y lenguaje descriptivo. No se
  generaron métricas ni se usó Test para decisiones del modelo.

## 2026-11-22 — Preferencia visual por layer3

- Se registró la preferencia del usuario por Grad-CAM de `layer3` para la
  presentación y como vista inicial candidata del chatbot, manteniendo axial
  como orientación principal.
- Se aclara en el informe y el estado que es una decisión de legibilidad, no
  una afirmación de superior fidelidad. El prompt conserva alternativas de
  capa/vista y el aviso de saliencia exploratoria.
- Se sincronizó el informe copiado en la presentación y se actualizó el ZIP.

## 2026-11-22 — Hoja de ruta para próximas sesiones

- Se creó `docs/ROADMAP.md` con fases, criterios de cierre y salvaguardas para
  chatbot, comparación futura de atención y evaluación exploratoria de VLM.
- Se deja explícito que el Test ya se consumió y no debe reutilizarse para
  seleccionar futuras variantes.
- Se enlazó la hoja de ruta desde `docs/PROJECT_STATUS.md`.

## 2026-11-22 — Prompt y salvaguardas para chatbot explicativo

- Se creó `docs/chatbot_prompt.md` con pasos de implementación, contrato JSON,
  prompt de sistema y casos de prueba recomendados.
- El prompt limita el chatbot a explicar resultados estructurados del modelo;
  prohíbe inferir diagnósticos, hallazgos anatómicos o datos no proporcionados.
  El documento aclara que el prompt no garantiza cero alucinaciones y requiere
  validación de esquema, límites de aplicación y pruebas adversas.
- Se actualizó `docs/PROJECT_STATUS.md`; no se implementó ni conectó un chatbot.
- Validación: revisión documental y `git diff --check`.

## 2026-11-24 — Demo local determinista para explicar resultados

- Se creó `src/chatbot_app.py`, una interfaz Streamlit que presenta dos
  ejemplos Validation y sus Grad-CAM `layer3` precomputados. Funciona con los
  artefactos portables en `presentacion/figuras/gradcam/`; no necesita MRI
  montadas, checkpoint ni red.
- Las respuestas son plantillas deterministas validadas contra score/umbral;
  limitan explicación a la regla de decisión y a los límites del Grad-CAM.
  No procesa MRI nuevas, no usa Test ni envía datos a servicios externos.
- Se añadió Streamlit a `requirements.txt`, tests para respuestas y guía de
  ejecución en README/`docs/chatbot_prompt.md`. La UI declara que solo dispone
  de figuras precomputadas de tres vistas; la navegación axial queda pendiente
  de tener los volúmenes disponibles.
- Validación: 31 tests pasaron; módulos compilados, artefactos cargados desde
  la carpeta de presentación sin dataset; Streamlit AppTest cargó la interfaz y
  verificó la respuesta de chat; health endpoint HTTP respondió `ok`;
  integridad del ZIP y `git diff --check` correctos. Después se corrigió el
  arranque para añadir la raíz del repositorio al importar `src`; AppTest
  también cargó la app ejecutándose desde `/tmp`.

## 2026-11-24 — Respuestas del chatbot en inglés

- Se cambiaron a inglés las respuestas deterministas sobre clasificación,
  score/umbral, Grad-CAM y límites diagnósticos; se mantienen disparadores
  para preguntas en español o inglés.
- Se actualizaron los tests y la especificación del prompt.

## 2026-11-27 — Adaptador opcional de LLM local fundamentado

- Se añadió `src/models/chatbot_knowledge.py`, con una allowlist de cuatro
  fragmentos curados sobre alcance CDR, regla de decisión, preprocesamiento y
  límites de Grad-CAM, y recuperación determinista por relevancia.
- Se añadió `src/models/chatbot_llm.py`, un adaptador solo-local a Ollama en
  `127.0.0.1:11434`; envía resultado validado sin MRI, ID de participante ni
  ground truth. Rechaza modelo/respuesta/citas inválidas y añade referencias
  documentales a las citas permitidas. La conexión evita explícitamente
  proxies HTTP del entorno.
- La UI ahora ofrece modo LLM opcional; conserva el modo determinista por
  defecto y respuesta de seguridad fija para preguntas diagnósticas. Ante error
  de runtime, JSON o cita, muestra fallback determinista.
- No se instaló Ollama ni se descargaron pesos. Se propone `qwen2.5:3b` como
  valor inicial, pero la calidad debe probarse con ese modelo antes de demo.
- Añadidas pruebas con endpoint simulado para formato, citas, privacidad,
  validación y recuperación; no prueban calidad semántica de un modelo real.
- Pasaron 37 tests; la UI siguió cargando en modo determinista por defecto,
  compilación Python y `git diff --check` correctos.

## 2026-11-29 — Instalación local de Ollama y modelo

- Se instaló Ollama 0.40.19 en `~/.local/opt/ollama` y se añadió el comando
  `~/.local/bin/ollama`, sin privilegios de sistema. Se verificó el checksum
  SHA-256 del archivo oficial descargado.
- Se descargó `qwen2.5:3b` (1.9 GB) en el almacenamiento local de Ollama; el
  runtime utilizó la GPU NVIDIA disponible durante la comprobación.
- Una respuesta real se generó mediante el adaptador y otra comprobación pasó
  por Streamlit; ambas pasaron validación de estructura/citas. Es una prueba
  funcional puntual, no una evaluación de calidad semántica.
- El servicio no quedó configurado como servicio de sistema: iniciar
  `ollama serve` en una terminal antes de usar el modo LLM. La app solo llama a
  `127.0.0.1:11434`; el modo determinista continúa como predeterminado.

## 2026-11-29 — Inferencia 3D en vivo para la demo

- Se añadió selección de volúmenes del Test preparado y carga temporal de un
  T1 3D con su máscara cerebral alineada en MGZ/NIfTI. La interfaz no muestra
  etiquetas Test ni las usa en la inferencia.
- Se generó `demo/subjects/subject_001` y las carpetas numeradas restantes con
  enlaces simbólicos locales a T1/máscara del Test; `.gitignore` evita
  versionar los archivos de neuroimagen. El selector usa el mismo orden
  estable por código de participante.
- Se reutilizan el checkpoint ResNet18 3D, los parámetros `zscore_clip`
  ajustados exclusivamente en Train y el umbral fijo seleccionado en
  Validation. Se calcula Grad-CAM `layer3` y se muestra en tres planos
  centrales, rotulado como saliencia exploratoria.
- Se pueden añadir preguntas o texto sobre el resultado. Ollama recibe solo
  el resultado validado, citas recuperadas y el texto, nunca MRI, volúmenes
  aseg, IDs ni etiquetas.
  Las copias temporales en disco se eliminan tras la inferencia;
  Streamlit conserva los bytes de la carga en la sesión local hasta que termina.
  No se comprueba su pertenencia al Test.
- Se añadió `demo/demo_questions.txt` con preguntas sugeridas. Los resultados
  Test son solo demostrativos: no recalcular métricas ni ajustar el modelo,
  umbral o selección a partir de ellos.

## 2026-12-10 — Superposición anatómica y resumen Grad-CAM por estructura

- Se añadió carga/alineamiento de `aseg.mgz` y opción para aportar una
  segmentación FreeSurfer en cargas MRI manuales.
- La figura permite superponer contornos seleccionables de hipocampo, amígdala
  y ventrículos laterales. Una tabla muestra el número de voxels y la media de
  Grad-CAM normalizado para regiones aseg conocidas.
- El LLM local recibe solo ese resumen numérico agregado, nunca el volumen MRI,
  el mapa ni el volumen de segmentación. El prompt explica que las medias son
  descriptivas y no prueban anomalía, causalidad ni calidad de segmentación.
- Se añadieron tests para geometría/afinidad, agregación por etiquetas,
  privacidad del payload y generación de carpetas. El smoke test del modelo
  congelado con volúmenes sintéticos produjo figura y resumen, sin generar
  métricas experimentales.

## 2026-11-22 — Layer2, estabilidad y vista axial para Grad-CAM

- Se añadió `layer2` (mapa de características 16³) a la comparación de
  `layer2`/`layer3`/`layer4` para los mismos dos ejemplos de Validation.
- Se midió en `layer2` la estabilidad ante ocho perturbaciones independientes
  de ruido gaussiano en-máscara (σ=0.03), con clase de atribución fijada a la
  predicción original. La similitud coseno media fue 0.99988 y 0.99994; no hubo
  cambios de predicción. Se limita explícitamente la conclusión a dos casos y
  a este tipo de perturbación.
- El material de presentación recomienda axial como vista inicial legible,
  manteniendo navegación por cortes y vistas ortogonales opcionales para no
  presentar una sola rebanada como explicación completa del volumen 3D.
- Se actualizaron informe 005, estado, presentación autocontenida y ZIP.
  Pasaron las 26 pruebas del proyecto, compilación del módulo,
  `git diff --check` e integridad del ZIP.

## 2026-11-22 — Comparación de capas y visualización nativa de Grad-CAM

- Se amplió `src/models/gradcam_3d.py` para generar mapas de `layer3` y
  `layer4` del mismo checkpoint para los mismos dos sujetos de Validation.
  Los mapas se muestran sobre la MRI nativa con cortes centrales comunes por
  sujeto; no se consultó Test.
- Las activaciones 8³ (`layer3`) y 4³ (`layer4`) se interpolan para visualizar
  en la grilla 256³. Se documenta que el remuestreo no recupera detalle ni
  demuestra localización anatómica; la comparación no establece una capa
  universalmente mejor.
- Se actualizaron el informe 005, el estado compartido y el material de
  presentación con cuatro figuras y metadatos de comparación.
- Pasaron 25 tests de Grad-CAM y pipeline, compilación del módulo y
  `git diff --check`. La generación con el checkpoint final terminó con los
  dos casos esperados; las cuatro figuras se inspeccionaron visualmente.

## 2026-11-22 — Demo exploratoria de Grad-CAM 3D

- Se añadió `src/models/gradcam_3d.py` para generar mapas Grad-CAM del `layer4`
  de ResNet18 para dos sujetos elegidos determinísticamente de Validation, uno
  por clase verdadera. No se accedió a Test.
- Se generaron tres planos superpuestos para `OAS1_0001` (CDR 0, predicción
  CDR > 0, sigmoid score 0.4976) y `OAS1_0031` (CDR > 0, predicción CDR > 0,
  sigmoid score 0.9597), usando el umbral congelado 0.42147. Los scores no
  están calibrados.
- Figuras y metadatos locales en `outputs/gradcam/final_seed44/`; informe con
  método, interpretación, advertencias y comando reproducible en
  `docs/experiments/005_gradcam_demo_2026-11-22.md`.
- Las figuras fueron inspeccionadas; se eligen cortes con mayor suma de
  atribución por plano. El mapa se interpola desde la activación a la entrada
  64³ y es una visualización de saliencia, no localización anatómica validada.
- Pasaron 23 tests de Grad-CAM y pipeline, compilación del módulo y
  `git diff --check`. No se añadieron dependencias.

## 2026-11-20 — Reanudación corta del Sweep

- Se verificó que no había procesos W&B ni entrenamiento activos tras la
  ejecución anterior; el Sweep `1nv9pl1w` seguía marcado como RUNNING.
- W&B registraba 16 runs: 15 terminados y 1 crasheado. El mejor run registrado
  fue `curious-sweep-3` con AUC CV máxima 0.768468, seguido por
  `atomic-sweep-6` con 0.761649 y `leafy-sweep-13` con 0.757762.
- Se lanzó de nuevo el mismo Sweep con un agente limitado a cinco trials,
  evitando lanzar un barrido nuevo o duplicar agentes.
- El primer trial nuevo es `h9qc4d3l` / `wise-sweep-17`, con Adam, LR
  1.9618e-4, batch 1, dropout 0.2 y weight decay 0.001.
- El bloque terminó tras cinco ejecuciones; sus AUC máximas fueron 0.753503,
  0.730764, 0.720570, 0.734976 y 0.763231. Ninguno superó la referencia previa
  0.7791 ni al líder del Sweep `curious-sweep-3` con 0.768468.
- Se inició una réplica del líder con `model_seed=43`, manteniendo folds,
  augmentation y preprocesamiento idénticos, para contrastar con seed 42 sin
  usar Validation/Test.
- La réplica terminó con AUC CV máxima 0.74536 frente a 0.768468 con seed 42;
  el líder no se considera estable ni se ha usado Validation/Test para
  selección final.
- Se añadió `--weight-decay` a la CLI de entrenamiento final y se dejó registrada
  esa configuración en checkpoint, W&B y `run_config.json`. No se ejecutaron
  la tercera réplica, el entrenamiento final ni la evaluación Test.
- Se preparó el runbook exacto de tercera réplica, entrenamiento final con
  Validation y evaluación final única de Test en
  `docs/experiments/002_wandb_sweep_resume.md`.

## 2026-11-21 — Cierre experimental con Validation y Test

- Se completó la réplica CV seed 44 con folds agrupados seed 42 y sin W&B:
  AUC máxima media 0.75490 (época 6), final 0.73656. Las tres inicializaciones
  del candidato dieron 0.76847, 0.74536 y 0.75490.
- Se entrenó ResNet18 3D con Train completo; Validation seleccionó el checkpoint
  de época 11/12 (ROC-AUC 0.78929). Youden J en Validation fijó el umbral
  `0.42147454619407654`.
- Se ejecutó Test una sola vez con modelo y umbral congelados: ROC-AUC 0.7500,
  accuracy 0.7353, sensibilidad 0.5714, especificidad 0.8500 y F1 0.6400
  (34 sujetos). No se ajustó ninguna decisión tras ver Test.
- `src/models/metrics.py` permite calcular métricas con umbral explícito y
  seleccionar reproduciblemente el umbral que maximiza Youden J.
  `src/models/evaluate.py` permite seleccionar umbral solo en Validation y
  registrar el umbral y método en JSON. El checkpoint registra optimizer,
  learning rate y weight decay.
- Se documentó la ejecución y sus limitaciones en
  `docs/experiments/004_final_evaluation_2026-11-21.md`; se actualizó el
  runbook y los documentos compartidos. Pasaron 20 tests, compilación Python,
  CLI de evaluación y `git diff --check`.
- Las métricas se reportan como resultado de una partición pequeña y no como
  diagnóstico de Alzheimer ni evidencia de generalización externa.

## 2026-11-19 — Reanudación del Sweep y auditoría de datos

- Se confirmó que la unidad externa de MRI vuelve a estar montada; el audit
  completo verificó 226/226 sujetos, máscaras y volúmenes sin errores.
- Se generó `outputs/data_qc/expanded_mask_visual_check.png`, QC visual de seis
  sujetos estratificados por partición/clase y tres planos; no es una revisión
  anatómica exhaustiva.
- Se restauró `pytest` en `.venv` porque faltaba el ejecutable y pasaron los
  16 tests de `tests/test_data_pipeline.py`; no se cambió `requirements.txt`.
- Tras autorización, se reanudó el Sweep remoto existente `1nv9pl1w`, con
  límite de hasta 21 ejecuciones adicionales. Primer run completo `rnz6ad9x`:
  peak AUC 0.67556 en época 2, final 0.59861, duración 1430.9 s, pico GPU
  2.48 GB. Segundo run `km0k4wcy`: peak AUC 0.72371 en época 9, final
  0.68845, duración 1418.6 s, pico GPU 2.48 GB. Ninguno supera la referencia
  previa 0.7791; `jc36bwuc` es el siguiente run activo.
- El preflight y el seguimiento se documentan en
  `docs/experiments/003_sweep_execution_2026-11-19.md`.

## 2026-10-19 — Material de presentación del proyecto

- Se añadió `docs/PresentacionProyecto.md`: guion en español con explicación
  no técnica y técnica por diapositiva, preparación del dataset, particiones,
  decisiones de modelado, resultados exploratorios, limitaciones y roadmap.
- Se crearon `Graphics/project_phases.svg`, `dataset_journey.svg`,
  `data_preparation_pipeline.svg` y `final_project_vision.svg`, además de
  `docs/experiments/figures/005_experiment_results_summary.svg`. Todos los
  textos visibles de las figuras están en inglés.
- Se actualizaron `Graphics/3d_experiment_pipeline.svg`, su índice y el guion
  bilingüe para reflejar que ya existen tres trials W&B válidos, mientras
  Validation/Test oficiales siguen pendientes.
- Las nuevas figuras resumen experimentos existentes; no se ejecutó ningún
  entrenamiento ni se añadieron métricas experimentales.

## 2026-10-17 — Estructura inicial

- Se creó la estructura modular para notebooks, código fuente, configuración,
  modelos, datos y resultados.
- Se enlazaron las imágenes originales desde el disco externo.
- Se inicializó el repositorio Git y se añadieron las dependencias base.

## 2026-10-17 — Preparación binaria de OASIS-1

- Se añadió un generador reproducible de particiones por sujeto para `CDR = 0`
  frente a `CDR > 0`, con semilla fija y manifiestos locales.
- Se organizó un volumen T1 procesado por sujeto mediante enlaces simbólicos,
  sin copiar ni modificar el conjunto original.
- Se documentaron explícitamente las etiquetas ausentes y los sujetos sin
  volumen T1 disponible en los directorios locales.
- Se añadieron gráficos de distribución de CDR y de particiones; todo el texto
  visible de los gráficos se mantiene en inglés.

## 2026-10-17 — Inspección visual de volúmenes por partición

- Se añadió `notebooks/01_inspect_split_images.ipynb` para cargar un sujeto
  determinista de entrenamiento, validación y test y mostrar sus cortes
  centrales axial, coronal y sagital.
- Se añadió `nibabel` a las dependencias para leer volúmenes FreeSurfer MGZ.
- Se verificó la ejecución de las celdas contra tres volúmenes T1 locales.

## 2026-10-17 — Investigación y comparación de normalización

- Se documentaron los pasos de corrección de bias/intensidad y normalización
  confirmados en el `recon-all.log` de FreeSurfer incluido con los datos.
- Se recomendaron control de calidad de máscaras y comparación de T1 FreeSurfer
  frente a z-score dentro de máscara como baseline, sin asumir que sea la opción
  clínicamente óptima.
- Se añadió un notebook con comparación visual e histogramas sobre un sujeto
  de entrenamiento.

## 2026-10-18 — Auditoría y carga de volúmenes 3D

- Se añadió una auditoría reproducible de imágenes T1, máscaras, geometría,
  intensidades, etiquetas y separación de sujetos entre particiones.
- Se añadió un cargador de volúmenes completos en orientación canónica y
  resolución original, con z-score por sujeto opcional y explícito.
- Los informes y las comprobaciones se guardan localmente; el flujo no modifica
  los volúmenes originales ni usa test para seleccionar preprocesamiento.

## 2026-10-18 — Pipeline de entrenamiento 3D y prevención de leakage

- Se añadió un preprocesador con baseline, clipping P1/P99 y z-score enmascarado
  con parámetros ajustados solo en Train, además de CLAHE opcional.
- Se añadieron Dataset 3D, modelos MONAI ResNet18/DenseNet121, pérdida BCE con
  `pos_weight`, métricas, entrenamiento, evaluación y configuración W&B Sweep.
- Se documentó explícitamente `Data Leakage Prevention` y se creó un estado
  compartido para que siguientes tareas puedan continuar desde lo pendiente.
- Se corrigió el notebook 03 para localizar la raíz del repositorio antes de
  importar `src`; se registraron el kernel de Python 3.14 y parámetros Train-only
  locales para el primer baseline.
- Se validaron 10 pruebas, la auditoría de 226 sujetos, la carga de tensores 3D
  y un forward de ResNet18/DenseNet121. El ciclo completo pasó un smoke test
  sintético de una época; no se entrenó/evaluó un modelo con datos reales.
- No hay resultados de entrenamiento aún; la comparación y las métricas están
  marcadas como pendientes, no estimadas.

## 2026-10-18 — Búsqueda de modelos 3D y flujo de experimentación

- Se incorporó CV estratificada agrupada por sujeto dentro de Train para
  comparar configuraciones sin usar Validation/Test oficial en el Sweep.
- Se configuró el Sweep Bayesiano de W&B para maximizar ROC-AUC media de los
  folds, con Hyperband, resolución inicial 64³ y batch size 1–2.
- Se añadió un smoke test sintético que ejecuta todas las épocas y folds de
  CV, además de comprobar que los modelos persisten durante las épocas.
- Se añadió `Graphics/3d_experiment_pipeline.svg` para presentaciones y se
  actualizaron README, protocolo Experimental 001 y estado compartido.
- Se instaló PyTorch `2.11.0+cu128`; se verificaron CUDA 12.8, RTX 5070 Laptop,
  forward ResNet18 y pasos sintéticos de entrenamiento de ambas arquitecturas.
- Pasaron 12 pruebas, el smoke test de CV (3 folds x 2 épocas), validación de
  CLI/YAML y parseo XML del SVG.
- El pico asignado en pasos sintéticos 64³ fue 0.69 GiB para ResNet18 y
  0.27 GiB para DenseNet121; medir con MRI reales antes de ampliar la carga.
- Sigue pendiente el Sweep; el piloto real de baseline (3 épocas) y sus
  resultados exploratorios están anotados en el informe 001. No hay selección
  final ni evaluación oficial de Validation/Test.

## 2026-10-18 — Piloto baseline 3D con MRI reales

- Se ejecutó ResNet18 3D con entrada 64³, batch 1 y 3-fold CV agrupada por
  sujeto dentro de Train, durante 3 épocas. No se usaron Validation/Test
  oficiales; no se aplicó augmentation.
- ROC-AUC media por fold: 0.5674, 0.5173 y 0.4595 en las épocas 1–3. Por la
  brevedad del piloto y la variabilidad de métricas por umbral, estos números
  son exploratorios, no una estimación de rendimiento final.
- Se añadió tabla de resultados y gráfica enlazada en
  `docs/experiments/001_normalization_comparison.md`; los artefactos detallados
  permanecen localmente en `outputs/cross_validation/`.
- Se documentó el uso inicial de `pos_weight` para el desequilibrio moderado
  (93/65) y se reservó augmentation como factor de comparación separado.

## 2026-10-18 — Igualación de máscara y comparación controlada

- Auditoría de Train: los 158 volúmenes tenían intensidades no nulas fuera de
  la máscara; el cerebro ocupa en media 8.74 % del volumen.
- El baseline se corrigió para conservar las intensidades originales dentro
  de la máscara y poner el fondo en cero, igualando el campo de entrada de las
  variantes normalizadas. Se aplica máscara también después de redimensionar.
- El registro de CV incluye métricas y pérdidas de cada fold para observar la
  variabilidad entre grupos, además de los promedios.
- Se completó una comparación en MRI reales, baseline enmascarado vs
  `zscore_clip`, con 3 folds x 8 épocas y parámetros idénticos. ROC-AUC media
  máxima observada: 0.5642 (baseline, época 6), 0.6817 (z-score, época 8).
- Se añadió gráfica de tres paneles con AUC, F1 y pérdida al informe 001. La
  variabilidad por fold/época y selección del máximo se documentan como
  limitaciones exploratorias.
- El piloto anterior se conserva en el informe, explícitamente como protocolo
  anterior no comparable, porque incluía intensidades fuera de máscara.
- Siguiente paso: prolongar a 12–15 épocas y repetir la variante principal con
  otra semilla antes de iniciar el Sweep.

## 2026-10-18 — Comparación extendida de 3D MRI

- Se completaron tres corridas de 12 épocas: baseline enmascarado seed 42,
  `zscore_clip` seed 42 y `zscore_clip` seed 43. Todas usan ResNet18 3D,
  entrada 64³, batch 1, AdamW, learning rate `1e-4`, dropout 0.2 y CV agrupada
  por sujeto de 3 folds dentro de Train.
- ROC-AUC media máxima: 0.5766 (baseline, época 8), 0.7548 (z-score, época 9)
  y 0.7451 (z-score, época 10). Ambas corridas z-score muestran caída marcada
  de la pérdida Train frente a Validation, indicio de sobreajuste.
- La segunda semilla cambia la asignación de folds además de la inicialización;
  esta limitación quedó explicada en el informe. No se usaron Validation/Test
  oficiales ni W&B.
- Se consolidaron resultados, artefactos y gráfica en el informe
  `docs/experiments/001_normalization_comparison.md`.
- La brecha Train/Validation motivó pruebas controladas de regularización;
  su resultado se registra en la entrada siguiente.

## 2026-10-18 — Pruebas de regularización y weight decay explícito

- Completadas cuatro corridas controladas de `zscore_clip`, 12 épocas y los
  mismos folds seed 42: ajuste de referencia, dropout 0.5, LR `3e-5` y dropout
  0.5 con weight decay `0.05`.
- Ninguna configuración mejoró el ROC-AUC del ajuste de referencia (0.7548);
  las variantes con dropout/weight decay redujeron la brecha de pérdida en
  distinta medida, pero también el AUC. Bajar el LR no evitó el sobreajuste.
- CV acepta ahora `--weight-decay`, conserva los defaults existentes si se
  omite y registra el valor efectivo en la configuración de la corrida.
- No se usaron Validation/Test oficiales ni W&B. Resultados y gráfica:
  `docs/experiments/001_normalization_comparison.md`.

## 2026-10-18 — CLAHE y control visual de máscaras

- Comparación controlada de CLAHE frente a `zscore_clip`: mismos 3 folds
  agrupados por sujeto, seed 42, ResNet18 y 12 épocas. El mejor AUC medio fue
  0.5310 con CLAHE frente a 0.7548 con z-score; no se avanza CLAHE.
- Revisión exploratoria de cuatro overlays de Train en las tres vistas, sin
  defectos groseros aparentes. La muestra no constituye una validación
  anatómica completa.
- Se añadió caché en memoria de muestras CLAHE por Dataset para evitar repetir
  la costosa transformación 3D en cada época. No altera los tensores
  transformados; 14 pruebas pasan.
- Gráficas, salidas locales, limitaciones y siguiente paso están en el informe
  central de experimentos.

## 2026-10-18 — Semillas de folds y modelo separadas

- La CV acepta `--fold-seed` y `--model-seed` para conservar las particiones y
  el orden de muestreo de minibatches mientras se cambia la inicialización del
  modelo. `--seed` mantiene compatibilidad como valor por defecto.
- Completadas dos corridas pareadas `zscore_clip` con `fold_seed=42`,
  minibatches fijados y `model_seed=42/43`. AUC máximas: 0.7391 y 0.7161;
  la diferencia pequeña es alentadora pero dos inicializaciones no establecen
  generalización. Sin Validation/Test oficiales.
- Gráfica y análisis están en `docs/experiments/001_normalization_comparison.md`;
  siguiente: entrenamiento final candidato y selección con Validation oficial.

## 2026-10-19 — Comparación controlada de augmentation 3D

- Preparado un modo reproducible `light`: rotaciones hasta 5 grados, escala
  0.95–1.05, traslación normalizada hasta 0.04, ganancia 0.9–1.1, sesgo
  ±0.05 y ruido gaussiano sigma 0.03.
- La transformación conserva la máscara, pone el fondo a cero y se aplica
  solo al Dataset de entrenamiento dentro de cada fold; la validación no se
  altera. No se usan flips ni deformaciones elásticas.
- Primera comparación 3-fold completada: AUC máxima 0.7291 sin augmentation
  frente a 0.7679 con augmentation; selección exploratoria desde las curvas.
- Segunda inicialización pareada: AUC máxima 0.7161 sin augmentation y 0.7766
  con augmentation. En ambos pares también mejora AUC al epoch 12.
- La señal es prometedora pero solo se basa en dos inicializaciones sobre los
  mismos folds; no equivale a generalización independiente.
- Búsqueda pequeña: dropout 0.3 obtuvo AUC máxima 0.7798 vs 0.7679 con 0.2;
  learning rate 3e-4 obtuvo 0.7111. Repetición completada con model_seed=43:
  dropout 0.3 obtuvo 0.7700 frente a 0.7766 con dropout 0.2, así que no se
  observa mejora consistente. Se mantiene dropout 0.2 y LR 1e-4 como
  referencia; LR 3e-4 no se recomienda con esta evidencia. Resultados,
  limitaciones y nueva gráfica en `docs/experiments/001_normalization_comparison.md`.
- Se verificó en el smoke test de CV que `light` se aplica al Dataset Train y
  que el Dataset Validation permanece sin augmentation. Pasaron 15 pruebas.
- Candidato exploratorio vigente: ResNet18 3D, `zscore_clip`, augmentation
  `light`, dropout 0.2 y LR 1e-4. No se usaron Validation/Test oficiales;
  queda pendiente el entrenamiento final con todo Train y selección mediante
  Validation oficial.

## 2026-10-19 — Preparación del entrenamiento final y Sweep amplio

- Se integró augmentation `light` opcional en el entrenamiento final: solo
  Train recibe transformaciones; Validation sigue sin transformar. La semilla
  de augmentation se separa de la inicialización y el orden de minibatches se
  fija mediante generador reproducible. Configuración y checkpoint registran
  el modo y las semillas.
- La métrica de resumen del Sweep ahora corresponde al mejor AUC medio de los
  folds entre épocas, igual que la selección de checkpoints CV; los valores
  por época siguen registrados. Esto evita optimizar accidentalmente por la
  última época en W&B.
- Cada ejecución CV registra tiempo de pared y pico de memoria GPU asignada
  en su configuración; ambos valores se incluyen también en el resumen W&B
  cuando se usa CUDA.
- Corrida corta real de preparación del Sweep (ResNet18, 3 folds x 3 épocas,
  configuración candidata): AUC máxima exploratoria 0.7468 en época 2,
  duración 400.7 s, pico de memoria GPU asignada 2.48 GB. No es una estimación
  de rendimiento.
- Trial local de 12 épocas con ResNet18: AUC máxima 0.7720 en época 9, AUC
  final 0.7107, duración 1437.6 s y pico GPU 2.48 GB. Proyección lineal de 24
  trials sin poda: ~9.6 h; duración real depende de modelo, batch y Hyperband.
  No se validó W&B/Hyperband, porque no hay autenticación configurada.
- Comparación local de arquitectura completada con dos inicializaciones:
  ResNet18 obtuvo AUC máximas 0.7720/0.7766 y DenseNet121 0.6268/0.5643.
  DenseNet usó menos memoria asignada (0.88 vs 2.48 GB) pero no mejoró con
  esta configuración fija.
- Se añadió figura en inglés enlazada desde `Graphics/README.md`. Antes de
  lanzar Sweep, configurar autenticación W&B local; no guardar credenciales
  en el repo.
- DenseNet121 se quitó del espacio de búsqueda de Sweep para dedicar los
  trials a ResNet18. Se mantiene su implementación y no se afirma que sea
  universalmente inferior.
- Se preparó la configuración Bayesiana con ResNet18, `zscore_clip` y
  augmentation `light` fijos, Adam/AdamW, LR `5e-5`–`3e-4`, batch
  1–2, dropout 0.1/0.2/0.3 y weight decay 0.001/0.01/0.03. La ejecución
  recomendada queda limitada a 24 trials, con una prueba corta previa de
  duración y VRAM y repetición de finalistas con otra semilla.
- README e informe 001 describen el protocolo actualizado. El Sweep amplio
  aún no se ha ejecutado; Validation/Test oficiales siguen fuera de la
  selección CV y Test permanece reservado.

## 2026-10-19 — Guion bilingüe para presentación intermedia

- Se añadió `docs/MidTermPresentation.md` con una estructura sugerida para
  explicar el proyecto desde la pregunta inicial hasta el estado actual.
- El documento incluye la traducción completa al inglés, las cifras
  exploratorias con sus cautelas y una selección de gráficas ya disponibles
  para diapositivas principales o apéndice.
- Se reiteran las limitaciones: CDR no confirma Alzheimer, los resultados CV
  no son estimaciones finales y la evaluación oficial de Validation/Test
  continúa pendiente. No se añadieron resultados experimentales.

## 2026-10-19 — Scheduler y resolución 3D

- Se añadió soporte opcional de cosine learning-rate decay a entrenamiento
  final y CV. El scheduler puede empezar después de la época 6; registra la
  tasa de cada época en métricas y configuración.
- En dos corridas emparejadas de 20 épocas, ResNet18 sin scheduler alcanzó
  AUC 0.7791; cosine decay desde época 6 alcanzó 0.7665 y terminó en 0.7247.
  El resultado no justifica imponer el scheduler en la búsqueda.
- Se añadió mixed precision opcional con gradient scaling. El piloto con MRI
  reales a 96³ completó una época con 2.23 GB de pico GPU; una CV de 12 épocas
  terminó con AUC máxima 0.7224 y 2.63 GB. No mejora el control 64³ en esta
  comparación de un seed.
- Se añadieron las figuras `002_cosine_scheduler_probe.png` y
  `003_resolution_amp_probe.png`, con análisis en el informe 001 y etiquetas
  en inglés.
- Se confirmó autenticación local W&B sin mostrar ni registrar la clave. El
  primer intento del agente usó Python del sistema y falló antes de entrenar;
  se canceló y el comando se corrigió para usar `.venv/bin/python -m`.
- Se completaron tres trials válidos del Sweep `1nv9pl1w`, con AUC máximas
  0.7428, 0.7282 y 0.7685. Ninguno superó la referencia sin scheduler de
  20 épocas (0.7791). El Sweep de 24 trials queda parcialmente ejecutado.
