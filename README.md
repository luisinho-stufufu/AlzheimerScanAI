# AlzheimerScanAI

Estructura inicial para desarrollar y ejecutar un pipeline de machine learning
con Jupyter Notebooks. Los módulos reutilizables viven en `src/`; los notebooks
deben orquestar el análisis y apoyarse en esos módulos, evitando duplicar lógica.

## Estructura

```text
AlzheimerScanAI/
├── config/             # Configuración del proyecto y de los experimentos
├── data/
│   └── raw/
│       ├── images      # Enlace simbólico a las imágenes originales
│       └── oasis-cross-sectional-5708aa0a98d82080.xlsx
│                           # Enlace simbólico a metadatos OASIS-1
│   └── processed/      # Splits locales y enlaces a los volúmenes
├── Graphics/           # Visualizaciones del análisis
├── docs/
│   ├── changes/        # Registro de cambios implementados
│   ├── experiments/    # Registro de experimentos y resultados
│   └── notes/          # Notas, incluida la preparación de datos OASIS-1
├── models/             # Pesos y artefactos de modelos entrenados
├── notebooks/          # Exploración, entrenamiento y evaluación interactiva
├── outputs/            # Figuras, métricas y resultados generados
├── src/
│   ├── data/           # Carga, validación y preprocesamiento de datos
│   ├── models/         # Arquitecturas y componentes de modelos
│   └── utils/          # Funciones auxiliares compartidas
├── .gitignore
└── requirements.txt
```

## Estado actual — 2026-12-10

- Se completó la evaluación inicial del candidato ResNet18 3D con
  `zscore_clip`: ROC-AUC de Test 0.7500 sobre 34 sujetos, usando el checkpoint
  elegido en Validation y el umbral congelado `0.42147`. Test ya se utilizó;
  no volver a ejecutarlo ni ajustar decisiones a partir de ese resultado.
- El informe del experimento, las métricas por clase y las rutas de artefactos
  están en [`docs/experiments/004_final_evaluation_2026-11-21.md`](docs/experiments/004_final_evaluation_2026-11-21.md).
- Se compararon mapas Grad-CAM de `layer2`, `layer3` y `layer4` para dos sujetos
  de Validation, sobre las mismas MRI nativas y cortes centrales; se hizo una
  comprobación limitada de estabilidad al ruido; método, figuras y límites:
  [`docs/experiments/005_gradcam_demo_2026-11-22.md`](docs/experiments/005_gradcam_demo_2026-11-22.md).
- La clasificación CDR 0 frente a CDR > 0 es experimental y no confirma un
  diagnóstico de Alzheimer.
- La continuidad y las fases siguientes (chatbot explicativo, atención/VLM)
  están en [`docs/ROADMAP.md`](docs/ROADMAP.md).
- La demo local explicativa con ejemplos precomputados de Validation se inicia
  con `.venv/bin/streamlit run src/chatbot_app.py`. No requiere el dataset
  montado, el checkpoint ni conexión a un servicio LLM; detalles y límites en
  [`docs/chatbot_prompt.md`](docs/chatbot_prompt.md).
- La demo también tiene un flujo de inferencia 3D en vivo: permite seleccionar
  un volumen del Test preparado desde `demo/subjects/subject_001`, etc., o
  subir un T1 y su máscara cerebral alineada. Genera esos enlaces locales con
  `.venv/bin/python -m src.data.prepare_demo_subjects`; no copia MRI al repo.
  Usa el checkpoint congelado, muestra Grad-CAM `layer3` y puede superponer
  segmentación FreeSurfer y resumir saliencia por estructura. Admite preguntas
  o texto en la interfaz. Test es solo demostrativo; no usar sus resultados
  para ajustar el modelo o informar métricas nuevas.
- Incluye un modo Ollama local opcional. En el equipo actual, Ollama 0.40.19
  y `qwen2.5:3b` están instalados en el usuario; el servicio se inicia con
  `ollama serve`. Se verificó una respuesta real a través de la interfaz, pero
  aún falta evaluar calidad semántica y preguntas adversas. El modo
  determinista sigue siendo el predeterminado.

## Datos

`data/raw/images` apunta directamente a
`/run/media/luisinho/Datos/Data/images`. El enlace no copia las imágenes; el
disco externo debe estar montado en esa ruta para acceder a ellas. Los datos
originales no se duplican en el repositorio.

La hoja de metadatos enlazada en `data/raw/` se encuentra junto a los datos
externos en `Data/text/`. Con `openpyxl` instalado, prepara la tarea binaria y
su vista local de enlaces simbólicos mediante:

```bash
python -m src.data.prepare_binary_splits
```

El comando usa la sesión base `MR1`, asigna `CDR = 0` a `cdr_0` y `CDR > 0` a
`cdr_gt_0`, y crea particiones por sujeto. Los manifiestos se guardan en
`data/processed/binary_cdr/splits/`; los volúmenes T1 procesados se organizan
por partición y clase bajo `data/processed/binary_cdr/images/`. Son artefactos
locales excluidos de Git. Los gráficos y outputs visuales del proyecto se
redactan en inglés.

El notebook `notebooks/01_inspect_split_images.ipynb` carga un sujeto
determinista de cada partición y muestra los cortes sagital, coronal y axial de
su volumen T1 procesado.

Las recomendaciones y límites de normalización están en
`docs/notes/mri-normalization.md`; el notebook
`notebooks/02_compare_mri_normalization.ipynb` compara un volumen T1 de
entrenamiento antes y después de aplicar z-score dentro de la máscara cerebral.

Antes de preparar el modelo 3D, audita los volúmenes y las máscaras con:

```bash
python -m src.data.audit_3d_dataset
```

El informe local `outputs/data_qc/3d_data_quality.csv` registra por sujeto la
geometría, la orientación original, la máscara y estadísticas de intensidad;
el resumen JSON recoge las variantes de geometría y los errores. El comando no
modifica los datos originales ni aplica normalización. El cargador
`src.data.mri_volumes` permite leer volúmenes 3D canónicos a resolución original.
El Dataset de entrenamiento ofrece `baseline`, `zscore_clip` y `clahe`; todas
las variantes usan `brainmask.mgz > 0` y dejan el fondo en cero. `baseline`
conserva las intensidades originales dentro de la máscara, mientras que en
`zscore_clip` los límites P1/P99 y las estadísticas del z-score se ajustan con
Train y se reutilizan sin recalcular en Validación/Test. CLAHE queda como
variante experimental. Los manifiestos se validan para mantener las
particiones por sujeto.

## Entrenamiento 3D y seguimiento

La sección **Data Leakage Prevention**, el protocolo de comparación de
normalización y el estado de tareas están documentados en
`docs/experiments/001_normalization_comparison.md` y
`docs/PROJECT_STATUS.md`. Para entrenar se requiere instalar
`requirements.txt`; luego:

```bash
.venv/bin/python -m src.models.train --preprocessing zscore_clip --model ResNet18 --augmentation light --augmentation-seed 10042 --input-size 64 --batch-size 1
```

El entrenamiento admite `baseline`, `zscore_clip` y `clahe`, MONAI ResNet18 o
DenseNet121, y augmentation `none` o `light` aplicada solo a Train. Validation
permanece sin transformar. Registra métricas por época y guarda la configuración,
incluyendo las semillas, con el checkpoint. También ofrece `--mixed-precision`
para CUDA y `--lr-scheduler cosine --scheduler-start-epoch 6`; ambos son
opcionales. En la prueba controlada de 20 épocas, cosine no mejoró el AUC, así
que no se fija como opción por defecto. Una prueba exploratoria a `96³` con
mixed precision no mejoró al candidato `64³`; se mantiene `64³` para la búsqueda.

Para configurar la sweep amplia (CV agrupada solo dentro de Train):

```bash
.venv/bin/wandb login
.venv/bin/wandb sweep --project AlzheimerScanAI config/wandb_sweep.yaml
.venv/bin/wandb agent --count 24 <sweep-id>
```

La autenticación de W&B debe hacerse localmente; no guardes ni compartas la
API key en el repositorio.

Una vez elegidos los hiperparámetros, el entrenamiento final selecciona
checkpoint con Validation. En el cierre del 2026-11-21, se seleccionó el umbral
con Youden J en Validation y Test se evaluó una sola vez. **No vuelvas a usar
ese Test para seleccionar o reajustar el modelo.** Para evaluar una versión
nueva se necesita otro conjunto de prueba independiente:

```bash
.venv/bin/python -m src.models.evaluate --checkpoint <ruta>/best_model.pt --split validation --select-threshold-youden
.venv/bin/python -m src.models.evaluate --checkpoint <ruta>/best_model.pt --split test --threshold <umbral_de_validation>
```

No utilices el resultado de Test para cambiar el modelo, umbral o
preprocesamiento.

Para seleccionar hiperparámetros sin ajustar directamente sobre Validation,
usa validación cruzada estratificada y agrupada por sujeto dentro de Train:

```bash
.venv/bin/python -m src.models.cross_validation --preprocessing zscore_clip --model ResNet18 --augmentation light --input-size 64 --batch-size 1 --epochs 12 --folds 3
.venv/bin/wandb login
.venv/bin/wandb sweep --project AlzheimerScanAI config/wandb_sweep.yaml
.venv/bin/wandb agent --count 24 <sweep-id>
```

La sweep fija ResNet18, `zscore_clip` y augmentation `light`, y busca
optimizador, learning rate, dropout, weight decay y batch size con tres folds,
12 épocas y 64³. El piloto de 3 épocas tardó 6.7 minutos; un trial local
completo de ResNet18/12 épocas tardó 23.96 minutos y alcanzó 2.48 GB de
memoria GPU asignada. La extrapolación lineal para 24 trials sin poda es de
unas 9.6 horas, no una garantía; batch size y Hyperband cambiarán el tiempo
real. El Sweep remoto `1nv9pl1w` tuvo una búsqueda parcial; su último estado remoto
no se ha comprobado en esta sesión. El candidato líder obtuvo AUC CV 0.7685 y
las réplicas con semillas 43 y 44 obtuvieron 0.7454 y 0.7549. Son máximos
exploratorios en CV, no estimaciones finales. No es necesario reanudar el Sweep
para usar el checkpoint evaluado. Si se decide continuar la búsqueda, consulta
[`docs/experiments/002_wandb_sweep_resume.md`](docs/experiments/002_wandb_sweep_resume.md)
para el checklist. Antes de iniciar un agente, verifica el estado remoto para
evitar ejecuciones duplicadas. El Test actual ya no está reservado: ya se usó
para la evaluación registrada en el informe 004.
El flujo y el estado se resumen en `Graphics/3d_experiment_pipeline.svg`.
El guion de presentación con explicaciones técnicas/no técnicas y gráficos
actualizados está en [`docs/PresentacionProyecto.md`](docs/PresentacionProyecto.md).
La demo Grad-CAM y sus limitaciones están descritas en
[`docs/experiments/005_gradcam_demo_2026-11-22.md`](docs/experiments/005_gradcam_demo_2026-11-22.md).

## Entorno

Desde la raíz del proyecto, crea y activa un entorno virtual e instala las
dependencias:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cu128 torch
pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name alzheimerscanai --display-name "AlzheimerScanAI (Python 3.14)"
jupyter lab
```

PyTorch no publica actualmente ruedas compatibles con Python 3.15; usa Python
3.14 para el entorno de modelado y selecciona el kernel
`AlzheimerScanAI (Python 3.14)` en Jupyter. El comando CUDA 12.8 es para
instalaciones nuevas de este equipo con RTX 5070; verifica
`torch.cuda.is_available()` antes del entrenamiento. En otras máquinas,
instala la rueda CPU o la versión CUDA apropiada para su GPU/driver.

## Git y seguimiento del trabajo

El proyecto está inicializado como repositorio Git en la rama `main`. Los
cambios de implementación se documentan en `docs/changes/`; los experimentos
y sus resultados, en `docs/experiments/`; y las notas generales, en
`docs/notes/`. Los pesos generados y el contenido de `outputs/` se mantienen
fuera del control de versiones; sus carpetas sí se conservan.
