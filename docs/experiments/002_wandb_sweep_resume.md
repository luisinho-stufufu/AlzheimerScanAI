# Reanudación del Sweep de W&B

Guía operativa para continuar la búsqueda cuando se decida dedicar tiempo de
GPU. **No ejecutar el comando de inicio hasta que se haya autorizado el
experimento.** Estado inicial registrado el 2026-10-19: Sweep `1nv9pl1w`,
proyecto `AlzheimerScanAI`, tres trials válidos completados de los 24 previstos.

**Actualización 2026-11-19:** tras restaurar y auditar los datos, se reanudó el
agente existente con autorización. No inicies un segundo agente mientras esté
activo. Revisa primero
[`003_sweep_execution_2026-11-19.md`](003_sweep_execution_2026-11-19.md) y el
estado remoto actual para saber cuántas ejecuciones terminaron.

## Antes de iniciar

1. Desde la raíz del repositorio, comprobar que el entorno virtual y el código
   del Sweep siguen disponibles:

   ```bash
   test -x .venv/bin/python
   test -f config/wandb_sweep.yaml
   .venv/bin/python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
   ```

   Si CUDA no está disponible, no iniciar la búsqueda en ese entorno: cada
   trial duró aproximadamente 23-24 minutos en la GPU usada anteriormente.
   Veintiún trials podrían requerir alrededor de 8-9 horas, más el overhead;
   el tiempo real depende de la poda de Hyperband y del hardware.

2. Confirmar que el acceso a W&B está autenticado localmente, sin copiar
   credenciales al repositorio ni al chat:

   ```bash
   .venv/bin/wandb status
   ```

   Si requiere autenticación, ejecutar `.venv/bin/wandb login` en una terminal
   local e introducir la clave directamente en el prompt seguro.

3. Confirmar que los datos preparados y las particiones de Train están
   disponibles localmente. El Sweep solo carga Train; Validation y Test no se
   usan en estos trials. Las particiones deben mantener la separación por
   sujeto y los identificadores de visitas repetidas no deben cruzarse.

4. Revisar que `config/wandb_sweep.yaml` conserva la configuración prevista:
   ResNet18, `zscore_clip`, augmentation `light` solo en Train, entradas 64³,
   tres folds agrupados por sujeto y 12 épocas, con la búsqueda de optimizer,
   learning rate, batch size, dropout y weight decay.

## Comando para reanudar

Desde la raíz del repositorio, iniciar un agente para asignar hasta 21 trials
adicionales al Sweep existente:

```bash
.venv/bin/wandb agent --count 21 luiservi-universitat-jaume-i/AlzheimerScanAI/1nv9pl1w
```

El comando **reanuda el Sweep existente**; no crea otro Sweep. La configuración
del propio Sweep ya especifica `.venv/bin/python -m
src.models.cross_validation`, por lo que el agente debe arrancarse desde la
raíz del proyecto. Mantener la terminal abierta mientras se ejecuta. Para
detener el proceso local, usar `Ctrl+C`; no cancelar ni borrar el Sweep remoto
si se quiere poder reanudarlo más tarde. Antes de volver a iniciarlo, revisar
en W&B cuántos trials válidos han finalizado y ajustar `--count` al número que
falte hasta 24.

## Al terminar

1. Verificar en W&B que las ejecuciones terminaron correctamente y que sus
   métricas `cv_val_auc` están registradas. Revisar fallos o trials podados por
   Hyperband por separado; no contarlos como resultados completos.
2. Comparar los resultados con la referencia fija de 20 épocas (AUC máxima
   exploratoria 0.7791) y con los tres trials iniciales (máximo 0.7685). No
   interpretar el máximo entre épocas/folds de la CV como una estimación
   independiente ni como evidencia de utilidad clínica.
3. Repetir las configuraciones finalistas con una segunda semilla, manteniendo
   folds agrupados por sujeto, antes de seleccionar una configuración.
4. Entrenar la configuración elegida con todo Train. Usar Validation oficial
   para elegir checkpoint y umbral operativo; no usar Test para hacer ajustes.
5. Congelar modelo, preprocesamiento, umbral y decisiones de evaluación antes
   de ejecutar Test una sola vez. Registrar métricas por clase, resultados,
   configuración, semillas, gráficas y limitaciones en el informe de
   experimentos.

## Ejecución final completada: réplica y evaluación

El candidato provisional es `curious-sweep-3` / `7vfi9odc`:
ResNet18, `zscore_clip`, augmentation `light`, 64³, 3 folds, 12 épocas,
AdamW, learning rate `1.41256e-4`, batch 1, dropout 0.2 y weight decay
`0.001`. Seed 42 obtuvo AUC CV máxima 0.76847; la réplica seed 43 obtuvo
0.74536. Esta comparación no es una estimación final.

El protocolo se ejecutó el 2026-11-21. La réplica local no se envió a W&B:

```bash
.venv/bin/python -m src.models.cross_validation \
  --preprocessing zscore_clip --model ResNet18 \
  --augmentation light --augmentation-seed 10042 \
  --selection-metric val_auc --input-size 64 --folds 3 --epochs 12 \
  --batch-size 1 --dropout 0.2 \
  --learning-rate 0.0001412560273897142 \
  --optimizer AdamW --weight-decay 0.001 \
  --fold-seed 42 --model-seed 44
```

Tras la réplica se entrenó con Train completo y Validation seleccionó el
checkpoint:

```bash
.venv/bin/python -m src.models.train \
  --preprocessing zscore_clip --model ResNet18 \
  --augmentation light --augmentation-seed 10042 \
  --selection-metric val_auc --input-size 64 --epochs 12 \
  --batch-size 1 --dropout 0.2 \
  --learning-rate 0.0001412560273897142 \
  --optimizer AdamW --weight-decay 0.001 \
  --seed 44
```

El checkpoint elegido fue
`outputs/training/final_seed44/ResNet18_zscore_clip_44_20261121T085326181171Z/best_model.pt`.
Validation obtuvo ROC-AUC 0.78929 en la época 11 y fijó un umbral de
`0.42147454619407654` maximizando Youden J. Se guardó en el JSON de Validation.

Primero seleccionar el umbral en Validation maximizando Youden J
(sensibilidad + especificidad - 1). El JSON de Validation registra tanto el
umbral como el método. Esta elección da el mismo peso a sensibilidad y
especificidad; con solo 34 sujetos de Validation, el umbral puede ser inestable
y se debe informar como una decisión operativa exploratoria.

```bash
.venv/bin/python -m src.models.evaluate \
  --checkpoint <CHECKPOINT_PATH> --split validation \
  --select-threshold-youden --output-dir outputs/evaluation
```

Copiar el `decision_threshold` del JSON de Validation sin reajustarlo:

```bash
.venv/bin/python -m src.models.evaluate \
  --checkpoint <CHECKPOINT_PATH> --split test \
  --threshold <VALIDATION_THRESHOLD> --output-dir outputs/evaluation
```

El Test reservado ya se ejecutó una vez con ese checkpoint y umbral. **No
volver a ejecutar Test ni modificar modelo, preprocesamiento o umbral por sus
resultados.** Métricas, comandos y limitaciones están en
[`004_final_evaluation_2026-11-21.md`](004_final_evaluation_2026-11-21.md).

## Trabajo pendiente independiente del Sweep

- Ampliar la revisión visual de QC de las máscaras antes de cerrar la
  preparación de datos.
- Si se reanuda el W&B Sweep, consultar primero su estado remoto y evitar
  agentes duplicados; la evaluación final ya completada no requiere más trials.
- Mantener la interpretación acotada a la clasificación exploratoria CDR 0
  frente a CDR > 0. Una puntuación CDR no confirma Alzheimer y una etiqueta
  ausente no equivale a control sano.
