# Candidato ViT3D — CV exploratoria en Train — 2026-12-10

## Objetivo y alcance

Se incorporó un Vision Transformer 3D pequeño como candidato experimental para
compararlo con la referencia ResNet18. El objetivo fue comprobar que el modelo
se puede entrenar con el pipeline existente y obtener una primera lectura
exploratoria. No se sustituyó el checkpoint de la demo.

El ViT es MONAI, inicializado desde cero y sin pesos preentrenados: patch
`16 x 16 x 16`, hidden size 192, MLP 384, cuatro bloques, cuatro cabezas,
dropout 0.2 y entrada `64 x 64 x 64`. Con 158 sujetos de Train, un único seed
no basta para escoger arquitectura ni concluir que un modelo es mejor.

## Protocolo reproducible

- Solo se cargó la partición Train; la CV `StratifiedGroupKFold` de tres folds
  agrupó por participante. Cada fold ajustó su preprocesamiento únicamente en
  su Train interno (105/53, 105/53 y 106/52 sujetos).
- Se usó `zscore_clip`, augmentation `light` solo para Train, AdamW,
  learning rate `0.000141256`, weight decay `0.001`, batch size 1, 12 épocas,
  `fold_seed=42`, `model_seed=42` y `augmentation_seed=10042`.
- Validation oficial y Test no se usaron para la búsqueda ni para esta
  comparación. No se entrenó un modelo final ViT ni se recalculó umbral.

Comando:

```bash
env -u WANDB_SWEEP_ID .venv/bin/python -m src.models.cross_validation \
  --model ViT3D --preprocessing zscore_clip --learning-rate 0.000141256 \
  --optimizer AdamW --weight-decay 0.001 --dropout 0.2 --batch-size 1 \
  --epochs 12 --input-size 64 --folds 3 --seed 42 --fold-seed 42 \
  --model-seed 42 --augmentation light --augmentation-seed 10042 \
  --output-dir outputs/cross_validation
```

## Resultado observado

La AUC ROC media máxima entre folds y épocas fue `0.71282` en la época 1. La
AUC de los folds en esa época fue `0.76100`, `0.65396` y `0.72350`; la AUC
media de la época 12 fue `0.65141`. La variación por fold y el máximo temprano
aconsejan cautela. Como referencia descriptiva, el registro anterior de
ResNet18 reporta AUC CV máxima `0.76847` con `fold_seed=42`; no es una
comparación estadística y el ViT solo tiene un seed.

Estos valores son CV interna de Train, no rendimiento externo ni estimación
clínica. No autorizan reemplazar el ResNet18, escoger un umbral nuevo ni
afirmar generalización.

Artefactos locales (ignorados por Git):
`outputs/cross_validation/ViT3D_zscore_clip_20261210T031110801440Z/`.

## Próximos pasos

Si se desea seguir estudiando ViT, repetir con model seeds 43 y 44 usando los
mismos folds y configuración antes de decidir si merece una evaluación en
Validation. Mantener el Test fuera de esa decisión. Si se promoviera el
transformer, haría falta implementar y validar una explicación adecuada a sus
bloques de atención; la inferencia y Grad-CAM actuales de la demo siguen
limitados al ResNet18 congelado.
