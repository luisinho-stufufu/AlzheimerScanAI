# Experimentos

Documenta cada experimento con su configuración, datos utilizados, versión del
código, métricas y conclusiones. No guardes aquí pesos grandes; consérvalos en
`models/` de forma local.

El protocolo y registro de resultados de normalización y evaluación 3D está en
[`001_normalization_comparison.md`](001_normalization_comparison.md). Mantén
ahí la configuración, métricas y gráficas reales, distinguiendo claramente los
pilotos exploratorios de la evaluación final.

El cierre del candidato, con la tercera réplica, selección en Validation y la
única evaluación final en Test, está documentado en
[`004_final_evaluation_2026-11-21.md`](004_final_evaluation_2026-11-21.md).

La primera comparación del ViT3D experimental, limitada a CV agrupada dentro
de Train y un solo seed, está registrada en
[`006_vit3d_candidate_2026-12-10.md`](006_vit3d_candidate_2026-12-10.md).

La comparación exploratoria de Grad-CAM 3D `layer2`/`layer3`/`layer4` y la
comprobación limitada de estabilidad en dos ejemplos de Validation están documentadas en
[`005_gradcam_demo_2026-11-22.md`](005_gradcam_demo_2026-11-22.md). La
continuidad y las tareas abiertas están en
[`../PROJECT_STATUS.md`](../PROJECT_STATUS.md).
