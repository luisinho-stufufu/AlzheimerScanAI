# Demo subject files

With the dataset disk mounted and the Test split prepared, generate numbered
local folders:

```bash
.venv/bin/python -m src.data.prepare_demo_subjects
```

The command creates `demo/subjects/subject_001`, `subject_002`, and so on.
Each folder contains `T1.mgz`, `brainmask.mgz`, and `aseg.mgz`; when available,
it also links `aparc+aseg.mgz` from the corresponding prepared Test subject.
Folder numbering is stable, ordered by the pseudonymous participant code in
the Test manifest. The app's “Test subject #1” selector uses
`demo/subjects/subject_001`.

The live view overlays selected FreeSurfer `aseg` boundaries (hippocampus and
amygdala by default) on the Grad-CAM visualization. Choose **Center slices on**
to place the axial, coronal, and sagittal views at the largest cross-section
of a selected structure. This avoids missing small structures such as the
amygdala when a view uses only the brain-center slices. `aparc+aseg` also adds
the entorhinal cortex label when it is available. The live view can compare
Grad-CAM, LayerCAM, Guided Grad-CAM, and optional 3D occlusion sensitivity.
It reports regional Grad-CAM mass share alongside region size; these are
descriptive saliency summaries, not evidence that a structure is abnormal or
causally important. Existing FreeSurfer parcellations are reused; the project
does not install a second segmentation model. Manual uploads can optionally
include an aligned `aseg` or `aparc+aseg` volume.

Guided Grad-CAM is an experimental comparison and can appear sparse. LayerCAM
and occlusion maps are also exploratory: visual sharpness or regional overlap
does not establish attribution fidelity or anatomical relevance.

The interface can also display the current raw score against scores from the
34-person Validation split and sample the classifier's dropout layer for
score variability. These views are cohort context and a model-variability
probe—not calibrated probabilities, population percentiles, confidence
intervals, or clinical uncertainty estimates.

The MRI files are not copied into the repository or uploaded to GitHub. The
generated `demo/subjects/` directory is Git-ignored; rerun the command if the
dataset mount or prepared Test split changes. Test examples are for
demonstration only, not for model selection, threshold tuning, or new metrics.
Local Qwen retrieval questions and expected evidence are listed in
`demo/rag_eval_questions.txt`; they are smoke checks, not a guarantee of
hallucination-free or clinically valid answers.
