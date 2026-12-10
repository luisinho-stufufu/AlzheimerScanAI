# Demo subject files

With the dataset disk mounted and the Test split prepared, generate numbered
local folders:

```bash
.venv/bin/python -m src.data.prepare_demo_subjects
```

The command creates `demo/subjects/subject_001`, `subject_002`, and so on.
Each folder contains `T1.mgz`, `brainmask.mgz`, and `aseg.mgz` as relative
symbolic links to the corresponding prepared Test subject. Folder numbering is
stable, ordered by the pseudonymous participant code in the Test manifest. The
app's “Test subject #1” selector uses `demo/subjects/subject_001`.

The live view overlays selected FreeSurfer `aseg` boundaries (hippocampus and
amygdala by default) on the Grad-CAM visualization. It also shows the mean
normalized Grad-CAM value and voxel count within available named regions.
These are exploratory summaries of saliency over segmentation labels, not
claims about anatomical abnormality, causal importance, or segmentation
accuracy. Manual uploads can optionally include an aligned `aseg` volume.

The MRI files are not copied into the repository or uploaded to GitHub. The
generated `demo/subjects/` directory is Git-ignored; rerun the command if the
dataset mount or prepared Test split changes. Test examples are for
demonstration only, not for model selection, threshold tuning, or new metrics.
