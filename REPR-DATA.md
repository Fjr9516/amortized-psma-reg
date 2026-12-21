# Data

## Getting the data

We train and evaluate on the training data of the Learn2Reg 2026 PSMAReg task. The images come from
the [PSMA-PET-CT-Lesions dataset](https://doi.org/10.7937/r7ep-3x37) (The Cancer Imaging Archive),
which the organizers resampled to a common grid and paired by subject.

The organizers provide the data as two downloads:

- [Dataset JSON file](https://drive.google.com/uc?export=download&id=155tdXAx32AJyMdS04r8eww1JCF_PKywJ) (`PSMAReg_dataset.json`)
- [PSMAReg.zip](https://drive.google.com/uc?export=download&id=1pplshsxgP-cJWZNOTXTYdDDG4TAP1v6v) (24.5 GB): images and labels

Please follow the terms of use of the challenge and of the original dataset.

## Folder layout

Unzip `PSMAReg.zip` and put `PSMAReg_dataset.json` next to the image folders, so that the dataset
folder looks like this (`data/PSMAReg` in our configs):

```
data/PSMAReg/
├── PSMAReg_dataset.json      # subjects, pairings and file paths
├── imagesTr/                 # training CT (_0000_) and PET (_0001_) images
├── labelsTr/                 # training CT organ labels (_0000_) and PET lesion labels (_0001_)
└── imagesVal/                # validation images (no labels; not used for training)
```

File names follow `PSMARegPSMA_<subject>_<modality>_<timepoint>.nii.gz`: modality `0000` = CT and
`0001` = PET; timepoint `00` = baseline, `01`, `02`, ... = follow-ups. All images have
192 x 192 x 288 voxels of 2.73 x 2.73 x 3.27 mm. CT labels have 117 organ classes from
TotalSegmentator; PET labels are binary lesion masks.

We use the 146 subjects of `training_paired` in `PSMAReg_dataset.json`. We pair each baseline scan
(fixed) with every follow-up scan of the same subject (moving), which gives 202 pairs. The 212
`training_unpaired` subjects have no follow-up scan and are not used.

## Rigid alignment

Training and evaluation read follow-up scans that are rigidly aligned to their baseline scans:

```bash
python scripts/prepare/rigid_align.py --dataset-dir data/PSMAReg --out-dir data/rigid --workers 4
```

For each pair, this writes to `data/rigid/training_paired/<subject>/`:

- `<id>_00_<id>_<t>_moved_ct.nii.gz`, `_moved_pet.nii.gz`: the follow-up CT and PET on the baseline grid
- `<id>_00_<id>_<t>_moved_ct_label.nii.gz`, `_moved_pet_label.nii.gz`: their labels
- `<id>_00_<id>_<t>_rigid.mat`: the rigid transform (ANTs)

and one row per pair to `data/rigid/manifest.csv`. The configs point to this file
(`data.manifest`); paths in it are relative to the current folder (`--data-root`). ANTs is seeded
and runs single-threaded per pair, so repeated runs give identical outputs.

## Held-out split

The ablation models (paper, Table 2) and `psmareg_ablation_heldout.pt` hold out 20% of the subjects
(`data.val_fraction: 0.2`, `data.split_seed: 42`; see `psmareg.data.split_subjects`). The split is
by subject, so all follow-ups of a subject are on the same side:

| | Subjects | Pairs |
|---|---|---|
| Training | 117 | 161 |
| Held out | 29 | 41 |

The 29 held-out subjects (`PSMARegPSMA_<number>`):

```
0015 0081 0118 0122 0133 0138 0153 0156 0168 0171 0186 0196 0200 0203 0216
0218 0229 0234 0244 0264 0294 0315 0328 0336 0337 0347 0359 0369 0378
```

For evaluation, `scripts/eval/evaluate.py` uses one pair per held-out subject, the baseline and the
first follow-up, as in the challenge and our paper (`--all-followups` uses all 41 pairs). Configs
with `data.train_on_all_subjects: true` (the `alldata_*` configs and `psmareg_allpairs.pt`) train on
all 202 pairs, so their scores on these subjects are in-sample.
