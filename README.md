# Keep the Lesion, Move the Body: Volume-Preserving Deep Registration for Longitudinal PSMA PET/CT
<a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/License-MIT-yellow.svg"></a> [![arXiv](https://img.shields.io/badge/arXiv-2612.34024-b31b1b.svg)](https://arxiv.org/abs/2612.34024) [![HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97-Models-yellow.svg)](https://huggingface.co/abakei/amortized-psma-reg)

Code and trained models for our Learn2Reg 2026 PSMAReg challenge entry.
The method registers a follow-up PSMA PET/CT scan to its baseline scan in about 20 s. ANTs rigid
alignment comes first; then one forward pass of a dual-stream, coarse-to-fine network predicts a
residual diffeomorphic deformation from the CT images. During training, a lesion-Jacobian loss keeps
the deformation from changing the volume of PET lesions, so that biomarkers such as the metabolic
tumor volume (MTV) and total lesion glycolysis (TLG) stay comparable between the two scans.

![Overview](assets/overview.png)

- [Register a pair](#register-a-pair)
- [Installation](#installation)
- [Models](#models)
- [Data](#data)
- [Training](#training)
- [Evaluation](#evaluation)
- [Reproducing the paper](#reproducing-the-paper)
- [Citation](#citation)
- [License](#license)

## Register a pair

Inputs: baseline (fixed) and follow-up (moving) images on the PSMAReg grid, 192 x 192 x 288 voxels.
Output: the displacement field in voxels, shape (3, 192, 192, 288), on the baseline grid.
Registration uses the CT images only. It needs about 7 GB of GPU memory and 20 s per pair on an
A100, and also runs on the CPU, more slowly.

### Option 1: Docker (recommended, no installation)

The image [`jrfu/psmareg_abakei`](https://hub.docker.com/r/jrfu/psmareg_abakei) contains the
challenge model and uses the challenge's interface: fixed CT, fixed PET, moving CT, moving PET,
output field. The PET images are accepted but not used.

```bash
docker run --rm --gpus "device=0" \
    --mount type=bind,source=/path/to/images,target=/app/input,readonly \
    --mount type=bind,source=/path/to/output,target=/app/output \
    jrfu/psmareg_abakei:latest \
        /app/input/<fixed_ct>.nii.gz /app/input/<fixed_pet>.nii.gz \
        /app/input/<moving_ct>.nii.gz /app/input/<moving_pet>.nii.gz \
        /app/output/<disp>.nii.gz
```

[docker/README.md](docker/README.md) explains how to run the other models in the container and how to
build the image.

### Option 2: Python

After [installation](#installation), download a model from the
[GitHub Release](https://github.com/Fjr9516/amortized-psma-reg/releases) (see [Models](#models)):

```bash
psmareg-register --model psmareg_challenge.pt BASELINE_CT.nii.gz FOLLOWUP_CT.nii.gz FIELD.nii.gz \
    --moved-ct FOLLOWUP_CT_MOVED.nii.gz
```

Or let `--model` download it from [HuggingFace](https://huggingface.co/abakei/amortized-psma-reg)
(needs `pip install -e ".[hub]"`): `--model hf://abakei/amortized-psma-reg/psmareg_challenge.pt`.

`--moved-ct` also saves the follow-up CT warped onto the baseline grid. ANTs is seeded
(`--seed 42`) so that runs are repeatable; `--seed -1` leaves it unseeded.

## Installation

Python 3.10 or newer and a CUDA GPU are recommended.

```bash
git clone https://github.com/Fjr9516/amortized-psma-reg.git
cd amortized-psma-reg
pip install -e ".[prepare]"
```

The `prepare` extra installs ANTsPy, which registration, data preparation, and evaluation need. To
install the exact package versions we used (Python 3.11, CUDA 12.9):

```bash
pip install -r requirements-lock.txt antspyx==0.6.3
pip install -e . --no-deps
```

## Models

We release three trained models as files on the GitHub Release and on
[HuggingFace](https://huggingface.co/abakei/amortized-psma-reg) (with SHA256 checksums). All three
use the same network: rigid alignment with ANTs, then one forward pass of the DPWC network
(80.2 M parameters, input 192 x 192 x 288). All use the loss weights λc = 0.01 and λℓ = 1; they
differ in their training data and in how the losses were introduced.

| File | Training data | Training recipe |
|---|---|---|
| `psmareg_challenge.pt` | All 202 training pairs | Warm-started stages that add one loss term at a time: NCC, Dice, and cycle losses first, then the smoothness loss, then the lesion loss; data augmentation throughout (paper, Implementation Details) |
| `psmareg_ablation_heldout.pt` | 80% of the subjects (split seed 42) | All losses together from the start, no augmentation, 300 epochs ([config](configs/abl3_les1_fu.yaml)) |
| `psmareg_allpairs.pt` | All 202 training pairs | All losses together from the start, data augmentation; trained on 80% of the subjects, then fine-tuned on all of them ([config](configs/alldata_les1_fu_aug.yaml)) |

### Which model should I use?

- **To reproduce our challenge results:** `psmareg_challenge.pt`, the model we submitted. On the
  hidden test set it ranked third in registration accuracy and seventh of 16 teams overall. The
  Docker image uses this model.
- **As a baseline on our split:** `psmareg_ablation_heldout.pt`, our ablation model from the paper
  (Table 2), trained without the 29 held-out subjects. Train your method on the same 80% of the
  subjects and compare both on the held-out subjects with `scripts/eval/evaluate.py`.
- **To train on more data:** `psmareg_allpairs.pt`, trained on all training pairs with data
  augmentation and our final training setup. It is a good starting point for fine-tuning on
  additional data.

Scores on the 29 subjects of our held-out split (one pair per subject; MTV and TLG: median
percentage errors; other metrics: means):

| Model | Held out? | Dice ↑ | HD95 (mm) ↓ | MTV (%) ↓ | TLG (%) ↓ | NDV (%) ↓ |
|---|---|---|---|---|---|---|
| `psmareg_challenge.pt` | no (in-sample) | 0.837 | 5.87 | 2.4 | 2.9 | 0.00075 |
| `psmareg_ablation_heldout.pt` | yes | 0.787 | 7.21 | 4.9 | 6.9 | 0.0019 |
| `psmareg_allpairs.pt` | no (in-sample) | 0.819 | 6.42 | 1.1 | 1.5 | 0.00013 |

Any model file works with `psmareg-register --model`, and with the Docker image through
`PSMAREG_MODEL` (see [docker/README.md](docker/README.md)).

## Data

Training and evaluation use the PSMAReg training data of the Learn2Reg 2026 challenge: baseline and
follow-up PSMA PET/CT with organ labels and PET lesion masks. [REPR-DATA.md](REPR-DATA.md) describes
how to obtain it, the expected folder layout, and our subject split.

Before training, align each follow-up scan rigidly to its baseline scan:

```bash
python scripts/prepare/rigid_align.py --dataset-dir data/PSMAReg --out-dir data/rigid --workers 4
```

This writes the rigidly moved follow-up CT, PET, and labels, the rigid transforms, and
`data/rigid/manifest.csv`, which training and evaluation read.

## Training

```bash
psmareg-train --config configs/abl3_les1_fu.yaml
psmareg-train --config configs/abl3_les1_fu.yaml train.epochs=10 train.output_dir=runs/test   # overrides
```

Checkpoints go to `<output_dir>/checkpoints/` and TensorBoard logs to `<output_dir>/logs/`. One epoch
(100 steps) takes about 5 minutes on one A100. To turn a checkpoint into a release file with only
the weights and architecture:

```bash
psmareg-export runs/abl3_les1_fu/checkpoints/epoch=00299.ckpt my_model.pt
```

## Evaluation

`scripts/eval/evaluate.py` computes the five challenge metrics we report (CT Dice, HD95, MTV and TLG
errors, NDV) on the 29 held-out subjects, using the metric code of the organizers' scoring program.
Clone [Learn2Reg26_PSMA](https://github.com/JHU-MedImage-Reg/Learn2Reg26_PSMA) and pass its scoring
folder:

```bash
python scripts/eval/evaluate.py --model psmareg_ablation_heldout.pt --config configs/abl3_les1_fu.yaml \
    --scoring-dir /path/to/Learn2Reg26_PSMA/psmareg_scoring_program --out results.csv
```

It writes one row per pair and prints a summary: means, and medians for MTV and TLG.

## Reproducing the paper

Each ablation model of the paper (Table 2, Figure 3) has a config in `configs/`. All train for
300 epochs from scratch on 80% of the subjects:

| Config | λc | L_lesion | Paper |
|---|---|---|---|
| `abl1_base.yaml` | 0 | no | Table 2, row 1 |
| `abl2_cyc0.01.yaml` | 0.01 | no | Table 2, row 2 |
| `abl2_cyc0.1.yaml` | 0.1 | no | Table 2, row 3 |
| `abl2_cyc1.yaml` | 1 | no | Table 2, row 4 |
| `abl3_les1_fu.yaml` | 0.01 | yes | Table 2, row 5; released as `psmareg_ablation_heldout.pt` |

The other configs are extensions beyond the paper: `abl3_les1.yaml` (a variant of the lesion loss),
`abl4_*_aug.yaml` (with data augmentation), and `alldata_*.yaml` (fine-tuning on all subjects;
`alldata_les1_fu_aug.yaml` gives `psmareg_allpairs.pt`).

## Citation

If you use this code or the models, please cite:

```bibtex
@article{fu2026keep,
  title   = {Keep the Lesion, Move the Body: Volume-Preserving Deep Registration for Longitudinal {PSMA} {PET/CT}},
  author  = {Fu, Jingru and Jiao, Yining and Hoffmann, Malte},
  journal = {arXiv preprint arXiv:2612.34024},
  year    = {2026}
}
```

## License

MIT (see [LICENSE](LICENSE)). The network code is adapted from
[rethink-reg](https://github.com/BailiangJ/rethink-reg) (MIT) and some loss functions from
[MIR](https://github.com/junyuchen245/MIR) (Apache 2.0); see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). We thank the Learn2Reg 2026 PSMAReg organizers for
the data and the scoring program.
