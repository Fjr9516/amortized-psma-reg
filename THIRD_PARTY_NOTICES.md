# Third-party code

| Files | Source | License |
|---|---|---|
| `src/psmareg/dpwc/` (except `integration.py`) | [rethink-reg](https://github.com/BailiangJ/rethink-reg), Copyright (c) 2024 BailiangJ | MIT |
| `src/psmareg/losses.py`: `LNCC`, `grad_loss`, `sparse_dice_loss` | [MIR](https://github.com/junyuchen245/MIR), Junyu Chen | Apache License 2.0 |
| `src/psmareg/preprocessing.py`: `remove_bed` and helpers | Official PSMAReg ConvexAdam baseline, [Learn2Reg26_PSMA](https://github.com/JHU-MedImage-Reg/Learn2Reg26_PSMA) (`convexadam_psmareg_baseline/`), Junyu Chen | MIT, as declared in the upstream README (the repository has no LICENSE file; checked Dec 2026) |

Changes are described in each file's module docstring. The full license texts are in `licenses/`.
