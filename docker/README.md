# Docker

The image registers one follow-up PET/CT to its baseline with the submission model: ANTs rigid
alignment, then one DPWC forward pass. It writes the displacement field in the PSMAReg format.

## Tags

| Tag | Contents |
|---|---|
| `latest` | Built from this repository. Recommended. |
| `challenge` | The exact container we submitted to the Learn2Reg 2026 PSMAReg test phase. Use it to reproduce the official test results. |

Both tags use the same weights. `latest` composes the rigid and deformable fields with border
padding, which avoids folding at the edge of the field of view, and seeds ANTs so that runs are
repeatable. The two tags therefore give slightly different fields, mostly near the edge of the
field of view.

## Run

```bash
docker run --rm --gpus "device=0" --ipc=host --network=none \
    --user "$(id -u):$(id -g)" \
    --mount type=bind,source=/path/to/images,target=/app/input,readonly \
    --mount type=bind,source=/path/to/output,target=/app/output \
    jrfu/psmareg_abakei:latest \
        /app/input/<fixed_ct>.nii.gz /app/input/<fixed_pet>.nii.gz \
        /app/input/<moving_ct>.nii.gz /app/input/<moving_pet>.nii.gz \
        /app/output/<disp>.nii.gz
```

- Fixed = baseline, moving = follow-up. Inputs must be on the PSMAReg grid (192 x 192 x 288).
- The PET images are accepted for compatibility with the challenge interface but not used.
- Output: displacement field in voxels, shape (3, 192, 192, 288), on the fixed image grid.
- Options of `psmareg-register` can follow the five paths, e.g. `--moved-ct /app/output/moved.nii.gz`
  to also save the warped follow-up CT, or `--seed -1` for unseeded ANTs as in the `challenge` tag.
- Resources: about 7 GB GPU memory and 20 s per pair on an A100. Without `--gpus`, it runs on the CPU.

### Other models

The image contains only the challenge model (`psmareg_challenge.pt`). To run another released model
from the GitHub Release, such as `psmareg_allpairs.pt`, mount it and point `PSMAREG_MODEL` at it:

```bash
docker run ... \
    --mount type=bind,source=/path/to/weights,target=/weights,readonly \
    -e PSMAREG_MODEL=/weights/psmareg_allpairs.pt \
    jrfu/psmareg_abakei:latest <the five paths as above>
```

## Build

From the repository root, with the release weights saved as `docker/model.pt`:

```bash
cp /path/to/psmareg_challenge.pt docker/model.pt
docker build -f docker/Dockerfile -t jrfu/psmareg_abakei:latest .
```

On Apple Silicon, build for the servers' architecture:

```bash
docker buildx build --platform linux/amd64 -f docker/Dockerfile -t jrfu/psmareg_abakei:latest .
```
