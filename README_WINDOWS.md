# DeepVoxels on Windows

This repository has been set up and smoke-tested on a Windows machine with an NVIDIA GPU using the local virtual environment in `.venv`.

## Requirements

- Python 3.11 in `.venv`
- CUDA-enabled PyTorch installed in `.venv`
- The repository submodule `pytorch_prototyping` initialized
- A dataset folder with this structure:
  - `intrinsics.txt`
  - `rgb/`
  - `pose/`

The included `plant_data/` folder was converted into that layout and can be used as a local test dataset.

## Run training

From the repository root, run:

```powershell
.\.venv\Scripts\python.exe run_deepvoxels.py --train_test train --data_root plant_data --logging_root smoke_logs --max_epoch 1 --img_sidelength 256 --no_occlusion_net --sampling_pattern skip_1 --experiment_name smoke
```

Recommended options for a quick local check:
- `--max_epoch 1`
- `--img_sidelength 256`
- `--no_occlusion_net`
- `--sampling_pattern skip_1`

For a longer run, remove the smoke-test options and increase `--max_epoch`.

## Run testing

After training, use a saved checkpoint:

```powershell
.\.venv\Scripts\python.exe run_deepvoxels.py --train_test test --data_root plant_data --logging_root smoke_logs --checkpoint C:\path\to\checkpoint.pth --no_occlusion_net --img_sidelength 256
```

The test output is written under `logging_root/test_traj/`.

Note: replace the checkpoint path with a real file path and do not include angle brackets in PowerShell.
The checkpoint must match the model settings used during training, especially `--no_occlusion_net` and `--img_sidelength`.

For this workspace, a valid checkpoint is:

```powershell
.\.venv\Scripts\python.exe run_deepvoxels.py --train_test test --data_root plant_data --logging_root smoke_logs --checkpoint smoke_logs\logs\05_12\00-02-43_skip_1_200.00_l1_weight_2_trgt__plant_datasmoke\model-epoch_0_iter_2.pth --no_occlusion_net --img_sidelength 256
```

## Analysis

### TensorBoard

Training writes summaries to the `runs/` subfolder inside `logging_root`.

Start TensorBoard with:

```powershell
.\.venv\Scripts\python.exe -m tensorboard.main --logdir smoke_logs\runs
```

Then inspect:
- training losses
- depth visualizations
- generated novel views
- nearest-neighbor reference images

### Saved outputs

Training checkpoints are written under:
- `smoke_logs/logs/...`

Testing outputs are written under:
- `smoke_logs/test_traj/...`

Useful files to inspect:
- generated RGB images in the test trajectory folder
- depth maps in the `depth/` subfolder
- `params.txt` in the training log folder

## Notes

- On Windows, `DataLoader` is configured with `num_workers=0` for stability.
- The code was adjusted to avoid autograd issues caused by in-place activations on modern PyTorch.
- The discriminator update order was fixed so generator backpropagation works correctly.

## Example dataset layout

```text
plant_data/
  intrinsics.txt
  rgb/
    000000.jpg
    000001.jpg
    ...
  pose/
    000000.txt
    000001.txt
    ...
```

## Quick verification

A successful smoke test should print training loss values for at least a few iterations before finishing or hitting the chosen epoch limit.
