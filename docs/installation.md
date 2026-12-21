# Installation and configuration

This guide describes how to install Dolphin Tracker and its dependencies, configure the environment, and verify that it can run on a GPU. It is intended for users with some experience installing software on Linux and using the command line.

The guide is based on installation in a fresh conda environment, and uses specific tested pytorch+cuda packages. If you already have a compatible environment, Dolphin Tracker may work within it, but because of the complexity of GPU dependencies, we cannot guarantee that it will work in every environment. If you encounter problems, consider creating a new conda environment and following the instructions below.

## Storage locations

Consider alternate locations if your home directory has a limited quota or
your cluster recommends storing large files elsewhere. The Conda environment
and package caches, model weights, extracted frames, and outputs can take
substantial space. On an HPC cluster, use locations accessible from compute
nodes and consider the site's storage and retention policies. If your default
locations have enough space, no changes are necessary.

## System prerequisites

Dolphin Tracker is intended to run on x86-64 Linux with an NVIDIA GPU. A compatible NVIDIA driver must be installed on the machine that
will run the tracker. Prebuilt PyTorch packages generally provide their own
CUDA runtime dependencies; installing the full system CUDA Toolkit is not
normally necessary for inference.

You will also need Git, FFmpeg, and a Conda installation. Miniforge is one
option for Conda; an existing Conda installation can be used instead.

On an HPC cluster, check the site's instructions first: administrators may
already provide the NVIDIA driver, Conda, and FFmpeg, possibly through
environment modules. Do not install system packages or drivers on shared
machines without administrator guidance. GPU checks must be performed on an
allocated GPU compute node, not assumed to work on a login node.

### System packages and NVIDIA driver

Check whether Git and FFmpeg are available:

```bash
git --version
ffmpeg -version
```

If either is missing, install it with your system package manager. For example,
on Ubuntu:

```bash
sudo apt update
sudo apt install git ffmpeg
```

Check that the NVIDIA driver can see the GPU on the machine where the tracker
will run:

```bash
nvidia-smi
```

If this does not report the expected GPU, resolve the driver or cluster
allocation issue before continuing. Follow your distribution's NVIDIA driver
instructions and choose a driver compatible with your GPU and intended
PyTorch build. For example, see
[Ubuntu's driver installation guide](https://ubuntu.com/server/docs/how-to/graphics/install-nvidia-drivers/).
The appropriate driver may differ between a workstation and a server.
This check alone does not establish that the selected PyTorch build can use
the GPU; that will be verified after PyTorch installation.

### Install Miniforge

Check whether Conda is available:

```bash
conda --version
```

If it is, skip to [Create a Conda environment](#create-a-conda-environment).
Otherwise, install Miniforge using the
[official Linux installer](https://conda-forge.org/download/):

```bash
curl -fLO https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
```

Verify the download against the checksum provided with the corresponding
[Miniforge release](https://github.com/conda-forge/miniforge/releases), then
run the installer:

```bash
bash Miniforge3-Linux-x86_64.sh
```

Follow the installer prompts, including shell initialization. For more
installation details, see the
[Miniforge instructions](https://github.com/conda-forge/miniforge). To install
Miniforge outside your home directory, choose a different installation path
when prompted.

To prevent Conda's `base` environment from activating automatically in new
shells, run:

```bash
~/miniforge3/bin/conda config --set auto_activate_base false
```

Replace `~/miniforge3` if you chose a different installation location.

Open a new terminal and check that Conda is available:

```bash
conda --version
```

If Conda is not found and you installed Miniforge at its default location,
initialize it for Bash with:

```bash
~/miniforge3/bin/conda init bash
```

This updates your Bash startup configuration. Open a new terminal and run
`conda --version` again. If you chose a different installation location, use
that path instead of `~/miniforge3`. For other shells, see the
[Miniforge instructions](https://github.com/conda-forge/miniforge).

## Create a Conda environment

To use a different location for Conda's package cache, optionally set:

```bash
export CONDA_PKGS_DIRS="/path/to/conda-pkgs"
```

Replace the example path with your own. This applies to the current shell;
set it again in new shells where you install Conda packages.

Create an isolated environment with Python 3.12 and pip:

```bash
conda create --name dolphin-tracker python=3.12 pip
```

Activate it:

```bash
conda activate dolphin-tracker
```

Alternatively, to place the environment at a specific location, replace the
two commands above with:

```bash
conda create --prefix /path/to/dolphin-tracker python=3.12 pip
conda activate /path/to/dolphin-tracker
```

Check that Python and pip are available in the active environment:

```bash
python --version
python -m pip --version
```

Activate this environment whenever you install or run Dolphin Tracker. To
leave it, run `conda deactivate`.

## Install PyTorch and torchvision

To use a different location for pip's package cache, optionally set:

```bash
export PIP_CACHE_DIR="/path/to/pip-cache"
```

Replace the example path with your own. This applies to the current shell;
set it again in new shells where you install packages with pip.

Find your GPU's compute capability in NVIDIA's lists of
[current GPUs](https://developer.nvidia.com/cuda/gpus) and
[legacy GPUs](https://developer.nvidia.com/cuda/gpus/legacy). Use `nvidia-smi`
on the GPU machine if you need to identify the model. Select the corresponding
command below, and ensure the NVIDIA driver is compatible with your GPU and
chosen CUDA build. See
[PyTorch's installation guide](https://pytorch.org/get-started/locally/) and
[NVIDIA's CUDA compatibility guide](https://docs.nvidia.com/deploy/cuda-compatibility/)
for driver requirements.

For compute capabilities **7.5 through 12.0**, install PyTorch 2.16.0 with
CUDA 13.2:

```bash
pip install torch==2.16.0 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu132
```

For compute capabilities **5.0 through 7.0**, install PyTorch 2.14.1 with
CUDA 12.6:

```bash
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
```

These ranges are intended for existing GPUs on x86-64 Linux, not a guarantee
for every GPU or driver combination. For a different configuration, consult
[PyTorch's installation guide](https://pytorch.org/get-started/locally/) or
its [previous versions](https://pytorch.org/get-started/previous-versions/).

On a machine with GPU access, check that PyTorch can run an operation on the
GPU:

```bash
python - <<'PY'
import torch
import torchvision

print("PyTorch:", torch.__version__)
print("torchvision:", torchvision.__version__)
print("PyTorch CUDA build:", torch.version.cuda)
if not torch.cuda.is_available():
    raise SystemExit("PyTorch cannot access a CUDA GPU.")
print("GPU:", torch.cuda.get_device_name(0))
print("GPU operation:", torch.ones(1, device="cuda"))
PY
```

If the check fails, verify the GPU allocation, driver, and PyTorch build before
continuing.

## Install Dolphin Tracker

## Obtain model weights

## Configure Dolphin Tracker

### Model weights and tracker files

### Alternate storage roots

### Drone profiles

## Verify GPU access

## Run the sample and check its output
