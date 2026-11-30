# **Generative Escher Meshes with Flow Matching**
![flamenco dancer](examples/flamenco/tile_5.png)
A flow matching adaptation of https://github.com/ThibaultGROUEIX/GenerativeEscherMeshes

## Generative Escher Meshes with RFDS

![Overview of Generative Escher Meshes with RFDS: optimizable Laplacian weights define a flamenco dancer mesh, an optimizable texture supplies its appearance, and differentiable rendering and a text prompt feed RFDS guidance; colored copies of the optimized tile form a periodic tiling.](docs/flamenco-rfds-overview.svg)

*Overview adapted from the original paper's Figure 3, using RFDS and the flamenco dancer example. (a) Gradients from RFDS propagate back to the tile's Laplacian weights and texture. (b) Colored copies of the optimized tile cover the plane.* [PDF](docs/flamenco-rfds-overview.pdf)

This adaptation of Generative Escher Meshes uses **Rectified Flow Distillation Sampling (RFDS)** to jointly optimize a tile's shape and texture from a text prompt. The resulting tile depicts the requested subject while fitting together with copies of itself to cover the plane without gaps or overlaps.

**Differentiable tile representation.** Optimizable Laplacian weights $\theta$ control the mesh vertices $V^\theta$ through the original method's differentiable tile representation. Its geometric constraints ensure that the mesh remains a valid tile without self-overlaps and can tile the plane perfectly. A separate optimizable texture image $\mathcal{I}$ supplies the tile's appearance. A differentiable renderer combines the mesh and texture to produce an image $\mathcal{R}$.

**Optimization with RFDS.** The rendered image and a user-given text prompt provide the inputs for RFDS guidance from a frozen, pretrained rectified flow model. In this implementation, MOSS-Image-SFT predicts a velocity for a noisy encoding of the render, and RFDS uses the velocity residual to supply an optimization gradient. Gradients propagate back through the image encoder, renderer and tile representation to update both the Laplacian weights $\theta$ and texture $\mathcal{I}$. See the [RFDS derivation](RFDS.md) for details.

**Flamenco dancer example and final tiling.** The example in [`examples/flamenco`](examples/flamenco) uses the prompt **“A beautiful illustration of a flamenco dancer”**. After optimization, copies of the resulting textured tile are arranged using its tiling transformations and colored with different colors to produce the final pattern. The example includes the [optimization configuration](examples/flamenco/config.yaml) and a [rendered tiling (PDF)](examples/flamenco/tile_5highlight.pdf).

## Install

Torch need to be > 2.0 for the sparse solver.
We use CUDA118 and python3.8 but other might work.

```
git clone https://github.com/ThibaultGROUEIX/GenerativeEscherPatterns.git
cd GenerativeEscherPatterns
```

Run `./install.sh` or follow these steps :

```
conda create -y -n  escher python=3.8
conda activate escher
```

then

```
conda install -y suitesparse
conda install -y -c conda-forge igl ffmpeg

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
pip install -e .
```

### Nvdiffrast renderer
Install the CUDA TOOLKIT 11.8.
```sh
export CUDA_HOME=/usr/local/cuda
sudo chmod -R 777 /usr/local/cuda 
git clone https://github.com/NVlabs/nvdiffrast.git
cd nvdiffrast
sudo apt-get update && sudo apt-get install -y --no-install-recommends \
    pkg-config \
    libglvnd0 \
    libgl1 \
    libglx0 \
    libegl1 \
    libgles2 \
    libglvnd-dev \
    libgl1-mesa-dev \
    libegl1-mesa-dev \
    libgles2-mesa-dev \
    cmake \
    ninja-build \
    curl
export PYTHONDONTWRITEBYTECODE=1
export NVIDIA_VISIBLE_DEVICES=all
export NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics
export PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH=/usr/lib64:$LD_LIBRARY_PATH
export PYOPENGL_PLATFORM=egl
pip install --upgrade pip
# python setup.py install : NotADirectoryError
pip install .
```
When you don't have admin privileges (no sudo access) on a Linux system, Use Conda to install instead
```sh
conda install -c conda-forge pkg-config libegl libgles libglvnd cmake ninja curl
```
Edit ~/.bashrc to set up environment variables:
```sh
vim ~/.bashrc
```
Add the following lines to ~/.bashrc:
```sh
export PYTHONDONTWRITEBYTECODE=1
export NVIDIA_VISIBLE_DEVICES=all
export NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics
export PYTHONUNBUFFERED=1
export PYOPENGL_PLATFORM=egl
```
Save and exit (:wq), then reload:
```sh
source ~/.bashrc
```
### DeeeFloyd

Follow these additional steps to install DeepFloyd
```sh
pip install bitsandbytes
pip install sentencepiece
``` 

## Quick Run

Remember to always activate the conda environment : `conda activate escher`
We use OmegaConf to load arguments. Base arguments are defined in `configs/base.yaml`. They can be overwritten by the command line :
```
python -m escher.main TILING_TYPE="OrbifoldIII" PROMPT="A beautiful illustration of a flower, a masterpiece" OUTPUT_DIR="./output"
```

* TILING_TYPE can be either of : Cylinder, KleinBottle, MobiusStrip, OrbifoldI, OrbifoldIHybrid, OrbifoldII,OrbifoldIIHybrid, OrbifoldIII, OrbifoldIV,OrbifoldIVHybrid, PinnedBoundary, ProjectivePlane, ReflectSquare, RightAngleHybrid, Torus


If you want to reuse a specific config file from a prior experiment:
```python -m escher.main CONF_FILE=/path/to/config/config.yaml```

### MOSS-Image-SFT with RFDS

Run from the repository root. The default `GUIDANCE=SD` selects the original Stable Diffusion SDS backend. `GUIDANCE=IF` selects DeepFloyd SDS. The MOSS preset selects RFDS and supplies mesh learning rates and a render batch size tested with that prior.

```sh
python -m escher.main CONF_FILE=configs/moss_rfds.yaml \
  PROMPT="A beautiful illustration of an open hand" OUTPUT_DIR=output/hand
```

**Environment.** MOSS requires a modern PyTorch stack. The GPU validation used Python 3.11, PyTorch 2.9.0+cu128, torchvision 0.24.0+cu128, Diffusers 0.39.0, Transformers 5.8.1, libigl 2.5.1 and nvdiffrast 0.4.0. To reproduce that stack in a fresh Python 3.11 environment with the CUDA 12.8 toolkit and a C++ compiler, run

```sh
pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-moss.txt 'diffusers==0.39.0' 'transformers==5.8.1' \
  'numpy>=1.26,<2' 'libigl==2.5.1' scipy trimesh matplotlib omegaconf ninja \
  imageio rich tqdm kornia jaxtyping setuptools wheel
pip install --no-build-isolation 'git+https://github.com/NVlabs/nvdiffrast.git@v0.4.0'
```

**Checkpoint.** The loader uses the local Hugging Face cache for `OpenMOSS-Team/MOSS-Image-SFT` at revision `f972bd4b4b9e3852133cc5da954d87bc32cd8fb9`. To use a copy elsewhere, pass `MOSS.model_path=/absolute/path/to/snapshot`. The directory must include the checkpoint's Python pipeline, tokenizer, text encoder, transformer, VAE and scheduler. Loading executes the custom pipeline supplied with that snapshot. On another machine, the same revision can be cached with

```sh
hf download OpenMOSS-Team/MOSS-Image-SFT --revision f972bd4b4b9e3852133cc5da954d87bc32cd8fb9
```

**Configuration.** The entry point merges `escher/configs/base.yaml`, the optional `CONF_FILE`, then command-line overrides. Config paths are relative to `escher/` or absolute. For example, `MOSS.guidance_scale=3` uses the checkpoint's sampling CFG scale. The mesh preset uses 12.

| Setting | Effect |
| --- | --- |
| `MOSS.min_t`, `MOSS.max_t` | Uniform RFDS clean-time range. Zero is noise and one is clean. The mesh preset uses 0.02 to 0.8. |
| `MOSS.uncond_skip_layers` | Transformer blocks skipped in the negative branch. The checkpoint default is `[22]`. Use `[]` for full-depth CFG or `MOSS.guidance_scale=1` for a single conditional prediction. |
| `RENDERER_IMAGE_DIM`, `IMAGE_BATCH_SIZE` | MOSS takes square RGB renders with side length divisible by 16. The preset uses 512 pixels and two renders. Batch size must be a multiple of the number of prompts. |
| `USE_HALF_PRECISION` | For MOSS, use bfloat16 text encoder and transformer weights. The VAE and RFDS arithmetic use float32. |
| `FINAL_GALLERY` | Set to `False` to save the final mesh, texture, render, checkpoint and a five-grid tiling while skipping the extra grid sizes and movies. |

**How the guidance works.** The VAE encodes each render through its posterior mode. The adapter packs 2×2 latent patches and normalizes their 128 channels with the checkpoint's running statistics. At RFDS clean time `t`, it queries the transformer at `sigma * num_train_timesteps`, where `sigma = 1 - t`. MOSS predicts velocity toward noise. Its native prediction gives the latent gradient `sigma * (prediction - (noise - clean))`. A detached target applies that gradient through the frozen VAE to the mesh and texture. Prompt embeddings and attention masks are computed once. [RFDS derivation](RFDS.md)

**Sources and modifications.** The mesh optimizer, renderer and legacy SDS implementations come from Generative Escher Meshes. This integration changes backend selection, configuration merging and the optional final gallery in `escher/main.py`. It also removes an obsolete `StepLR` argument for current PyTorch. In `escher/rendering/render_mesh_from_path.py`, reloading the material PNG now restores the renderer’s bottom-up texture orientation so the OBJ preview matches the optimized mesh. The new adapter loads OpenMOSS's Apache-2.0 pipeline directly from the checkpoint and adds differentiable render encoding and the RFDS update locally. All model and pipeline files stay in the external snapshot. [Generative Escher Meshes](https://github.com/ThibaultGROUEIX/GenerativeEscherMeshes) · [Escher license](license.txt) · [OpenMOSS code](https://github.com/OpenMOSS/MOSS-Image) · [Pinned MOSS pipeline](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT/blob/f972bd4b4b9e3852133cc5da954d87bc32cd8fb9/pipeline_moss_image.py)

#### Prompt validation

Each prompt ran as a separate 800-step mesh optimization on an RTX 5090 with the local SFT checkpoint, seed `62389572394075`, 512×512 renders and a 32×32 mesh. The validation used the MOSS preset with `TEXTURE_DROP_PROB=100 FINAL_GALLERY=False`. With a batch of two, the first view retains its texture and the second receives a flat color.

| Output directory | Exact prompt |
| --- | --- |
| `output/rfds-validation/hand` | A beautiful illustration of an open hand |
| `output/rfds-validation/espresso` | A beautiful illustration of an espresso cup, a masterpiece. |
| `output/rfds-validation/ant` | A black ink illustration of an ant, 4k |

![Exported meshes for the hand, cup and ant above their periodic tilings](docs/moss-rfds-validation.jpg)

All three runs produced finite losses and consistently oriented triangles. Each exported mesh preview matched its checkpoint render to a mean absolute error below 0.0003 on a 0–1 scale. The subjects are recognizable in the texture. Crosshatching remains visible and the tile boundaries are nearly square.

Run `python -m unittest discover -s tests -v` for the RFDS gradient and SDS conditioning-order checks. A separate two-prompt MOSS run confirmed that mixed-length prompt masks follow the correct subtiles and that both Tutte weights and texture receive finite, nonzero gradients. The legacy SDS entry point also completed a three-step, two-prompt run using a pre-change config and a miniature, randomly initialized Stable Diffusion checkpoint.

### Other arguments :
Check out all the arguments in `configs/base.yaml`. 


### Visualization 
By default, the code will generate tilings at different resolution, as well as a video of the camera moving over the liting. You can achieve the same result from a checkpoint (all logs from an experiment are stored in a `.pkl` )

```
python -m escher.rendering.render_tiling_from_pkl --path path/to/pkl --make_infinite_video --grid_sizes 10 --make_video --num_labels 1
```
This will produce a video of the camera moving over the tiling, as well as a video where tiles appear one by one, as well as static images of the tiling at different resolutions.

## Misc
* Deepfloyd is twice faster than SD (6it/sec versus 3it/sec)
* SD with latent opt is even faster (10it / seconds)
* High guidance is critical
* Larger batch-sizes help

## Areas of Improvements
* Distorsion is probably bad for optimization. It would be great to continuously remesh and update the constraints accordingly
![319353292-877d74b9-8d0f-472d-835e-bab4884eedb7](https://github.com/ThibaultGROUEIX/GenerativeEscherMeshes/assets/11445067/36fcb5ce-7bc2-4633-869a-f4190703de8f)
* Post-process the texture with generative fill to create texture variations with the same shape
* Autoconvert the output to Adobe Illustrator file format
