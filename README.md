# Generative Escher Meshes with Flow Matching

Generate a periodic tiling from a text prompt by optimizing the boundary and texture of a single tile. This research adaptation of Noam Aigerman and Thibault Groueix’s *Generative Escher Meshes* adds **MOSS-Image-SFT with Rectified Flow Distillation Sampling (RFDS)**. The original Stable Diffusion and DeepFloyd IF score distillation (SDS) backends are also available. The Escher code is licensed for **noncommercial research use**. [Original paper](https://arxiv.org/abs/2309.14564) · [License](LICENSE) · [Sources and modifications](THIRD_PARTY.md)

![Periodic tiling of the optimized flamenco dancer](examples/flamenco/tile_5.png)

*“A beautiful illustration of a flamenco dancer.”* This MOSS run used the 442 wallpaper symmetry, 6,000 updates and eight views per update. Open the OBJ with its material and texture in the same folder to inspect the tile itself. [Textured mesh and recipe](examples/flamenco) · [Highlighted tile (PDF)](examples/flamenco/tile_5highlight.pdf)

## Generative Escher Meshes with RFDS

![Overview of Generative Escher Meshes with RFDS: optimizable Laplacian weights define a flamenco dancer mesh, an optimizable texture supplies its appearance, and differentiable rendering and a text prompt feed RFDS guidance; colored copies of the optimized tile form a periodic tiling.](docs/flamenco-rfds-overview.svg)

*Overview adapted from the original paper's Figure 3, using RFDS and the flamenco dancer example. (a) Gradients from RFDS propagate back to the tile's Laplacian weights and texture. (b) Colored copies of the optimized tile cover the plane.* [PDF](docs/flamenco-rfds-overview.pdf)

This adaptation of Generative Escher Meshes uses **Rectified Flow Distillation Sampling (RFDS)** to jointly optimize a tile's shape and texture from a text prompt. The resulting tile depicts the requested subject while fitting together with copies of itself to cover the plane without gaps or overlaps.

**Differentiable tile representation.** Optimizable Laplacian weights $\theta$ control the mesh vertices $V^\theta$ through the original method's differentiable tile representation. Its geometric constraints ensure that the mesh remains a valid tile without self-overlaps and can tile the plane perfectly. A separate optimizable texture image $\mathcal{I}$ supplies the tile's appearance. A differentiable renderer combines the mesh and texture to produce an image $\mathcal{R}$.

**Optimization with RFDS.** The rendered image and a user-given text prompt provide the inputs for RFDS guidance from a frozen, pretrained rectified flow model. In this implementation, MOSS-Image-SFT predicts a velocity for a noisy encoding of the render, and RFDS uses the velocity residual to supply an optimization gradient. Gradients propagate back through the image encoder, renderer and tile representation to update both the Laplacian weights $\theta$ and texture $\mathcal{I}$. See the [RFDS derivation](RFDS.md) for details.

**Flamenco dancer example and final tiling.** The example in [`examples/flamenco`](examples/flamenco) uses the prompt **“A beautiful illustration of a flamenco dancer”**. After optimization, copies of the resulting textured tile are arranged using its tiling transformations and colored with different colors to produce the final pattern. The example includes the [optimization configuration](examples/flamenco/config.yaml) and a [rendered tiling (PDF)](examples/flamenco/tile_5highlight.pdf).

## Install

Mesh optimization requires Linux with an NVIDIA GPU, a C++ compiler, Git and a CUDA toolkit with `nvcc` compatible with the installed PyTorch build. Install FFmpeg on your PATH for video exports. The MOSS runs used an RTX 5090 with 32 GB VRAM, Python 3.11, CUDA 12.8, PyTorch 2.9.0 and nvdiffrast 0.4.0. The following commands install that configuration in a virtual environment.

```sh
git clone https://github.com/factotumXD/GenerativeEscherMesheswithFlowMatching.git
cd GenerativeEscherMesheswithFlowMatching
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu128
./install.sh moss
```

The installer uses the active environment and builds nvdiffrast against its PyTorch headers. If your toolkit is in a custom location, set `CUDA_HOME` before running it. For a dedicated SDS environment, use `./install.sh sd` or `./install.sh if` after installing compatible CUDA builds of PyTorch and torchvision. The IF option installs its additional dependencies. For the original baseline HTML reports, install the optional tools with `python -m pip install -e '.[baselines]'`. [MOSS package versions](requirements-moss.txt) · [Renderer installation](https://nvlabs.github.io/nvdiffrast/) · [Troubleshooting](Troubleshooting.md)

## Generate a tile

Download the pinned MOSS snapshot once. The loader reads and executes the custom Python pipeline supplied with this revision. For an existing copy, pass `MOSS.model_path=/path/to/snapshot` to the optimizer.

```sh
hf download OpenMOSS-Team/MOSS-Image-SFT --revision f972bd4b4b9e3852133cc5da954d87bc32cd8fb9
python -m escher.main CONF_FILE=configs/moss_rfds.yaml \
  PROMPT="A beautiful illustration of an open hand" \
  OUTPUT_DIR=output/hand TEXTURE_DROP_PROB=100 FINAL_GALLERY=False
```

The preset runs 800 updates. Inspect `output/hand/final_mesh.png` for the isolated tile and `output/hand/tile_5.png` for its periodic tiling. The same directory contains the OBJ, material, texture, resolved config and `results.pkl`. To reproduce the 6,000-update flamenco example, use its experiment runner. [Flamenco settings and commands](examples/flamenco/README.md)

To use the original Stable Diffusion SDS pipeline, run the following command in an SDS environment. The default model ID, `stabilityai/stable-diffusion-2-1-base`, requires Hub access or an existing cache. For a local Diffusers checkpoint, replace the path in the example. For DeepFloyd, use `GUIDANCE=IF` with access to `DeepFloyd/IF-I-XL-v1.0`.

```sh
python -m escher.main GUIDANCE=SD TILING_TYPE=OrbifoldIII \
  PRETRAINED_MODEL_NAME_OR_PATH=/path/to/sd-snapshot \
  PROMPT="A beautiful illustration of a flower, a masterpiece" OUTPUT_DIR=output/flower
```

### Configuration

The entry point merges the base config, an optional `CONF_FILE`, then command-line overrides. Use `configs/moss_rfds.yaml` for the bundled preset, or supply the path to a saved YAML file. [Base settings and tiling types](escher/configs/base.yaml) · [MOSS preset](escher/configs/moss_rfds.yaml)

| Setting | Meaning |
| --- | --- |
| `GUIDANCE` | `SD` (default) or `IF` selects DDPM-based SDS. `MOSS_RFDS` selects MOSS. |
| `MOSS.guidance_scale`, `MOSS.uncond_skip_layers` | The mesh preset uses CFG 12. The checkpoint's sampling scale is 3 and its negative branch skips block 22. Use `[]` for full-depth CFG. |
| `MOSS.min_t`, `MOSS.max_t` | Uniform clean-time sampling bounds. The preset uses 0.02 to 0.8, where zero denotes noise and one denotes clean data. |
| `IMAGE_BATCH_SIZE`, `RENDERER_IMAGE_DIM` | Each rendered view receives its own time and noise draw. The preset uses two 512 × 512 views. Batch size must be a multiple of the prompt count. The MOSS render side must be divisible by 16. |
| `TEXTURE_DROP_PROB` | Percentage chance of replacing a view's texture with a flat color. The first view always keeps its texture. |
| `USE_HALF_PRECISION` | MOSS uses bfloat16 for the text encoder and transformer when enabled. The VAE and RFDS arithmetic use float32. |
| `FINAL_GALLERY` | Set to `False` to export the mesh and a five-grid tiling. Set to `True` for extra grid sizes and videos. |
| `TEXTUAL_INVERSION`, `TEXTUAL_INVERSION_PATH` | Enable learned embeddings for SD and supply the path to the embedding file. |

To render another grid size from a trusted run's saved geometry and texture, use

```sh
python -m escher.rendering.render_tiling_from_pkl --path output/hand/results.pkl --grid_sizes 10 --num_labels 1
```

## Validation

![Optimized meshes for an open hand, espresso cup and ant above their periodic tilings](docs/moss-rfds-validation.jpg)

These three independent RTX 5090 runs used the quick-start settings above, seed `62389572394075`, 512 × 512 renders and a 32 × 32 mesh. To repeat one, substitute its prompt and give it a fresh output directory.

| Tile | Exact prompt |
| --- | --- |
| Hand | A beautiful illustration of an open hand |
| Espresso | A beautiful illustration of an espresso cup, a masterpiece. |
| Ant | A black ink illustration of an ant, 4k |

All three runs produced finite losses and consistently oriented triangles. The exported mesh previews matched the corresponding checkpoint renders to a mean absolute error below 0.0003 on a 0–1 scale. The subjects are recognizable in the textures, with visible crosshatching and nearly square tile outlines.

The guidance tests run on CPU with PyTorch and require no model download. From the repository root, run

```sh
python -m unittest discover -s tests -v
```

The tests check the RFDS gradient against a known velocity field and the SDS conditioning order for multiple subtiles. GitHub Actions also builds the Python wheel and regenerates the overview from the checked-in flamenco assets.
