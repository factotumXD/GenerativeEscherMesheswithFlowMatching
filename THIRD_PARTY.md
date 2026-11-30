# Sources and modifications

## Generative Escher Meshes

The mesh parameterization, wallpaper-group constraints, solver, renderer, optimizer and original SD and DeepFloyd guidance come from Noam Aigerman and Thibault Groueix, *Generative Escher Meshes* (SIGGRAPH 2024). This repository descends from upstream commit `d65135f1994f3423895a8b23fac764b103106c22`. The Adobe Research License permits use and redistribution for noncommercial research subject to its conditions. The original license file is preserved byte for byte. The top-level LICENSE is its UTF-8 transcription. [Paper](https://arxiv.org/abs/2309.14564) · [Upstream source at the fork point](https://github.com/ThibaultGROUEIX/GenerativeEscherMeshes/tree/d65135f1994f3423895a8b23fac764b103106c22) · [Adobe Research License](license.txt)

| Files | Changes in this adaptation |
| --- | --- |
| `escher/main.py`, `escher/configs/` | Select the guidance backend, merge presets with saved configs and command-line overrides, group conditioning by subtile, support the current PyTorch step scheduler, and optionally skip the extended gallery. |
| `escher/guidance/__init__.py`, `escher/guidance/moss_rfds.py` | New backend selection, prompt caching and RFDS implementation for MOSS. |
| `escher/guidance/sd.py` | Truncate long prompts at the SD tokenizer's context length before CLIP encoding. |
| `escher/rendering/render_mesh_from_path.py` | Restore the bottom-up texture orientation when rendering an exported OBJ. |
| `escher/guidance/sd_dreambooth.py`, `escher/guidance/sd_textualinversion.py`, `escher/main_minimal.py` | Replace workstation paths in the examples and load optional demonstration models on invocation. |
| `escher/rendering/render_tiling_from_pkl.py`, `escher/rendering/render_tiling_core.py` | Use a portable checkpoint path, forward the video option and save highlighted tiles without waiting for an interactive plot window. |
| Setup files and documentation | Replace the machine-specific installation instructions, identify optional dependencies and document the validated MOSS environment. |
| `examples/flamenco/`, `examples/paper_runs.py`, `docs/` | The flamenco assets are outputs of the MOSS experiment. The overview adapts the layout of Figure 3 from the Escher paper using the exported mesh and texture. The validation panel shows three separate MOSS runs. |

## Guidance and model sources

- The upstream Stable Diffusion SDS implementation credits threestudio. The legacy guidance files were inherited from Generative Escher Meshes. The Apache 2.0 terms for the threestudio material are included. [threestudio](https://github.com/threestudio-project/threestudio) · [Apache License 2.0](LICENSES/Apache-2.0.txt)
- The RFDS method comes from Xiaofeng Yang and coauthors, *Text-to-Image Rectified Flow as Plug-and-Play Priors* (ICLR 2025). This repository implements the velocity residual and gradient weighting in MOSS's noise-time convention. [Authors’ implementation and citation](https://github.com/yangxiaofeng/rectified_flow_prior) · [Derivation used here](RFDS.md)
- OpenMOSS supplies the MOSS-Image-SFT weights, custom pipeline and tokenizer. The adapter loads these from the external snapshot at revision `f972bd4b4b9e3852133cc5da954d87bc32cd8fb9`. Its model card identifies Apache 2.0 as the model license. [Pinned model card](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT/tree/f972bd4b4b9e3852133cc5da954d87bc32cd8fb9) · [MOSS-Image source](https://github.com/OpenMOSS/MOSS-Image)
- The installer builds NVIDIA's nvdiffrast v0.4.0 from upstream. Stable Diffusion and DeepFloyd IF load their own checkpoints when selected. Each dependency and checkpoint carries its own terms. [nvdiffrast](https://github.com/NVlabs/nvdiffrast/tree/v0.4.0) · [DeepFloyd IF-I-XL](https://huggingface.co/DeepFloyd/IF-I-XL-v1.0)
