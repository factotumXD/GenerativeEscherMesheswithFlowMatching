# Flamenco dancer

The [OBJ](final_mesh.obj) contains 1,600 vertices and 3,042 triangles. Keep it beside [material.mtl](material.mtl) and [material_0.png](material_0.png) when opening it in a mesh viewer. The [isolated tile](final_mesh.png) and [highlighted periodic tiling](tile_5highlight.png) can be viewed directly on GitHub.

## Reproduce the optimization

From the repository root, after following the [MOSS installation and checkpoint instructions](../../README.md), run

```sh
python examples/paper_runs.py flamenco
```

The runner writes to `output/paper-moss-rfds/flamenco/`. It reads the [saved settings](config.yaml), uses a 40 × 40 mesh with `OrbifoldI` (442) symmetry and optimizes a grayscale texture and a global rotation. Each of the 6,000 updates uses eight views of the same tile. The first keeps the reference pose and texture. Other views receive rigid augmentations and have a 50% chance of receiving a flat color. Each view gets one RFDS time and noise draw. The runner evaluates MOSS two views at a time and combines the eight image gradients before updating the mesh once. This recipe uses a different optimization loop from the 800-step quick start.

The runner saves `restart.pt` every 100 updates and at completion. To continue an interrupted run, pass its trusted checkpoint with `--resume output/paper-moss-rfds/flamenco/restart.pt`. To regenerate the exports from the included 6,000-step state, run

```sh
python examples/paper_runs.py flamenco --resume examples/flamenco/restart.pt --output-dir output/flamenco-export
```

The same runner accepts `alligator`, `poppies`, `hand`, `espresso` and `ant`. Use `--steps 1 --output-dir output/smoke` for a short GPU check. The original paper presents SDS results. These commands use MOSS-RFDS with the corresponding prompts and tiling groups. [Experiment code](../paper_runs.py) · [Generative Escher Meshes](https://arxiv.org/abs/2309.14564)
