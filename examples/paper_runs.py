"""Run a single paper-inspired tile with eight views and two-view MOSS microbatches."""

import argparse
from pathlib import Path

EXAMPLES = {
    "alligator": ("ProjectivePlane", "A beautiful illustration of an alligator, a masterpiece"),
    "flamenco": ("OrbifoldI", "A beautiful illustration of a flamenco dancer"),
    "poppies": ("OrbifoldII", "A beautiful botanical illustration of poppies, a masterpiece"),
    "hand": ("OrbifoldI", "A beautiful illustration of an open hand"),
    "espresso": ("Torus", "A beautiful illustration of an espresso cup, a masterpiece."),
    "ant": ("OrbifoldII", "A black ink illustration of an ant, 4k"),
}


def run(options):
    import numpy as np
    import torch
    from tqdm import trange

    from escher.main import Escher
    from escher.OTE.core import GlobalDeformation
    from escher.geometry.vertex_augmentation import vertex_augmentation

    tiling, prompt = EXAMPLES[options.example]
    folder = options.output_dir or Path("output/paper-moss-rfds") / options.example
    checkpoint = folder / "restart.pt"
    if folder.exists() and any(folder.iterdir()) and not options.resume:
        raise SystemExit(f"{folder} already contains files. Choose a fresh --output-dir or supply --resume CHECKPOINT.")
    config = Path(__file__).resolve().parent / "flamenco/config.yaml"
    overrides = [f"CONF_FILE={config}", f"TILING_TYPE={tiling}", f"PROMPT={prompt}",
                 f"OUTPUT_DIR={folder}", f"N_STEPS={options.steps}"]
    if options.model_path:
        overrides.append(f"MOSS.model_path={options.model_path}")
    mesh = Escher(overrides)
    np.random.seed(mesh.args.SEED % 2**32)
    batch = mesh.args.IMAGE_BATCH_SIZE
    positive, negative = mesh.text_embeds
    pair_size = 2
    # All eight views depict a single prompt, so each pair shares the same conditioning.
    embeds = tuple(tuple(x[:pair_size] for x in branch) for branch in (positive, negative))
    eye = torch.eye(2, device=mesh.device)
    params = [p for group in mesh.optimizer.param_groups for p in group["params"]]
    completed = 0
    if options.resume:
        # The run checkpoint includes NumPy RNG and optimizer state. Only load a trusted file.
        state = torch.load(options.resume, map_location="cpu", weights_only=False)
        if (state["name"], state["steps"], state["batch"]) != (options.example, options.steps, batch):
            raise ValueError("Checkpoint example, target step count and batch size must match.")
        with torch.no_grad():
            for param, saved in zip(params, state["parameters"], strict=True):
                param.copy_(saved)
        mesh.optimizer.load_state_dict(state["optimizer"])
        mesh.scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        np.random.set_state(state["numpy_rng"])
        completed = state["step"]
        del state

    def geometry():
        weights = 0.9 * mesh.W.sigmoid() + 0.05
        vertices, _, solved = mesh.solver.solve(weights)
        if not solved:
            raise RuntimeError("Tutte solve residual exceeded tolerance")
        vertices = vertices.to(mesh.device)
        rotation = mesh.global_map.get_matrix(global_rotation=True, map_type=GlobalDeformation.MapType.IDENTITY)
        return vertices, rotation, GlobalDeformation.map(vertices, rotation), weights

    def texture():
        return (0.05 + 0.9 * mesh.color_parameters[..., :1].sigmoid()).expand(-1, -1, -1, 3)

    for step in trange(completed + 1, options.steps + 1, initial=completed, total=options.steps):
        mesh.optimizer.zero_grad(set_to_none=True)
        _, _, mapped, _ = geometry()
        views = vertex_augmentation(mapped, eye, True, False, batch)
        drop = np.random.choice([False, True], size=batch, p=[0.5, 0.5])
        drop[0] = False
        flat_colors = torch.rand(batch, 1, 1, 1, device=mesh.device)
        mask = torch.as_tensor(drop, device=mesh.device).view(-1, 1, 1, 1)
        rgb = mesh.render(views, None, torch.where(mask, flat_colors, texture()).contiguous())[..., :3]

        # Keep one renderer graph while releasing each pair's VAE graph after its backward pass.
        gradients = []
        for pair in rgb.split(pair_size):
            pair = pair.detach().contiguous().requires_grad_()
            loss, _ = mesh.guidance_model.train_step(pair, embeds)
            grad, = torch.autograd.grad(loss, pair)
            gradients.append(grad * (pair_size / batch))
        rgb.backward(torch.cat(gradients))
        if not torch.isfinite(mesh.W.grad).all():
            raise FloatingPointError(f"Nonfinite mesh gradient at step {step}")
        mesh.optimizer.step()
        mesh.scheduler.step()

        if step % 100 == 0 or step == options.steps:
            temporary = checkpoint.with_suffix(".tmp")
            torch.save(dict(name=options.example, steps=options.steps, batch=batch, step=step,
                            parameters=[p.detach().cpu() for p in params], optimizer=mesh.optimizer.state_dict(),
                            scheduler=mesh.scheduler.state_dict(), cpu_rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state(), numpy_rng=np.random.get_state()), temporary)
            temporary.replace(checkpoint)

    with torch.no_grad(), torch.random.fork_rng(devices=[mesh.device.index or 0]):
        vertices, rotation, mapped, weights = geometry()
        torch.manual_seed(23)
        views = vertex_augmentation(mapped, eye, False, False, 1)
        tex = texture().contiguous()
        rgba = mesh.render(views, None, tex)
        mesh.visualizer(options.steps, vertices, tex, rotation, views, rgba, weights,
                        save_anyway=True, make_videos=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", choices=EXAMPLES)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--output-dir", type=Path, help="Directory for this tile's exports and restart.pt")
    parser.add_argument("--model-path", type=Path, help="Local MOSS-Image-SFT snapshot")
    parser.add_argument("--resume", type=Path, help="Trusted restart.pt from this example and step schedule")
    options = parser.parse_args()
    if options.steps < 1:
        parser.error("--steps must be positive")
    run(options)
