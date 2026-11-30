"""Latent RFDS for the MOSS-Image-SFT checkpoint. See RFDS.md for the clean-time convention."""

import math
from pathlib import Path

import torch
import torch.nn.functional as F


class MossRFDS:
    def __init__(self, vae, transformer, num_train_timesteps, config):
        self.vae = vae.eval().requires_grad_(False)
        self.transformer = transformer.eval().requires_grad_(False)
        self.num_train_timesteps = num_train_timesteps
        self.min_t = config.min_t
        self.max_t = config.max_t
        self.scale = config.guidance_scale
        self.uncond_skip_layers = tuple(config.uncond_skip_layers)

    def train_step(self, rgb, text_embeddings):
        """Return the surrogate loss and one sampled clean-time fraction per render."""
        pixels = rgb.permute(0, 3, 1, 2).to(dtype=self.vae.dtype) * 2 - 1
        # Invert the checkpoint's decoder preprocessing. Keep the encoder input
        # differentiable so the latent gradient reaches the texture and vertices.
        z = self.vae.encode(pixels).latent_dist.mode()
        clean = self.vae.bn(F.pixel_unshuffle(z, 2)).float()
        batch = clean.shape[0]
        with torch.no_grad():
            t = torch.empty(batch, device=clean.device).uniform_(self.min_t, self.max_t)
            noise_time = 1 - t
            sigma = noise_time.view(batch, 1, 1, 1)
            noise = torch.randn_like(clean)
            noisy = clean.lerp(noise, sigma)
            timestep = noise_time * self.num_train_timesteps
            positive, negative = text_embeddings
            prediction = self.transformer(noisy, timestep, *positive).sample.float()
            if negative is not None:
                uncond = self.transformer(noisy, timestep, *negative, skip_layers=self.uncond_skip_layers).sample.float()
                prediction = uncond + self.scale * (prediction - uncond)

            # MOSS predicts d x / d sigma = noise - clean. Substituting v=-prediction
            # in (t-1) * (v - (clean-noise)) gives the gradient below.
            grad = sigma * (prediction - (noise - clean))
            target = clean - grad
        return 0.5 * F.mse_loss(clean, target, reduction="sum") / batch, t


def load_moss_rfds(args, prompts, images_per_prompt):
    config = args.MOSS
    if not 0 <= config.min_t < config.max_t <= 1:
        raise ValueError("MOSS requires 0 <= min_t < max_t <= 1 in RFDS clean time.")
    if not math.isfinite(config.guidance_scale) or config.guidance_scale < 0:
        raise ValueError("MOSS.guidance_scale must be finite and nonnegative.")
    if args.RENDERER_IMAGE_DIM <= 0 or args.RENDERER_IMAGE_DIM % 16:
        raise ValueError("MOSS needs a positive RENDERER_IMAGE_DIM divisible by 16.")

    from diffusers import DiffusionPipeline
    from huggingface_hub import snapshot_download

    if config.model_path:
        path = Path(config.model_path).expanduser()
        if not (path / "pipeline_moss_image.py").is_file():
            raise FileNotFoundError(f"Missing MOSS checkpoint pipeline in {path}")
    else:
        path = snapshot_download(
            "OpenMOSS-Team/MOSS-Image-SFT", revision="f972bd4b4b9e3852133cc5da954d87bc32cd8fb9",
            local_files_only=True,
        )
    dtype = torch.bfloat16 if args.USE_HALF_PRECISION else torch.float32
    pipe = DiffusionPipeline.from_pretrained(
        str(path), custom_pipeline="pipeline_moss_image", trust_remote_code=True, local_files_only=True,
        torch_dtype={"default": dtype, "vae": torch.float32},
    )
    # Encode on CPU once. Only the VAE and DiT occupy accelerator memory during optimization.
    positive = pipe.encode_prompt(list(prompts))
    positive = tuple(x.repeat_interleave(images_per_prompt, dim=0).to(args.DEVICE) for x in positive)
    negative = None
    if config.guidance_scale != 1:
        batch = len(prompts) * images_per_prompt
        negative = tuple(x.repeat_interleave(batch, dim=0).to(args.DEVICE) for x in pipe.encode_prompt(args.NEGATIVE_PROMPT))
    pipe.text_encoder = None
    model = MossRFDS(
        pipe.vae.to(args.DEVICE), pipe.transformer.to(args.DEVICE), pipe.scheduler.config.num_train_timesteps, config,
    )
    return model, (positive, negative)
