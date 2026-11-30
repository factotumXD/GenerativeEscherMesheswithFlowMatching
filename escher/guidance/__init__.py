"""Load the selected prior and prepare conditioning in the renderer's batch order."""

import torch


@torch.no_grad()
def _sds_embeddings(model, prompts, negative_prompt, images_per_prompt):
    negative = model.get_text_embeds(negative_prompt)
    positive = torch.cat([model.get_text_embeds(prompt) for prompt in prompts])
    positive = positive.repeat_interleave(images_per_prompt, dim=0)
    del model.text_encoder
    return torch.cat((positive, negative.expand_as(positive)))


def load_guidance(args, prompts, images_per_prompt):
    """Return a backend with train_step(rgb, text_embeddings) and its cached embeddings."""
    if args.GUIDANCE == "MOSS_RFDS":
        from .moss_rfds import load_moss_rfds

        return load_moss_rfds(args, prompts, images_per_prompt)
    if args.GUIDANCE == "SD":
        from .sd import Config, StableDiffusion

        model = StableDiffusion(Config(
            pretrained_model_name_or_path=args.PRETRAINED_MODEL_NAME_OR_PATH,
            textual_inversion=(
                "/home/groueix/GenerativeEscherPatterns/diffusers/examples/textual_inversion/"
                "textual_inversion_cat/learned_embeds.safetensors" if args.TEXTUAL_INVERSION else ""
            ),
            guidance_scale=args.GUIDANCE_SCALE,
            half_precision_weights=args.USE_HALF_PRECISION,
            grad_clip=[0, 2.0, 8.0, 1000] if args.CLIP_GRADIENTS_IN_SDS else None,
        ))
    elif args.GUIDANCE == "IF":
        from .deepfloyd import DeepFloydGuidance

        model = DeepFloydGuidance()
    else:
        raise ValueError(f"Unknown GUIDANCE={args.GUIDANCE!r}. Choose SD, IF or MOSS_RFDS.")
    return model, _sds_embeddings(model, prompts, args.NEGATIVE_PROMPT, images_per_prompt)
