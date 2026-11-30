"""
export MODEL_NAME="stabilityai/stable-diffusion-2-1-base"
export INSTANCE_DIR="data_dreambooth/4_escher"
export OUTPUT_DIR="data_dreambooth/4_escher_dreambooth"

accelerate launch train_dreambooth.py \
  --pretrained_model_name_or_path=$MODEL_NAME  \
  --instance_data_dir=$INSTANCE_DIR \
  --output_dir=$OUTPUT_DIR \
  --instance_prompt="a photo of sks" \
  --resolution=512 \
  --train_batch_size=1 \
  --gradient_accumulation_steps=1 \
  --learning_rate=5e-6 \
  --lr_scheduler="constant" \
  --lr_warmup_steps=0 \
  --max_train_steps=400 
  
"""

if __name__ == "__main__":
    import os
    from pathlib import Path

    import torch
    from diffusers import DiffusionPipeline

    model_path = os.environ.get("OUTPUT_DIR", "data_dreambooth/4_escher_dreambooth")
    pipeline = DiffusionPipeline.from_pretrained(model_path, torch_dtype=torch.float16, use_safetensors=True).to("cuda")
    Path("test").mkdir(exist_ok=True)
    for prompt, suffix in [(" smoking a pipe", "_pipe"), ("", ""), (" at the beach", "_beach")]:
        image = pipeline(f"A photo of sks{prompt}", num_inference_steps=50, guidance_scale=7.5).images[0]
        image.save(f"test/4_escher_dreambooth{suffix}.png")
