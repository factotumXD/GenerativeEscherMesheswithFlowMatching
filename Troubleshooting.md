# Troubleshooting

**The installer cannot find nvcc.** Building nvdiffrast requires a CUDA toolkit and a C++ compiler. Compare `nvcc --version` with `python -c "import torch; print(torch.version.cuda)"`. Set `CUDA_HOME` to the toolkit directory containing `bin/nvcc` and rerun the installer. [nvdiffrast installation](https://nvlabs.github.io/nvdiffrast/)

**MOSS cannot find the snapshot.** The adapter reads its pinned revision from the local Hugging Face cache. Download it into the cache used for optimization, or pass `MOSS.model_path=/path/to/snapshot`. A complete snapshot contains `pipeline_moss_image.py`, the tokenizer, the text encoder, the transformer, the VAE and the scheduler. [Download command](README.md#generate-a-tile)

**CUDA runs out of memory.** For the general MOSS optimizer, reduce `IMAGE_BATCH_SIZE` to a positive multiple of the prompt count. The quick start uses two 512 × 512 renders. The paper-example runner preserves its batch of eight by evaluating two renders at a time. [Configuration](README.md#configuration) · [Paper-example settings](examples/flamenco/README.md)

**Legacy SDS environments using xFormers.** The upstream project reported issues on A10G GPUs. The SD backend defaults to PyTorch attention on modern PyTorch. [SD guidance implementation](escher/guidance/sd.py)
