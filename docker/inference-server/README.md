# Inference server container

This image serves the two CUWM inference endpoints from one container:

| Server    | Command                               | Default model                       | Port   | API                                  |
| --------- | ------------------------------------- | ----------------------------------- | ------ | ------------------------------------ |
| VLM       | `vllm serve <VLM_MODEL>`              | `Qwen/Qwen3-VL-8B-Instruct`         | `8000` | OpenAI Chat Completions              |
| Diffusion | `vllm serve <DIFFUSION_MODEL> --omni` | `black-forest-labs/FLUX.2-klein-4B` | `8001` | OpenAI Image Edits (`/images/edits`) |

It is based on the official `vllm/vllm-omni` image, pinned through the
`VLLM_OMNI_IMAGE` build argument to the `image` of `config/inference-server.toml`. Its
entrypoint, [`serve.py`](serve.py), is the server runtime of every backend: the
[inference server launcher](../../src/inference_server/README.md) runs it in this image on
Vast.ai, in Modal containers built from the same base image, and in Kaggle and Colab kernels.
It starts the VLM first and waits for its `/health` endpoint before loading the diffusion
model, because vLLM sizes its KV cache from the GPU memory that is free at startup. If
either server exits, `serve.py` stops the other and exits with the same code.

## Configuration

Every setting is an environment variable. Unset variables take the defaults below, so
they also hold when `serve.py` is started outside the container. The launcher derives
these variables from `config/inference-server.toml`.

| Variable                         | Default                             | Purpose                                                  |
| -------------------------------- | ----------------------------------- | -------------------------------------------------------- |
| `MODELS`                         | `vlm,diffusion`                     | Models to serve: `vlm`, `diffusion`, or both             |
| `HF_TOKEN`                       | unset                               | Hugging Face token for gated or private models           |
| `HOST`                           | `0.0.0.0`                           | Bind address of both servers                             |
| `API_KEY`                        | unset                               | Bearer key required by both servers when set             |
| `VLM_MODEL`                      | `Qwen/Qwen3-VL-8B-Instruct`         | Hugging Face identifier of the VLM                       |
| `VLM_SERVED_MODEL_NAME`          | `qwen3-vl`                          | Model name clients send to the VLM                       |
| `VLM_PORT`                       | `8000`                              | VLM port                                                 |
| `VLM_MAX_MODEL_LEN`              | `60000`                             | VLM context length in tokens                             |
| `VLM_TENSOR_PARALLEL_SIZE`       | automatic                           | GPUs used by the VLM                                     |
| `VLM_GPU_MEMORY_UTILIZATION`     | automatic                           | Fraction of GPU memory reserved by the VLM               |
| `VLM_ENFORCE_EAGER`              | `true`                              | Pass `--enforce-eager` to the VLM                        |
| `VLM_CUDA_VISIBLE_DEVICES`       | automatic                           | GPU indices visible to the VLM                           |
| `VLM_LORA_MODULES`               | empty                               | Space-separated `name=path` LoRA adapters served by name |
| `VLM_MAX_LORA_RANK`              | `16`                                | Highest adapter rank, used when adapters are set         |
| `VLM_EXTRA_ARGS`                 | empty                               | Additional `vllm serve` arguments for the VLM            |
| `DIFFUSION_MODEL`                | `black-forest-labs/FLUX.2-klein-4B` | Hugging Face identifier of the image editing model       |
| `DIFFUSION_SERVED_MODEL_NAME`    | `flux2-klein`                       | Model name clients send; empty uses the model identifier |
| `DIFFUSION_PORT`                 | `8001`                              | Diffusion server port                                    |
| `DIFFUSION_NUM_GPUS`             | `1`                                 | GPUs used by the diffusion model                         |
| `DIFFUSION_CUDA_VISIBLE_DEVICES` | automatic                           | GPU indices visible to the diffusion server              |
| `DIFFUSION_EXTRA_ARGS`           | empty                               | Additional `vllm serve --omni` arguments                 |

Extra arguments are split with shell quoting rules, for example
`DIFFUSION_EXTRA_ARGS="--enable-cpu-offload --vae-use-tiling"`.

`VLM_LORA_MODULES="qwen3-vl-cuwm=org/adapter"` adds `--enable-lora`, `--max-lora-rank`, and
`--lora-modules`, so the VLM serves each adapter under its name next to the base model, and
clients request it as the `model`. A path that is neither absolute nor local is downloaded by
vLLM as a Hugging Face repository. The diffusion server needs no flag for LoRA: clients name
the adapter in each image edit request.

The automatic values depend on the number of GPUs that `nvidia-smi` lists. Both models on
one GPU share it, with the VLM reserving 45% of its memory. Both models on two or more GPUs
get GPU 0 (VLM, 90%) and GPU 1 (diffusion). The VLM alone uses tensor parallelism over the
largest power of two GPUs available, reserving 90% of each. Set the variables explicitly
to override this layout.

Mount a volume at `/root/.cache/huggingface` to reuse downloaded weights between
runs.

## Local usage

```bash
docker build -t abwm-inference-server docker/inference-server
docker run --rm --gpus all --ipc=host \
  -p 8000:8000 -p 8001:8001 \
  -e HF_TOKEN -e API_KEY=sk-local \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  abwm-inference-server
```

Use `--build-arg VLLM_OMNI_IMAGE=vllm/vllm-omni:<tag>` to build on another
vLLM-Omni release, and update `image` in `config/inference-server.toml` to match.

## Published image

The [inference server workflow](../../.github/workflows/docker-inference-server.yml)
builds `linux/amd64` images and publishes them to the GitHub Container Registry as
`ghcr.io/draklowell/active-belief-world-model/inference-server`. Pushes to `main`
that touch this directory publish `latest`, `main`, and `sha-<commit>` tags. Version
tags `v*` publish the matching semantic version. Pull requests build without
publishing. Starting the workflow manually on a branch publishes a tag named after the
branch. Make the package public in the repository package settings, or give Vast.ai
registry credentials, before launching it there.

## Vast.ai

`uv run python scripts/host_inference_server.py --backend vastai` rents an instance with
this image and passes the configuration as environment variables. See the
[launcher README](../../src/inference_server/README.md#backend-notes). To create an
instance by hand instead, use the image path above in Entrypoint launch mode with
`-p 8000:8000 -p 8001:8001` and the variables above. In SSH or Jupyter launch mode,
Vast.ai replaces the entrypoint; start the servers from the on-start script:

```bash
python3 /opt/inference-server/serve.py > /var/log/inference-server.log 2>&1 &
```

Use `config/cuwm-vllm-omni.toml` for the CUWM clients. Its `vllm_omni_image` backend sends
vLLM-Omni sampling fields. The `stable_diffusion_image` backend targets stable-diffusion.cpp
and is not compatible with this server.
