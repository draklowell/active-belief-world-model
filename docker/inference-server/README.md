# Inference server container

This image serves the two CUWM inference endpoints from one container:

| Server    | Command                               | Default model                    | Port   | API                                  |
| --------- | ------------------------------------- | -------------------------------- | ------ | ------------------------------------ |
| VLM       | `vllm serve <VLM_MODEL>`              | `Qwen/Qwen3-VL-2B-Instruct`      | `8000` | OpenAI Chat Completions              |
| Diffusion | `vllm serve <DIFFUSION_MODEL> --omni` | `microsoft/Mage-Flow-Edit-Turbo` | `8001` | OpenAI Image Edits (`/images/edits`) |

It is based on the official `vllm/vllm-omni` image, pinned through the
`VLLM_OMNI_IMAGE` build argument to the version used by
`src/kernels/inference-server/core.template.py`. The entrypoint starts the VLM
first and waits for its `/health` endpoint before loading the diffusion model,
because vLLM sizes its KV cache from the GPU memory that is free at startup. If
either server exits, the entrypoint stops the other and exits with the same code.

## Configuration

Every setting is an environment variable. The entrypoint applies the defaults
below, so they also hold when the script is started outside the Docker entrypoint.

| Variable                         | Default                          | Purpose                                                              |
| -------------------------------- | -------------------------------- | -------------------------------------------------------------------- |
| `HF_TOKEN`                       | unset                            | Hugging Face token for gated or private models                       |
| `HOST`                           | `0.0.0.0`                        | Bind address of both servers                                         |
| `API_KEY`                        | unset                            | Bearer key required by both servers when set                         |
| `VLM_MODEL`                      | `Qwen/Qwen3-VL-2B-Instruct`      | Hugging Face identifier of the VLM                                   |
| `VLM_SERVED_MODEL_NAME`          | `qwen3-vl`                       | Model name clients send to the VLM                                   |
| `VLM_PORT`                       | `8000`                           | VLM port                                                             |
| `VLM_MAX_MODEL_LEN`              | `60000`                          | VLM context length in tokens                                         |
| `VLM_TENSOR_PARALLEL_SIZE`       | `1`                              | GPUs used by the VLM                                                 |
| `VLM_GPU_MEMORY_UTILIZATION`     | `0.45`                           | Fraction of GPU memory reserved by the VLM                           |
| `VLM_ENFORCE_EAGER`              | `true`                           | Pass `--enforce-eager` to the VLM                                    |
| `VLM_CUDA_VISIBLE_DEVICES`       | unset                            | GPU indices visible to the VLM                                       |
| `VLM_EXTRA_ARGS`                 | empty                            | Additional `vllm serve` arguments for the VLM                        |
| `DIFFUSION_MODEL`                | `microsoft/Mage-Flow-Edit-Turbo` | Hugging Face identifier of the image editing model                   |
| `DIFFUSION_SERVED_MODEL_NAME`    | unset (the model identifier)     | Model name clients send to the diffusion server                      |
| `DIFFUSION_PORT`                 | `8001`                           | Diffusion server port                                                |
| `DIFFUSION_NUM_GPUS`             | `1`                              | GPUs used by the diffusion model                                     |
| `DIFFUSION_CUDA_VISIBLE_DEVICES` | unset                            | GPU indices visible to the diffusion server                          |
| `DIFFUSION_EXTRA_ARGS`           | empty                            | Additional `vllm serve --omni` arguments, such as `--vae-use-tiling` |

Both servers share all GPUs by default. On a single GPU, lower
`VLM_GPU_MEMORY_UTILIZATION` until the diffusion model fits next to the VLM, or
add `--enable-cpu-offload` to `DIFFUSION_EXTRA_ARGS`. On several GPUs, assign
disjoint devices, for example `VLM_CUDA_VISIBLE_DEVICES=0`,
`DIFFUSION_CUDA_VISIBLE_DEVICES=1`, and `VLM_GPU_MEMORY_UTILIZATION=0.9`. Extra
arguments are split on whitespace and do not support quoted values.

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
vLLM-Omni release.

## Published image

The [inference server workflow](../../.github/workflows/docker-inference-server.yml)
builds `linux/amd64` images and publishes them to the GitHub Container Registry as
`ghcr.io/draklowell/active-belief-world-model/inference-server`. Pushes to `main`
that touch this directory publish `latest`, `main`, and `sha-<commit>` tags. Version
tags `v*` publish the matching semantic version. Pull requests build without
publishing, and the workflow can also be started manually. Make the package public
in the repository package settings, or give Vast.ai registry credentials, before
launching it there.

## Vast.ai template

Create a template with these settings:

1. Image path: `ghcr.io/draklowell/active-belief-world-model/inference-server:latest`.
2. Launch mode: Entrypoint (the Docker `ENTRYPOINT` runs as the main process).
3. Docker options: `-p 8000:8000 -p 8001:8001`.
4. Environment variables: `HF_TOKEN`, `API_KEY`, and any model or GPU settings from
   the table above. Store secrets as account level environment variables instead
   of template values when the template is shared.
5. Disk: enough for the image (about 12 GB) and both models' weights.

In SSH or Jupyter launch mode, Vast.ai replaces the entrypoint. Start the servers
from the on-start script instead:

```bash
/opt/inference-server/entrypoint.sh > /var/log/inference-server.log 2>&1 &
```

Vast.ai maps each exposed port to a random external port shown on the instance
card. Point the CUWM clients at the mapped ports:

```bash
OPENAI_BASE_URL=http://<instance ip>:<external port for 8000>/v1
OPENAI_API_KEY=<API_KEY>
IMAGE_BASE_URL=http://<instance ip>:<external port for 8001>/v1
IMAGE_API_KEY=<API_KEY>
```

Use `config/cuwm-vllm-omni.toml`, whose `vllm_omni_image` backend sends vLLM-Omni
sampling fields. The `stable_diffusion_image` backend targets stable-diffusion.cpp
and is not compatible with this server.

## Unverified assumptions

The image build is checked in CI, but GPU serving has not been validated here.
In particular, it is unverified that vLLM-Omni supports
`microsoft/Mage-Flow-Edit-Turbo`, and that its diffusion server accepts
`--served-model-name` and `--api-key`, which are passed only when
`DIFFUSION_SERVED_MODEL_NAME` and `API_KEY` are set. If the model is unsupported,
set `DIFFUSION_MODEL` to a supported image editing model such as
`Qwen/Qwen-Image-Edit-2511`, and update the `image_model.model` value in the CUWM
configuration to match.
