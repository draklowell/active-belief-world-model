# Inference server

The benchmark agents need two OpenAI-compatible endpoints: a VLM for the policy and the
CUWM textual stage, and an image editing model for the CUWM visual stage. This package
launches both on Kaggle, Colab, Vast.ai, or Modal from one configuration and one server
runtime.

| Model       | Default                             | Port   | API                                  | Client variable   |
| ----------- | ----------------------------------- | ------ | ------------------------------------ | ----------------- |
| `vlm`       | `Qwen/Qwen3-VL-8B-Instruct`         | `8000` | OpenAI Chat Completions              | `OPENAI_BASE_URL` |
| `diffusion` | `black-forest-labs/FLUX.2-klein-4B` | `8001` | OpenAI Image Edits (`/images/edits`) | `IMAGE_BASE_URL`  |

Every backend runs the same runtime,
[`docker/inference-server/serve.py`](../../docker/inference-server/serve.py), which starts
`vllm serve` for the VLM and `vllm serve --omni` for the diffusion model:

| Backend  | Where `serve.py` runs                                                               | Client access                     |
| -------- | ----------------------------------------------------------------------------------- | --------------------------------- |
| `kaggle` | Script kernel that installs `vllm` and `vllm-omni` with pip                         | Tailscale, `http://<host>:<port>` |
| `colab`  | `colab run` session that installs `vllm` and `vllm-omni` with pip                   | Tailscale, `http://<host>:<port>` |
| `vastai` | Entrypoint of the [inference server image](../../docker/inference-server/README.md) | Public IP and mapped ports        |
| `modal`  | One Modal Server per model, each on its own GPU, from the same base image           | HTTPS URLs from Modal             |

## Launch

```bash
uv run python scripts/host_inference_server.py --backend modal
uv run python scripts/host_inference_server.py --backend vastai --gpu RTX_4090 --num-gpus 2
uv run python scripts/host_inference_server.py --backend colab --gpu gpu/l4
uv run python scripts/host_inference_server.py --backend kaggle
```

The launcher logs the client variables and the health of each server every
`--poll-interval` seconds (30 by default), and releases the GPUs on Ctrl-C: it deletes the
Kaggle kernel, stops the Colab session, destroys the Vast.ai instance, or stops the
ephemeral Modal app. Copy the logged values into `.env` or the shell before starting the
benchmark:

```bash
OPENAI_BASE_URL=<logged OPENAI_BASE_URL>
OPENAI_API_KEY=<INFERENCE_SERVER_API_KEY>
IMAGE_BASE_URL=<logged IMAGE_BASE_URL>
IMAGE_API_KEY=<INFERENCE_SERVER_API_KEY>
```

| Option            | Default                        | Purpose                                                           |
| ----------------- | ------------------------------ | ----------------------------------------------------------------- |
| `--backend`       | required                       | `kaggle`, `colab`, `vastai`, or `modal`                           |
| `--config`        | `config/inference-server.toml` | Inference server configuration                                    |
| `--gpu`           | the backend table              | GPU in the backend's own naming, see [GPUs](#gpus)                |
| `--num-gpus`      | `vastai.num_gpus`              | Vast.ai GPU count                                                 |
| `--models`        | the backend table's `models`   | `vlm`, `diffusion`, or both                                       |
| `--session`       | `inference-server`             | Kaggle kernel slug, Colab session name, or Vast.ai instance label |
| `--deploy`        | off                            | Deploy a persistent Modal app instead of an ephemeral one         |
| `--poll-interval` | `30`                           | Seconds between status and health checks                          |

The plain Qwen3-VL agent needs only `vlm`. The CUWM agent needs both models.

## Secrets

The launcher reads secrets with `decouple` from the environment or `.env` and passes them
to the servers. They are never written to the configuration.

| Variable                   | Purpose                                                                  |
| -------------------------- | ------------------------------------------------------------------------ |
| `INFERENCE_SERVER_API_KEY` | Bearer key required by both servers; required for Vast.ai's public ports |
| `HF_TOKEN`                 | Hugging Face token for gated or private models                           |
| `TAILSCALE_AUTH_KEY`       | Tailscale auth key with which Kaggle and Colab kernels join the tailnet  |

## Configuration

`config/inference-server.toml` requires a root `image`, the model tables `[vlm]` and
`[diffusion]`, and one table per backend.

`image` is the vLLM-Omni release used everywhere. Modal builds on it, Kaggle and Colab
install the `vllm` and `vllm-omni` versions of its tag, and a test checks that it matches the
`VLLM_OMNI_IMAGE` build argument of the Docker image.

Each option of a model table becomes a `serve.py` environment variable with the table's
prefix: `vlm.max_model_len` becomes `VLM_MAX_MODEL_LEN` and `diffusion.extra_args`
becomes `DIFFUSION_EXTRA_ARGS`. The
[container README](../../docker/inference-server/README.md#configuration) lists every
variable and its default. Both tables require `model`. Omit `gpu_memory_utilization`,
`tensor_parallel_size`, and the device options to use the automatic [GPU layout](#gpu-layout).
`extra_args` lists additional `vllm serve` arguments, such as `["--enable-cpu-offload"]`.

`vlm.lora_modules` lists `name=path` LoRA adapters that the VLM serves by name next to the
base model, with `vlm.max_lora_rank` (default 16) as the highest adapter rank. Launch with
`--config config/inference-server-lora.toml` to serve the CUWM text adapter as
`qwen3-vl-cuwm` for `config/agent-qwen3vl-belief-lora.toml`; its adapter path is a
placeholder until an adapter for Qwen3-VL-8B is trained. The diffusion server needs no LoRA
option, because the image client names its adapter in each request. Vast.ai splits
environment values on whitespace, so it accepts only one LoRA module. The
[belief README](../belief/README.md#raw-models-and-lora-adapters) describes both setups.

| Table      | Key                | Default                                                                | Purpose                                             |
| ---------- | ------------------ | ---------------------------------------------------------------------- | --------------------------------------------------- |
| `[kaggle]` | `accelerator`      | `NvidiaTeslaT4`                                                        | Kaggle machine shape (two T4 GPUs)                  |
|            | `hostname`         | `inference-server`                                                     | Tailscale hostname                                  |
|            | `models`           | `["vlm"]`                                                              | T4 GPUs lack bfloat16 and the memory for FLUX.2     |
| `[colab]`  | `accelerator`      | `gpu/h100`                                                             | `colab run` accelerator                             |
|            | `hostname`         | `inference-server`                                                     | Tailscale hostname                                  |
|            | `models`           | `["vlm", "diffusion"]`                                                 | Served models                                       |
| `[vastai]` | `image`            | `ghcr.io/draklowell/active-belief-world-model/inference-server:latest` | Inference server image                              |
|            | `gpu`              | `RTX_PRO_6000_WS`                                                      | Vast.ai `gpu_name`                                  |
|            | `num_gpus`         | `1`                                                                    | GPUs per instance                                   |
|            | `disk`             | `100`                                                                  | Disk in GB for the image and weights                |
|            | `min_cuda_version` | `13.0`                                                                 | Lowest host CUDA version, as required by the image  |
|            | `models`           | `["vlm", "diffusion"]`                                                 | Served models                                       |
| `[modal]`  | `app_name`         | `abwm-inference-server`                                                | Modal App name, part of both server URLs            |
|            | `vlm_gpu`          | `L40S`                                                                 | GPU of the VLM server                               |
|            | `diffusion_gpu`    | `L40S`                                                                 | GPU of the diffusion server                         |
|            | `scaledown_window` | `900`                                                                  | Idle seconds before a container scales down         |
|            | `startup_timeout`  | `1200`                                                                 | Seconds allowed for a container to start            |
|            | `max_containers`   | `1`                                                                    | Containers per server; raise for parallel runs      |
|            | `models`           | `["vlm", "diffusion"]`                                                 | Servers reported and kept warm by the launcher      |
| any        | `gpu_hourly_usd`   | omitted                                                                | USD per hour of one serving instance, for estimates |

### GPU cost estimate

`gpu_hourly_usd` is optional in every backend table and holds no secret. It is the price of
one serving instance per hour: one Modal container per server, or the one Kaggle, Colab, or
Vast.ai machine that serves every model (Vast.ai's `dph_total`). With `--inference-backend`,
`scripts/benchmark.py` records the backend, each server's GPU, and the rate in
`experiment.json`, and `summary.json` then reports `gpu_usage` with an `estimated_cost_usd`.
Without a rate, the summary reports GPU busy time and no dollar figure.

The estimate is a lower bound, computed from the experiment's own model request spans: the
busy time of an instance is the union of its successful request intervals, so concurrent
requests from parallel environments count once. Server uptime is not used, because the
launcher does not observe it: Modal starts containers on demand and scales them down after
`scaledown_window` inside Modal, and the launcher usually runs on another machine than the
benchmark. Idle, cold-start, and scale-down time are therefore not counted. The launcher's
`--gpu` override is not seen; set the GPU in the TOML to keep the recorded GPU exact.

### GPUs

GPU names are passed through in each backend's own vocabulary, and the backend rejects names
it does not offer:

| Backend  | Examples                                       | Reference                                                                      |
| -------- | ---------------------------------------------- | ------------------------------------------------------------------------------ |
| `kaggle` | `NvidiaTeslaT4`, `NvidiaTeslaP100`             | Kaggle `machine_shape` values                                                  |
| `colab`  | `gpu/t4`, `gpu/l4`, `gpu/a100`, `gpu/h100`     | `colab run --help`                                                             |
| `vastai` | `RTX_4090`, `RTX_A6000`, `L40S`, `H100_SXM`    | `vastai search offers 'gpu_name=...'`                                          |
| `modal`  | `T4`, `L4`, `A10`, `L40S`, `A100-80GB`, `H100` | [Modal GPU types](https://modal.com/docs/guide/gpu); `--gpu` sets both servers |

The Qwen3-VL-8B weights use about 17.5 GB and its KV cache about 8.8 GB at the default
`max_model_len` of 60,000 tokens, so the VLM alone needs a GPU with more than 24 GB.
FLUX.2-klein-4B uses about 16 GB, so serving both on one GPU needs about 80 GB, and the VLM
reserves only 45% of a shared GPU. Otherwise use two GPUs, or lower `max_model_len`. The
defaults follow from this: an H100 on Colab, a 96 GB RTX PRO 6000 on Vast.ai, and an L40S
for the Modal VLM server.

### GPU layout

`serve.py` counts the visible GPUs with `nvidia-smi` and chooses defaults for options that
are not set explicitly:

| Models    | GPUs | Layout                                                              |
| --------- | ---- | ------------------------------------------------------------------- |
| both      | 1    | Shared; the VLM reserves 45% of memory, the rest is left to FLUX.2  |
| both      | ≥ 2  | VLM on GPU 0 (90% of its memory), diffusion on GPU 1                |
| VLM only  | n    | Tensor parallelism over the largest power of two ≤ n GPUs, 90% each |
| diffusion | any  | One GPU                                                             |

The VLM starts first and must pass its health check before the diffusion model loads,
because vLLM sizes its KV cache from the GPU memory that is free at startup.

## Backend notes

**Kaggle and Colab.** The launcher generates `src/kernels/inference-server/core.py` from
`core.template.py` by embedding the settings, the secrets, and `serve.py`. The generated
files are ignored by Git because they contain secrets. The kernel joins the tailnet with
userspace networking, so the client machine must be on the same tailnet.

**Vast.ai.** The launcher rents the cheapest offer matching the GPU, count, disk, and CUDA
requirements, starts the image in entrypoint mode with the server variables and port
mappings, and logs the public URLs once the instance runs. Vast.ai splits `--env` on
whitespace, so values with spaces, such as `extra_args` with more than one element, are
rejected. The `latest` image is published from `main`; run the
[image workflow](../../.github/workflows/docker-inference-server.yml) manually to publish a
branch image, and set `vastai.image` to its tag.

**Modal.** [`modal_app.py`](modal_app.py) defines one
[Modal Server](https://modal.com/docs/guide/servers) per model, because a Modal Server exposes
one port. Each runs `serve.py` with `MODELS` set to its model on its own GPU, has a stable
URL, and scales to zero after `scaledown_window` seconds without requests. The secrets are
sent as an ephemeral Modal Secret, so no `modal secret create` step is needed. Model
weights are cached in the `huggingface-cache` Volume and vLLM compilation artifacts in the
`vllm-cache` Volume. Modal fixes a Server's GPU when the app is imported, so the launcher
passes `--config` and `--gpu` through `INFERENCE_SERVER_CONFIG` and `INFERENCE_SERVER_GPU`.
While a server has no running container, Modal answers `503` and starts one; the launcher's
health checks start both servers and keep them warm.

## Validation status

A Modal smoke test on 2026-12-07 ran the launcher with the configuration that was then the
default (Qwen3-VL-2B on an `L4`, FLUX.2-klein-4B on an `L40S`):

- With cached image layers, both containers were scheduled within 35 seconds. The VLM loaded
  4.24 GiB of weights, kept a KV cache of 125,552 tokens, and was healthy 2 minutes 45
  seconds after its container started. FLUX.2-klein loaded 14.88 GiB in 8 seconds.
- Both servers answered `401` without the API key and `200` with it, so vLLM-Omni accepts
  `--api-key`.
- `scripts/run_cuwm.py` with `config/cuwm-vllm-omni.toml` and the agent's `cuwm-qwen3vl`
  prompts produced a transition and an edited screenshot in 11.5 seconds at 1280x720 and
  15.6 seconds at 1920x1080. The image edit took about 3 seconds and kept the input size.
- Interrupting the launcher stopped the ephemeral app and its containers.

Two observations affect the benchmark. First, the greedy transition request of
Qwen3-VL-2B repeated itself until `max_tokens` in 10 of 10 trials on a 1920x1080 test
screenshot, which makes CUWM raise a truncation error and fail the task. A presence,
frequency, or repetition penalty ended the loop in one trial each. The shipped CUWM
configurations now set `repetition_penalty = 1.05` and `max_tokens = 1024` for the textual
stage, and the agent drops a candidate whose transition is still truncated. Second, FLUX.2-klein preserved the layout of the test screenshot
but garbled small text.

Kaggle, Colab, and Vast.ai launches are covered by unit tests of the generated kernel,
commands, and parsing only, and have not been run live with this runtime.
