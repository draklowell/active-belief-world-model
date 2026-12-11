# Active Belief World Models for Computer-Use Agents (ABWM)

![CI](https://github.com/draklowell/active-belief-world-model/actions/workflows/lint.yml/badge.svg)
![license](https://img.shields.io/badge/license-MIT-blue.svg)

Research project on active belief world models for computer-use agents, evaluated on
[OSWorld](https://github.com/xlang-ai/OSWorld) and trained on
[AgentNet](https://huggingface.co/datasets/xlangai/AgentNet) trajectories.

## Repository structure

```
.
├── src/                  # agentnet.py, agents/, world_models/, belief/, and inference_server/ (GPU launcher)
├── scripts/              # benchmark, inference server, and AgentNet download scripts
├── app/                  # streamlit_app.py, placeholder for the results viewer
├── notebooks/            # research notebooks (see notebooks/README.md)
├── tests/                # pytest suite
├── config/               # agent and inference server configurations
├── data/                 # raw data NOT committed; data/README.md (data card) IS
├── results/              # experiment results
├── evaluation_examples/  # OSWorld task definitions
├── docs/                 # proposal, poster, slides, and supporting docs
├── docker/               # inference server container (see docker/inference-server/README.md)
└── .github/workflows/    # lint.yml and docker-inference-server.yml
```

## Quick start

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) 0.13.0 or newer,
then install the system dependencies for your OS before setting up the project.
These commands install build tools and image libraries for native dependency builds.

### Ubuntu

The following commands are for Ubuntu, which is also used by the CI workflow:

```bash
sudo apt-get update
sudo apt-get install --no-install-recommends -y \
  build-essential \
  pkg-config \
  libjpeg-dev \
  zlib1g-dev \
  libfreetype6-dev
```

### macOS

Use an Apple silicon Mac running macOS 14 or newer.

Install the Xcode Command Line Tools if needed, and wait for installation to finish:

```bash
xcode-select --install
```

Install [Homebrew](https://brew.sh/), then install the native build dependencies:

```bash
brew install pkg-config jpeg zlib freetype
```

### Project setup

After completing the Ubuntu or macOS prerequisites, run:

```bash
git clone git@github.com:draklowell/active-belief-world-model.git
cd active-belief-world-model
uv python install 3.14
uv sync --locked                    # creates .venv and installs runtime and dev dependencies
uv run pre-commit install            # installs the existing Git hooks
uv run streamlit run app/streamlit_app.py  # opens the demo at localhost:8501
```

> [!important]
> Python 3.14 is required by `.python-version` and `pyproject.toml`. After installing the system prerequisites, `make setup` installs Python, syncs dependencies, and installs the Git hooks. Do not substitute an older Python version if a dependency fails to install.
>
> The `Makefile` wraps project setup. Every other command in this README (the app, linting, tests) is run directly; see "Development" below.

### Dependency management

`pyproject.toml` is the source of truth for runtime dependencies and the `dev` dependency group. `uv.lock` records the resolved versions for reproducible installs; commit both files when dependencies change. `uv sync` includes development dependencies and installs the project in editable mode. Use `uv run` for commands in the project environment. PyTorch uses the CPU index on Linux and Windows and PyPI on macOS.

```bash
uv add <package>                     # add a runtime dependency
uv add --dev <package>               # add a development dependency
uv lock --check                      # check that the lock matches pyproject.toml
uv sync --locked                     # install without changing the lock (also used in CI)
```

The existing flake8, Black, isort, and pre-commit checks remain in use. After changing dependencies, rerun the tests and hooks.

Project tables use Polars. Streamlit still requires pandas as a transitive dependency; project code and notebooks do not import it.

## Development

```bash
uv run flake8 src/ scripts/ tests/ app/ && uv run black --check src/ scripts/ tests/ app/ && uv run isort --check src/ scripts/ tests/ app/  # what CI runs
uv run black src/ scripts/ tests/ app/ && uv run isort src/ scripts/ tests/ app/  # auto-fix formatting
uv run pytest                         # full test suite
uv run ty check                       # type-check src/, scripts/, tests/, and app/
uv run pre-commit run --all-files      # existing hooks
uv run jupyter lab notebooks/          # open notebooks with the project kernel
```

Pre-commit hooks (installed by `make setup`) catch most of this before you even open a PR — see `.pre-commit-config.yaml`.

The ty hook checks all first-party Python code on every commit using the project's uv environment. Run `uv sync --locked` after dependency changes; the hook uses `--locked --no-sync` so it does not install dependencies or update `uv.lock`. CI also runs `uv run ty check`.

GitHub Actions runs `lint` first, then the full pytest suite in a separate `tests`
job. The suite includes the experimental-design tests configured in `pyproject.toml`.
Tests run in CI and are not part of pre-commit hooks.

### Research notebooks

Use JupyterLab for research notebooks. Save them as `.ipynb` files in `notebooks/`
and use a Python 3.14 kernel with the dependencies from `pyproject.toml`.
See `notebooks/00_jupyter_example.ipynb` for an interactive example and
`notebooks/README.md` for notebook conventions.

Before rerunning a notebook, inspect its code and metadata for compute and environment
requirements. Prefer an existing configured remote kernel with the required environment
when available. Use a local kernel only for verified lightweight CPU notebooks, such as
the interactive example. Do not automatically rerun GPU, model training or fine-tuning,
or other expensive notebooks, locally or remotely; these runs require explicit user
authorization and suitable compute.

When execution is appropriate, restart the selected kernel and run all cells in order.
If suitable compute is unavailable, requirements are unclear, or execution is not
authorized, validate notebook schema and code syntax without executing cells. Preserve
saved outputs and report that execution was not run, the reason, and any potentially
stale outputs.

```bash
uv run jupyter lab notebooks/
```

> [!note] Why this matters: CI enforces it instead of "we agreed to"
> "The team agreed to run black before committing" survives about one deadline-week skip before someone's code silently stops matching. A red `lint` check in CI is unambiguous, and — importantly — **a red CI check blocks merging**: reviewing a PR you can't tell has passed its own tests is a bad use of a reviewer's time, so don't merge over red CI, fix it first.

## Running the comparison benchmark

The plain Qwen3-VL agent and the training-free CUWM agent run against the same inference
server. Set `INFERENCE_SERVER_API_KEY` in `.env`, then launch the VLM and the image editing
model on any GPU backend (see [the inference server README](src/inference_server/README.md)):

```bash
uv run python scripts/host_inference_server.py --backend modal   # or kaggle, colab, vastai
```

Copy the logged `OPENAI_BASE_URL` and `IMAGE_BASE_URL` into `.env`, with
`OPENAI_API_KEY` and `IMAGE_API_KEY` set to the server key, and run both agents on the same
tasks in a second shell:

```bash
uv run python scripts/benchmark.py \
  --agent-path agents.qwen3vl.Qwen3VLAgent \
  --agent-config config/agent-qwen3vl.toml \
  --tasks evaluation_examples/small.json --inference-backend modal \
  --experiment-name qwen3vl --experiment-tags agent=qwen3vl
uv run python scripts/benchmark.py \
  --agent-path agents.qwen3vl_cuwm.Qwen3VLCUWMAgent \
  --agent-config config/agent-qwen3vl-cuwm.toml \
  --tasks evaluation_examples/small.json --inference-backend modal \
  --experiment-name qwen3vl-cuwm --experiment-tags agent=qwen3vl-cuwm
```

`--inference-backend` names the launcher's backend, and `--inference-config` its TOML when it
is not `config/inference-server.toml`, so that the run records the GPU of each server and
estimates its GPU cost (see [Benchmark results](#benchmark-results)).

The CUWM agent with an [active belief state](src/belief/README.md) runs the same way with
`config/agent-qwen3vl-belief.toml` (raw models) or `config/agent-qwen3vl-belief-lora.toml`
(LoRA adapters, served with `--config config/inference-server-lora.toml`):

```bash
uv run python scripts/benchmark.py \
  --agent-path agents.qwen3vl_cuwm.Qwen3VLCUWMAgent \
  --agent-config config/agent-qwen3vl-belief.toml \
  --tasks evaluation_examples/small.json --inference-backend modal \
  --experiment-name qwen3vl-cuwm-belief --experiment-tags agent=qwen3vl-cuwm-belief
```

`small.json` holds 36 tasks across all ten domains. It and `test_nogdrive.json` (361 tasks,
for a full run) leave out the Google Drive and Google account tasks of `test_all.json`, which
need credentials that the repository does not provide.

Each CUWM step requests `num_options` image edits, so the CUWM run takes several times
longer. On Modal, raise `max_containers` in `config/inference-server.toml` together with
`--num-envs` to run tasks in parallel.

A task that raises an error, for example when an endpoint stays unavailable, is recorded as
failed and the worker continues with its next task. Model requests retry connection errors,
rate limits, and `5xx` responses such as Modal's `503` during a cold start for up to 20
minutes; rejected requests (`4xx`) fail at once. To rerun the failed and unstarted tasks of an
interrupted or partly failed run, repeat its command with `--resume`:

```bash
uv run python scripts/benchmark.py <same arguments> \
  --resume .artifacts/experiments/<experiment folder>
```

Resuming keeps tasks that finished without an error and requires the original agent, agent
configuration, settings, tags, task manifest, and inference deployment, so one experiment
never mixes runs. A rerun task starts a new span file, so its earlier attempt is not counted
in the model usage or GPU estimate.

## Benchmark results

`scripts/benchmark.py` writes each run to its own experiment folder under `--output-dir`,
which defaults to `BENCHMARK_OUTPUT_DIR` or `.artifacts/experiments`:

```
{output_dir}/{experiment}/
├── experiment.json        # name, creation time, tags, settings, agent configuration, tasks,
│                          # inference deployment
├── summary.json           # aggregate metrics, per-task results, model usage, GPU usage
├── images/{sha256}.png    # every distinct image, stored once
└── tasks/{task_id}/
    ├── task.json          # domain, status, timestamps, score and steps, or error traceback,
    │                      # model usage
    ├── spans.jsonl        # one finished span per line
    └── recording.mp4      # screen recording of the task
```

`summary.json` covers every task of the manifest. `average_score` is the mean over all of
them, with failed (`ERROR`) and never-run (`MISSING`) tasks scored 0, so a partial run is
never reported as a higher success rate. `average_steps` and `minimum_steps` cover completed
tasks, and `num_completed`, `num_failed`, and `num_missing` count the task statuses.

Each line of `spans.jsonl` holds `span_id`, `parent_id`, `name`, `span_type`, `status`,
`start_time`, `end_time`, an optional `error`, `attributes`, `inputs`, and `outputs`. The
spans of one task form a tree: `task`, `reset`, `step_N`, `predict`, `action_N`, and
`record_video`, with a `chat_completion` or `image_edit` span for every model request made
inside `predict`. Images in inputs and outputs are replaced by
`{"image": "images/{sha256}.png"}`, relative to the experiment folder, so a screenshot resent
in later requests is written only once. Belief runs add a `belief` span per step whose
outputs hold the belief b_t: the tracker `mode` with the belief's `step`, `claims`, and
`text`.

Every model request span, one per attempt including retries, records:

| Field              | Location                                                                            |
| ------------------ | ----------------------------------------------------------------------------------- |
| Role               | `attributes.role`: `policy`, `cuwm_text`, `cuwm_image`, or `belief`                 |
| Served model name  | `inputs.model`                                                                      |
| Wall-clock seconds | `end_time` minus `start_time`                                                       |
| Token usage        | `outputs.usage`: `prompt_tokens` and `completion_tokens`, or `null` if not reported |

Image responses name their token counts `input_tokens` and `output_tokens`; the aggregates
read both.

`model_usage` in `task.json` aggregates the task's spans and in `summary.json` every task's
spans: `requests`, `failed_requests`, `requests_with_usage`, `request_seconds`,
`prompt_tokens`, `completion_tokens`, and `total_tokens`, with the same counts per served model
in `by_model` and per role in `by_role`. Token totals cover only `requests_with_usage`.

With `--inference-backend`, `experiment.json` holds `inference`: the backend, server image,
optional `gpu_hourly_usd`, and per server its model, served name, request roles, serving
instance, and GPU. `summary.json` then adds `gpu_usage` with the busy seconds of each instance,
the union of its successful request intervals. With a configured `gpu_hourly_usd` it also
reports `estimated_cost_usd` per instance and in total. The estimate is a lower bound, labeled
`is_lower_bound`, because idle, cold-start, and scale-down time are not observed; the
[inference server README](src/inference_server/README.md#gpu-cost-estimate) explains the
basis. Without a rate, no dollar figure is reported.

## Reproducibility

Perfect reproducibility is not possible in this project. OSWorld tasks run in a virtual
machine with live applications, and even a controlled environment has small sources of
randomness such as timing, rendering, network access, and application state. Two runs of the
same task can therefore diverge even when every model input is identical.

We reduce the remaining variation where we control it:

- Diffusion models use fixed seeds, for example `seed = 2026` in `config/cuwm.toml`.
- VLMs run with deterministic decoding (`temperature = 0.0`) or a fixed seed, as set in
  `config/`.
- Dependency versions are pinned in `pyproject.toml` and `uv.lock`.

Seeded sampling is repeatable only within a fixed inference server runtime and hardware. Treat
a single run as one sample, and compare results over repeated runs rather than one number.

## License and citation

The repository mixes material under different licenses. The MIT license at the repository root
does not cover third party data or benchmark files, which keep their own terms.

| Component                                       | License                                                                      | Notes                                                                                                           |
| ----------------------------------------------- | ---------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| Code (this repo)                                | MIT, see [`LICENSE`](LICENSE)                                                | Free to reuse, including commercially                                                                           |
| `evaluation_examples/` (OSWorld 1.0 task files) | Apache 2.0, see [`evaluation_examples/LICENSE`](evaluation_examples/LICENSE) | Not MIT. Keep the license file and attribute [OSWorld](https://github.com/xlang-ai/OSWorld) when redistributing |
| AgentNet data (downloaded, not committed)       | MIT per the dataset card, see [`data/README.md`](data/README.md)             | Dataset terms apply independently of this repo's code license. Cite the AgentNet paper                          |

Both the Apache 2.0 and MIT licenses permit commercial reuse with attribution, so the two are
compatible in one repository. They apply per component and are not merged into one license.

Citing this project: see [`CITATION.cff`](CITATION.cff) (GitHub renders a "Cite this repository"
button from it). Citing the underlying data: see [`data/README.md`](data/README.md).
