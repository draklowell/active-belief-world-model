# transition_eval

Offline evaluation E1 of the roadmap: does conditioning the textual world model π_θ on a belief
b_t improve its predicted next-state description, compared with no history and with raw
history? Every condition sees the same transitions, the same π_θ and the same decoding, and an
LLM judge scores whether each prediction's main change matches the teacher label's main change.
The labels are noisy (main change right in 96% of 48 audited items), so E1 measures agreement
with a noisy reference, not correctness.

## Conditions

| ID  | Name          | π_θ context                                                                 |
| --- | ------------- | --------------------------------------------------------------------------- |
| C0  | `no_history`  | Current screenshot and action, the agent's textual request without a belief |
| C1  | `raw_history` | C0 preceded by the last `history_steps` screenshots and executed actions    |
| C2  | `freeform`    | C0 with b_t from the `freeform` tracker                                     |
| C3  | `structured`  | C0 with b_t from the `structured` tracker                                   |
| C4  | `evu`         | C0 with b_t from the `evu` tracker                                          |

The tracker is replayed teacher-forced over the true AgentNet frames and actions before each
step, in the online agent's order: initialize from the first screenshot and the AgentNet task
instruction, then, before each executed action, predict its outcome with π_θ conditioned on
the current belief (`evu` only), and update with the executed action, that prediction and the
next screenshot. Actions outside the agent's action space (AgentNet drags and triple clicks)
are passed as `{"code": "<AgentNet code>"}`. Every b_t is cached with its inputs and raw
responses, so later experiments (E3, T2 training data) can reuse it.

## Data

Items come from `select_textual_split` with `config/training/textual.toml`, the selection of
the textual training pipeline. Prepare the data once:

```bash
uv run python scripts/download_agentnet.py --subsets ubuntu \
  --revision d76ee50a63fad81cfdbe576416757d7c2091ed50
uv run python scripts/stage_transition_frames.py list
uv run python scripts/download_agentnet_images.py \
  --transitions data/interim/transition_eval/frames.parquet \
  --manifest data/interim/transition_eval/images_manifest.csv
uv run python scripts/stage_transition_frames.py materialize
uv run python scripts/prepare_transitions.py --config config/training/cuwm_export_text.toml
```

The label files `image/{validation,test}.jsonl` and `text/{validation,test}.jsonl` of the CUWM
Drive export go into `data/raw/cuwm_updated/`, with empty `train.jsonl` files when only the
evaluation splits are needed. The `materialize` stage processes AgentNet frames with the
agent's `process_image`, which reproduces the export's 1920x1088 textual frames exactly, and
writes 1360x768 image-edit frames used only to validate the manifest.

## Running

```bash
uv run python scripts/evaluate_transition_quality.py count --split test
uv run python scripts/evaluate_transition_quality.py beliefs --split test
uv run python scripts/evaluate_transition_quality.py predict --split test
uv run python scripts/evaluate_transition_quality.py judge --split test
uv run python scripts/analyze_transition_quality.py --split test
```

`--limit N` evaluates the first N items in the seeded order of `order_deterministically`, for a
pilot on `validation`. Outputs go to `<output_dir>/<split>` or `<output_dir>/<split>-<N>`:
`beliefs.jsonl`, `predictions.jsonl`, `judgments.jsonl` and `analysis/` with `per_item.csv`,
`summary.json` and `paired_differences.html`. Each model stage appends one flushed record per
request and skips what is already recorded, so a rerun resumes it.

A failed or truncated prediction is not judged and scores 0. A judge response without a valid
score also scores 0 and is flagged. The controls judge each label against itself and against
the label of another trajectory of the same AgentNet domain.

## Configuration

`config/transition-quality.toml` holds root options and one table per served model:
`[policy_model]` (π_θ), `[belief_model]` (the tracker) and `[judge_model]`.

| Key                   | Default                                      | Meaning                                                      |
| --------------------- | -------------------------------------------- | ------------------------------------------------------------ |
| `textual_config`      | `config/training/textual.toml`               | Textual training configuration whose selection is reused     |
| `trajectories`        | `data/raw/agentnet/agentnet_ubuntu_5k.jsonl` | AgentNet trajectories                                        |
| `output_dir`          | `.artifacts/transition-quality`              | Root of the stage outputs                                    |
| `seed`                | `2026`                                       | Request seed, item order, control pairing and bootstrap      |
| `history_steps`       | `4`                                          | Earlier steps shown in C1, the agent's `history_n`           |
| `concurrency`         | `32`                                         | Requests in flight per endpoint, and belief chains in flight |
| `bootstrap_resamples` | `10000`                                      | Trajectory-clustered bootstrap resamples                     |
| `late_step_threshold` | `3`                                          | Smallest step index of the late-step subgroup                |

Each model table takes `model`, `max_tokens`, `temperature` (default 0), optional
`repetition_penalty` and `chat_template_kwargs`, `base_url_env` and `api_key_env` (default
`OPENAI_BASE_URL` and `OPENAI_API_KEY`), and `timeout` in seconds. The endpoint URL and key are
read through decouple from the named variables. The shipped π_θ table copies the online CUWM
text settings of `config/cuwm-vllm-omni.toml`; the tracker table copies `config/belief.toml`.

## Statistics

`scripts/analyze_transition_quality.py` reports, for every condition, the mean score with a 95%
percentile bootstrap interval clustered by trajectory, on all items and on steps with index at
least `late_step_threshold`. Each belief condition is compared with C0 and C1 by a clustered
paired bootstrap of the score differences and an exact two-sided sign test on discordant items.
It also reports judge and prediction failures, truncations, mean prompt and output tokens, the
prompt tokens b_t adds over C0, and the tracker's parse failures and belief lengths per mode.

## E1-SFT: the trained adapters on E1's steps

E1-SFT reruns the `predict` and `judge` stages with the LoRA adapters T1 (no b_t in training) and
T2 (b_t in 50% of the training samples) in place of the base π_θ, on the same 339 test steps and
E1's cached beliefs, so every result pairs with E1 item by item. No tracker is called. One
Colab A100 80GB session runs it, with the servers on localhost; `notebooks/07_e1_sft_colab.ipynb`
drives it. Its `full` mode runs the checks, the predictions, the judge and the analysis in one
run of all cells, writes the results archive to Drive and then releases the runtime; the
separate modes remain for diagnosis.

| Arm run directory | Adapter | Belief cache                                               | Reported cells                 |
| ----------------- | ------- | ---------------------------------------------------------- | ------------------------------ |
| `t1`              | `t1`    | E1's, 2,048 tokens                                         | A1: T1 with C0                 |
| `t2`              | `t2`    | E1's, 2,048 tokens                                         | A2: T2 with C0, A3: C3, A4: C4 |
| `t2-4096`         | `t2`    | E1's freeform and evu, structured replayed at 4,096 tokens | A5: C3                         |

Each arm executes all five conditions, because the conditions are fixed in the code and the
analysis needs all of them (1,695 predictions per arm). C1 and C2 are by-products and are not
reported. A5 is not paired with E1: 71% of its structured beliefs differ from E1's, so it is
compared with A3 descriptively. The arm configurations `config/transition-quality-sft-t1.toml`,
`-t2.toml` and `-t2-4096.toml` equal `config/transition-quality.toml` except for
`[policy_model].model` (`t1` or `t2`) and `output_dir`; endpoint URLs and keys are read through
decouple from `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `JUDGE_BASE_URL` and `JUDGE_API_KEY`. The
`[belief_model]` table is required by the schema and unused.

### Inputs archive

`scripts/pack_sft_inputs.py build` packs everything the predict, judge and analyze stages read
into one tar with a SHA-256 manifest `bundle.json`: the dataset manifest, the AgentNet lines of
the 192 evaluated trajectories (unchanged bytes), the processed screenshots the requests read, E1's
`beliefs.jsonl`, `predictions.jsonl`, `judgments.jsonl` and `analysis/summary.json`, and the
4,096-token structured belief cache. Before writing, it builds the messages of every condition of
every item against both belief caches, so a missing frame, trajectory or belief stops the build.
`stage` verifies the archive checksum and every file, extracts into a checkout and rebuilds all
requests from the extracted files; the counts must equal the manifest's.

```bash
uv run python scripts/pack_sft_inputs.py build --root <checkout with data and E1 run> \
  --structured-beliefs <t2-beliefs/beliefs/test/beliefs.jsonl> --output <dir>/e1-sft-inputs.tar
uv run python scripts/pack_sft_inputs.py stage --archive <dir>/e1-sft-inputs.tar \
  --archive-sha256 <digest> --destination <checkout>
```

### Run

```bash
uv run python scripts/prepare_sft_runs.py prepare          # beliefs and 678 control judgments
uv run python scripts/check_transition_adapters.py files --adapter t1=<run> --adapter t2=<run>
uv run python scripts/serve_sft_models.py start qwen ...   # then the adapter gate:
uv run python scripts/check_transition_adapters.py server --output adapter_check.json
uv run python scripts/evaluate_transition_quality.py predict --config config/transition-quality-sft-t2.toml --split test
uv run python scripts/prepare_sft_runs.py check --stage predict
uv run python scripts/evaluate_transition_quality.py judge --config config/transition-quality-sft-t2.toml --split test
uv run python scripts/analyze_transition_quality.py --config config/transition-quality-sft-t2.toml --split test
uv run python scripts/compare_sft_cells.py --base .artifacts/transition-quality/test \
  --cell t1=... --cell t2=... --cell t2-4096=... --output-dir .artifacts/transition-quality-sft/compare
```

`prepare` copies E1's belief cache (the merged one for `t2-4096`) and E1's `label_self` and
`label_other` judgments into each run directory once, so the judge stage only requests the
1,695 condition judgments per arm, and removes a torn last line that a disconnect can leave. It
is safe to repeat. `check` stops when an arm does not hold exactly the expected number of
distinct `(condition, sample_id)` records.

The adapter gate fails when an adapter directory lacks `adapter_config.json` or
`adapter_model.safetensors`, has a rank other than 16 or other weights than the published best
adapter, and, against a running server, unless both adapters are listed by `/v1/models`, every
answer to one fixed C0 request at temperature 0 is complete, the prompt tokens equal the base
model's within 1%, and each adapter's text differs from the base model's.

`scripts/compare_sft_cells.py` pairs cells by `sample_id` and writes `compare.csv`,
`compare.json` and `cells.csv`. For A1 − E1 C0, A2 − E1 C0, A2 − A1, A3 − A2, A4 − A2,
A3 − E1 C3, A4 − E1 C4 and A5 − A3 it reports the mean paired difference with a
trajectory-clustered percentile bootstrap interval (seed 2026) and the exact sign test, on all items
and on steps from `late_step_threshold`. A5 − A3 carries `is_descriptive_only`.

### Colab environment

Colab runs two environments. The project environment is Python 3.14.8 from
`config/colab/e1-sft-requirements.lock` (binary wheels, no PyTorch, NumPy 2). It reproduces E1's
analysis summary on E1's own outputs to 1e-9, which `prepare_sft_runs.py verify-base` checks before
every analysis. vLLM 0.34.0, the version of E1's image `vllm/vllm-openai:v0.34.0`, lives in a Python
3.12 environment from `config/colab/e1-sft-vllm-requirements.lock` (PyPI lists 3.11 to 3.14 for it;
its CUDA 13.0 wheels need driver 580.65 or newer and glibc 2.39 for this lock).
The lock uses `cuda-toolkit[cccl,nvcc]` to match the compiler and headers to the CUDA runtime.
The notebook sets `CUDA_HOME` to the vLLM environment's `nvidia/cu13` directory so FlashInfer
uses that compiler when building its sampling kernels. The CUDA wheel ships
`lib/libcudart.so.13`. The notebook adds the `libcudart.so` linker name and puts that directory
on both the build and runtime library paths for the Colab processes. Models are fetched
at E1's revisions into local directories by `scripts/download_model_snapshot.py` and served by path with
E1's flags (`src/transition_eval/serving.py`); the Qwen3-VL server adds `--enable-lora --max-lora-rank 16 --max-loras 2 --lora-modules t1=... t2=...`. Neither model is gated, so no Hugging
Face token is needed. The servers bind to 127.0.0.1 and require a random per-session key that the
notebook keeps on the VM, never on Drive.
