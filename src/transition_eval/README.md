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
