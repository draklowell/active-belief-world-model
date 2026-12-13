# CUWM LoRA training

Train the textual transition predictor and visual editor independently. The
trainers reuse the CUWM prompt renderers and keep the agent policy frozen.

## Checkpoints

The current repository serves Qwen3-VL-8B-Instruct under `qwen3-vl` and
FLUX.2-klein-4B under `flux2-klein` on vLLM-Omni 0.30.0. The checked-in
frozen launcher selects repositories by name. Training and handoff record the
exact revisions below.

| Stage   | Training checkpoint                                                               | Inference checkpoint                                                         |
| ------- | --------------------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| Textual | `Qwen/Qwen3-VL-8B-Instruct@0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`              | Same revision                                                                |
| Visual  | `black-forest-labs/FLUX.2-klein-base-4B@a3b4f4849157f664bdbc776fd7453c2783562f4d` | `black-forest-labs/FLUX.2-klein-4B@e7b7dc27f91deacad38e78976d1f2b499d76a294` |

The visual trainer follows the upstream Klein paired editing objective. The
base and distilled transformers share their module layout. The effect of the
adapter on production four-step outputs still requires a GPU check.

- [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)
- [FLUX.2-klein-base-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B)
- [Diffusers Klein paired trainer](https://github.com/huggingface/diffusers/blob/v0.40.0/examples/dreambooth/train_dreambooth_lora_flux2_klein_img2img.py)
- [vLLM-Omni 0.30.0 FLUX.2 Klein](https://docs.vllm.ai/projects/vllm-omni/en/v0.30.0/api/vllm_omni/diffusion/models/flux2_klein/)

## Environments

Use Python 3.14 and `uv sync --locked --group training` for local data preparation
and tests. Linux repository installs use CPU PyTorch by default.

Colab uses a separate training-only lock with binary wheels. It uses Python
3.14.8, PyTorch 2.11.0 and torchvision 0.26.0 from the CUDA 12.8 index,
Transformers 5.5.4, PEFT 0.22.0, Accelerate 1.16.0, bitsandbytes 0.50.2,
Diffusers 0.40.0, and safetensors 0.8.0. NumPy and Pillow in this lock use Python
3.14 wheels. The main environment keeps the OSWorld evaluator's dependency bounds.

```bash
uv python install 3.14.8
uv venv --python 3.14.8 /content/cuwm-uv
uv pip sync --python /content/cuwm-uv/bin/python --torch-backend cu128 \
  --only-binary :all: config/training/colab-requirements.lock
export PYTHONPATH="$PWD/src"
cuwm() { uv run --no-project --python /content/cuwm-uv/bin/python python "$@"; }
```

The lock was resolved for Linux x86-64 with wheels only. Run preflight on
the target GPU before loading model weights. It executes a CUDA forward and
backward probe and checks the requested precision, optional quantization,
host capacity and checkpoint storage. The trainers require CUDA.

```bash
cuwm scripts/cuwm_training_preflight.py preflight textual --config /content/cuwm-textual.toml
cuwm scripts/cuwm_training_preflight.py preflight visual --config /content/cuwm-visual.toml
```

## Dataset contract

A canonical transition is the logical sample (current observation, action, annotated
transition, next observation). The prepared manifest has one row per transition:

| Column               | Type    | Required          | Meaning                                                           |
| -------------------- | ------- | ----------------- | ----------------------------------------------------------------- |
| `sample_id`          | string  | derived if absent | Unique transition identifier, default `{trajectory_id}:{step_id}` |
| `trajectory_id`      | string  | yes               | Trajectory or task identifier; the split unit                     |
| `step_id`            | integer | yes               | Zero-based position of the action within its trajectory           |
| `current_screenshot` | string  | yes               | Screenshot before the action, relative to `image_root`            |
| `next_screenshot`    | string  | yes               | Screenshot after the action                                       |
| `action`             | string  | yes               | Structured action text; JSON objects are kept as JSON text        |
| `gui_description`    | string  | textual stage     | Description of the action and its arguments                       |
| `text_description`   | string  | both stages       | Annotated transition, the textual target and visual condition     |
| `app_name`           | string  | paper prompt set  | Application name; never derived from other fields                 |
| `label_quality`      | string  | no                | `high`, `partial`, or `incorrect`                                 |
| `label_verified`     | boolean | no                | True when a person verified the label                             |
| `label_confidence`   | float   | no                | Per-sample confidence in [0, 1]                                   |
| `source`             | string  | no                | Dataset provenance, such as a pinned revision                     |
| `label_source`       | string  | no                | Annotation provenance, such as a labeling run                     |

Preparation adds `current_width`, `current_height`, `current_sha256`, and the same
`next_*` columns, plus `split`. Blank optional text becomes null. Missing values are never
fabricated; a transition without a label stays unlabeled and is excluded by the stages
that need the label.

Validation rejects records with missing or blank required values, malformed values,
duplicate `sample_id` or (`trajectory_id`, `step_id`), unknown quality levels, confidence
outside [0, 1], screenshots that are missing, empty, or unreadable, and a
`next_screenshot` that differs from the `current_screenshot` of the following step of the
same trajectory. Identical current and next screenshots are valid no-change transitions.
Different screenshot sizes are allowed in the manifest and excluded by the visual stage.

### Sources

`format = "agentnet"` reads the AgentNet JSON Lines file through `agentnet.scan_jsonl`.
`traj[t].image` is taken before action `t`, so step `t` pairs `traj[t].image` with
`traj[t+1].image` and uses `value.action` as the GUI description. The last step of a
trajectory and steps whose successor index is not `t + 1` yield no transition, so pairs
never cross trajectory boundaries.

The CUWM agent sends Qwen3-VL tool calls, not executable code, so with the default
`action_format = "qwen3vl_tool_call"` the adapter converts `value.code` into the agent's
format, serialized like `json.dumps(candidate["tool_call"])` in the agent. For example,
`pyautogui.click(x=0.41, y=0.22)` becomes
`{"name": "left_click", "arguments": {"coordinate": [410, 220]}}`, where screen fractions
map to the agent's relative grid as `round(f * 999)`. `click` (with `clicks` and
`button`), `doubleClick`, `rightClick`, `middleClick`, `moveTo`, `dragTo`, `write`,
`press` with one key, `hotkey`, `scroll`, `computer.wait`, and `computer.terminate` are
translated. Code is parsed with `ast` and never executed. Calls without an exact agent
equivalent, such as `computer.tripleClick`, repeated or sequential presses, pixel
coordinates, or other compound sequences, become null and are rejected as
`missing_action`; the report lists them under `source.unconvertible_actions` by function.
Consecutive cursor moves followed by a wheel scroll use one CUWM `scroll` call.
`coordinate` is the final pointer position before scrolling. When there are earlier
positions, `pointer_path` preserves them in order. The agent executes the moves and
scroll in one environment step.
`action_format = "agentnet_code"` keeps the original code. A label table that maps an
`action` column overrides the converted action.

Labels come from
a separate JSON Lines or Parquet table joined on `join_on`, by default
(`trajectory_id`, `step_id`), where `step_id` is the index of the action step.
`label_columns` maps canonical names to the label table's column names. The preparation
report counts labels whose key matches no transition and duplicate label keys.

`format = "manifest"` reads records that already describe whole transitions, with
`columns` mapping canonical names to source names.

`format = "cuwm_export"` reads the annotated export's `text/` and `image/` JSONL
splits. It keeps the original textual response, checks the corresponding visual
prompt against the shared preservation template, and verifies the screenshot
filenames against the pinned AgentNet trajectory. It preserves the export's
trajectory splits and rejects unsupported actions through canonical validation.
Use `config/training/cuwm_export_text.toml` for original current screenshots and
`config/training/cuwm_export_edit.toml` for same-size visual pairs. These configurations
document the metadata and image locations and record the AgentNet and label provenance.

### Integrating a new labeling format

1. Export labels with the canonical column names, or map them with `label_columns` (for
   AgentNet trajectories) or `columns` (for complete transition records).
2. Put quality metadata in `label_quality`, `label_verified`, and `label_confidence` only
   when it exists per sample. The aggregate estimate of the current labels (about 62%
   correct, 30% partly inaccurate, 8% incorrect) is not a per-sample score and must not be
   written into these columns.
3. Only a different file layout that a column mapping cannot express needs a new adapter
   in `sources.py` returning the canonical columns.

### Label quality filters

`[data.train_quality]` applies to the training split and `[data.eval_quality]` to
validation and test, so evaluation partitions stay comparable across training filters.

| Key                | Default         | Effect                                                       |
| ------------------ | --------------- | ------------------------------------------------------------ |
| `allowed_quality`  | unset           | Keep only these levels; rows without a level are dropped     |
| `excluded_quality` | `["incorrect"]` | Drop these levels; rows without a level are kept             |
| `require_verified` | `false`         | Keep only rows with `label_verified = true`                  |
| `min_confidence`   | unset           | Keep rows with confidence at least this value; nulls dropped |

Without any quality metadata the defaults keep every labeled transition.

## Preparing the manifest

```bash
uv run python scripts/prepare_transitions.py --config config/training/data.toml
```

`config/training/data.toml` points at the downloaded AgentNet Ubuntu file and at
`data/interim/cuwm_transition_labels.jsonl`, the proposed location of the label export
in canonical columns. The script writes to `output_dir`:

| File                      | Content                                                           |
| ------------------------- | ----------------------------------------------------------------- |
| `manifest.parquet`        | Valid transitions with screenshot sizes, digests, and `split`     |
| `invalid_records.parquet` | Rejected records with their `issues`                              |
| `validation_report.json`  | Counts of issues, label coverage, quality levels, sizes           |
| `splits.jsonl`            | Trajectory to split assignment                                    |
| `dataset.json`            | Configuration, counts, manifest and split fingerprints, Git state |

Splits assign whole trajectories by the SHA-256 of `seed:trajectory_id` (seed 2026), so
consecutive near-identical screenshots never cross partitions, and assignments stay
fixed when trajectories are added or labels are replaced. Shares follow the configured
fractions approximately. An existing manifest is kept unless `--overwrite` is passed.

For the annotated CUWM export, place the `text/` and `image/` JSONL splits under
`data/raw/cuwm_updated/` and the `text_images/` and `edit_images/` folders under
`data/raw/cuwm/`. Download the AgentNet revision specified by the preparation configs,
then run:

```bash
uv run python scripts/download_agentnet.py --subsets ubuntu \
  --revision d76ee50a63fad81cfdbe576416757d7c2091ed50
uv run python scripts/prepare_transitions.py --config config/training/cuwm_export_text.toml
uv run python scripts/prepare_transitions.py --config config/training/cuwm_export_edit.toml
```

The export supplies the split assignments for these manifests. Set `[data].image_root`
to `data/raw/cuwm` and `[data].dataset_dir` to the matching preparation output when
configuring a trainer.

## Stage the dataset on Colab

The annotated export contains 3,310 transitions. Local verification decoded the
9,079 unique referenced image paths and found no cross-split trajectory, image path,
file hash, or exact RGB match. Missing frames account for the excluded records.
Original labels and split assignments are preserved.

| Stage   | Train | Validation | Test | Usable |
| ------- | ----: | ---------: | ---: | -----: |
| Textual | 2,698 |         87 |  323 |  3,108 |
| Visual  | 2,640 |         84 |  317 |  3,041 |

```bash
uv run python scripts/prepare_training_archive.py build \
  --output .artifacts/cuwm-training/cuwm-transitions.tar
```

Copy the archive and its SHA-256 sidecar to your mounted Drive. Package version
`1320d1c3d24628168e5cbc2b2633c522707fe65baadbafd062f39ebd6ff88ac6`
was 5,506,703,360 bytes and built byte-identically twice. The bundle records
both manifests and the split fingerprint.

```bash
drive=/content/drive/MyDrive/cuwm
digest=$(cut -d ' ' -f1 "$drive/cuwm-transitions.tar.sha256")
cuwm scripts/prepare_training_archive.py stage \
  --archive "$drive/cuwm-transitions.tar" --archive-sha256 "$digest" \
  --destination /content/cuwm-data
for stage in textual visual; do
  cuwm scripts/configure_colab_training.py "$stage" --dataset /content/cuwm-data \
    --persistent "$drive/runs" --runs /content/cuwm-runs \
    --run-name "$stage-cuwm-r16" --output "/content/cuwm-$stage.toml"
done
```

## Textual training

The chat template receives the current screenshot, candidate action and GUI
action description. Only assistant completion tokens and the end-of-turn
token contribute to the loss. The model retains the full context, including
image positions. Computing logits only at supervised positions reduces the
memory cost of the language head. The vision tower and pretrained weights
stay frozen. The pinned processor checks found a maximum of 5,146 tokens,
including the image tokens, and a maximum completion length of 478. The
default maximum sequence length is 6,144. Longer examples fail without
truncating the supervision. The belief-conditioned template raises the limit to 8,192, because
b_t adds up to about 3,000 tokens; no example is truncated in either case.

The BF16 template is `config/training/textual.toml` and the NF4 template is
`config/training/textual_qlora.toml`. The default rank is 16, alpha 32,
dropout 0.05, learning rate 1e-4, effective batch 8, and one epoch.
The quantized template freezes quantized language-model weights while keeping
the vision encoder and LM head unquantized.

```bash
cuwm scripts/train_textual.py --config /content/cuwm-textual.toml --check-config
cuwm scripts/train_textual.py --config /content/cuwm-textual.toml --smoke
cuwm scripts/train_textual.py --config /content/cuwm-textual.toml --profile
cuwm scripts/train_textual.py --config /content/cuwm-textual.toml --overfit
cuwm scripts/train_textual.py --config /content/cuwm-textual.toml
cuwm scripts/train_textual.py --config /content/cuwm-textual.toml --resume
```

For a fresh-runtime recovery drill, start a new smoke run with
`--smoke --stop-after-step 2`. Recreate the same configuration and continue
with `--smoke --resume-smoke`.

### Belief conditioning

An optional `[belief]` table trains π_θ(Δ_t | o_t, a_t, b_t), the textual
model conditioned on the agent's belief b_t. Without the table, prompts and
training are unchanged.

| Key           | Default      | Meaning                                      |
| ------------- | ------------ | -------------------------------------------- |
| `export_path` | required     | JSON Lines belief export                     |
| `mode`        | `structured` | Tracker mode whose records are used          |
| `dropout`     | `0.5`        | Probability that a training sample omits b_t |

Each export record holds `sample_id` (`<trajectory>/<step_id>`), `split`,
`mode`, `step_id`, `position`, the rendered `belief`, `is_parsed` and
`num_claims`. Samples are selected exactly as without beliefs, then joined
on `sample_id`. A selected sample without a record of the mode, or with a
record of another split, fails and is named. The rendered belief fills the
`belief` variable of the transition template, so a prompt with b_t equals the
belief-conditioned agent request and the E1 belief condition, and an empty
belief renders the prompt without b_t. Records whose tracker update did not
parse keep the previous belief and are used as they are.

Belief dropout omits b_t from a training sample when the SHA-256 position of
its seeded identifier is below `dropout`, so the choice is fixed across
epochs and resumptions, and one adapter serves prompts with and without b_t.
Validation loss is measured on every validation sample with b_t
(`eval_with_belief_loss`) and without it (`eval_without_belief_loss`); their
mean is `eval_loss`, which selects the best adapter. Generated validation
samples include b_t. `run.json` and the adapter's `training_metadata.json`
record the export path and SHA-256, the mode, the dropout probability, the
realized omitted fraction, and the numbers of empty and unparsed beliefs.

b_t is never truncated. `--check-data` encodes every sample with b_t and
lists the samples above `max_sequence_length`, on which training would fail.
`scripts/evaluate_textual.py --with-belief` evaluates any adapter with b_t
from the configured export, and without the flag evaluates it without b_t.

`config/training/textual_belief.toml` is the T2 template. It repeats the
settings of the T1 Colab run, two epochs and a 12,000 s budget included,
and reads the export from `cuwm/beliefs/belief_export.jsonl` on Drive.

## Visual training

The source image is the current screenshot. The editing instruction comes from
the original annotated transition and the CUWM preservation prompt. The
target screenshot supplies clean latents. The trainer adds noise to target
latents only, concatenates clean reference latents with separate image
positions, and scores velocity error on target tokens only. VAE and Qwen3
text encoder are frozen. Paired preprocessing preserves screen geometry and
uses a shared resize and padding without crops or flips. The pinned Klein
tokenizer checks found a maximum instruction length of 510 tokens within its
512-token budget.

The BF16 template is `config/training/visual.toml`. It uses rank 16, alpha 16,
one epoch, effective batch 8 and a 1,360-pixel maximum long edge. The local
cache is keyed by checkpoint, encoder software, prompt, image checksums and
preprocessing settings. Completed entries can be reused after interruption
when the cache directory survives; a fresh Colab VM rebuilds a local cache.
Budget roughly 27 GB for the full cache, in addition to the dataset and model
weights. A bounded profile populates only the entries it uses.

```bash
cuwm scripts/train_visual.py --config /content/cuwm-visual.toml --check-config
cuwm scripts/train_visual.py --config /content/cuwm-visual.toml --smoke
cuwm scripts/train_visual.py --config /content/cuwm-visual.toml --profile
cuwm scripts/train_visual.py --config /content/cuwm-visual.toml
cuwm scripts/train_visual.py --config /content/cuwm-visual.toml --resume
```

For the visual recovery drill, use `--smoke --stop-after-step 1`, then
`--smoke --resume-smoke` in a fresh runtime with the same settings.

Evaluation renders a split with the base checkpoint or an adapter. Omit
`--adapter` for the base condition; the records are appended to `samples.jsonl`
so `--resume` continues an interrupted run.

```bash
cuwm scripts/evaluate_visual.py --config /content/cuwm-visual.toml \
  --split test --expected-items 317 --preflight --output-dir out/preflight
cuwm scripts/evaluate_visual.py --config /content/cuwm-visual.toml \
  --split test --limit 317 --output-dir out/base
cuwm scripts/evaluate_visual.py --config /content/cuwm-visual.toml \
  --split test --limit 317 --adapter /models/visual/best_adapter --output-dir out/t3
cuwm scripts/compare_visual_conditions.py --condition base=out/base/samples.jsonl \
  --condition t3=out/t3/samples.jsonl --output-dir out
```

The comparison pairs the two conditions on `sample_id`, adds the recorded
unedited input, and writes `comparison.json` and `comparison.md` with clustered
bootstrap intervals and exact sign tests.

## Profiling and checkpoints

Start with BF16 on an available A100 or H100. For textual training on an L4,
profile NF4 and BF16 if both pass preflight and fit. The T4 has no native BF16
support. For a textual FP16 NF4 trial, select `textual_qlora.toml` with
`PRECISION = "fp16"` and verify the smoke run. Visual
training currently requires BF16. An L4 visual run may need a lower resolution
cap and must pass the paired edit smoke test. These are candidates until GPU
memory and throughput are measured.

The profile writes `profile.jsonl` and `summary.json`. It records allocated
and reserved peak memory, pass duration, optimizer step duration, samples per
second and separate setup, cache, validation and storage overheads. The
steady-state estimate excludes the configured warmup optimizer steps. Run
profiles sequentially in separate GPU sessions.

```bash
cuwm scripts/cuwm_training_preflight.py budget \
  --profile /content/cuwm-runs/textual-cuwm-r16-profile/summary.json \
  --steps "$optimizer_steps" --units-per-hour "$observed_colab_rate" \
  --overhead-seconds "$measured_overhead" --reserve 0.25
```

Estimate each model once and keep their combined estimate, including reserve,
under the 200-unit budget. Set the notebook's time limit below the session and
budget boundary to leave time for shutdown. Set a step cadence that corresponds
to about 10–20 minutes of measured runtime. The time-based checkpoint cadence
also bounds progress between saves at optimizer boundaries. The available GPUs,
runtime limits and effective compute rate can vary. [Colab runtime FAQ](https://research.google.com/colaboratory/faq.html)

Training writes locally and publishes checksum-verified checkpoint snapshots
to Drive when configured. Checkpoints include adapter, optimizer, scheduler,
progress, RNG and run identity. Restore selects the newest valid checkpoint
and checks the model, selected data, prompts, optimizer schedule and precision.
The previous complete checkpoint is retained on Drive. Restore the same training
configuration, including optimizer steps, dataset version, seed and run name.
Runtime and storage settings can be adjusted for a fresh session.

## Colab notebooks

1. Open [textual](../../notebooks/04_cuwm_textual_lora.ipynb) or
   [visual](../../notebooks/05_cuwm_visual_lora.ipynb) in Colab. Set the exact Git
   commit, run name and archive location. Run the cells in order.
2. Start with `preflight`, then use `smoke` and `profile` after choosing a GPU.
   Authorize `train` only after checking the budget. Use `resume` with the
   original run name and schedule after an interruption. For a
   belief-conditioned run, set `TEMPLATE`, `RUN_NAME`, `MAX_EPOCHS`,
   `MAX_MINUTES` and `BELIEF_EXPORT` as the textual notebook describes, and
   run `check-data`, which needs no GPU, before `smoke`.
3. Use `export` to package the persisted run without initializing CUDA. Open
   the [results notebook](../../notebooks/06_cuwm_training_results.ipynb) to
   inspect loss, learning rate, gradient norms, profiling and fixed validation
   examples without retraining.

The official VS Code extension can connect a notebook to a Colab kernel. The
notebooks explicitly check out the repository onto the remote VM. Keep the
client connected or use a background execution feature offered by the account.
Checkpointing covers runtime loss. [Official Colab VS Code extension](https://marketplace.visualstudio.com/items?itemName=google.colab)

## Export and handoff

A published run contains resumable checkpoints separately from its final
and best validation adapters. Export selects the most recent verified
artifact snapshot and retains both adapter variants, metadata and checksums.

```bash
cuwm scripts/export_adapter.py textual --run-dir "$drive/runs/textual-cuwm-r16" \
  --output-dir "$drive/exports/textual"
cuwm scripts/export_adapter.py visual --run-dir "$drive/runs/visual-cuwm-r16" \
  --output-dir "$drive/exports/visual"
cuwm scripts/export_adapter.py handoff --textual "$drive/exports/textual" \
  --visual "$drive/exports/visual" --output-dir "$drive/handoff" --serving-root /models/handoff
```

The handoff uses the best validation adapters by default. Pass `--final` to
select the final adapters. The two adapters are selected differently:

- Textual: the generated server config registers the adapter at vLLM startup
  with `--enable-lora --max-lora-rank --lora-modules` under `cuwm-textual-lora`,
  leaving the policy alias `qwen3-vl` available. `cuwm.toml` requests it by
  that served name.
- Visual: the generated `cuwm.toml` sets `[image_model].lora_path` to the
  adapter path inside the server, and the client sends it as the `lora` form
  field of every image edit. The diffusion server starts without LoRA flags.
  vLLM-Omni 0.30.0 deactivates adapters for every request without a `lora`
  field, so a startup `--lora-path` would apply only until the first request.
  The diffusion worker always creates the PEFT adapter manager, so no
  `--lora-backend` flag is needed.

The visual adapter has both PEFT and Diffusers weights; the server loads the
PEFT weights. Mount the handoff and the exact distilled FLUX snapshot in the
server as documented inside the package. Configure the serving environment and
adapter paths before running this check. Whether the FLUX.2-klein-4B
transformer accepts the adapter, and the adapter's effect on distilled
four-step outputs compared to the base model it was trained on, are pending
live verification.

```bash
hf download black-forest-labs/FLUX.2-klein-4B \
  --revision e7b7dc27f91deacad38e78976d1f2b499d76a294 \
  --local-dir /models/handoff/checkpoints/flux2-klein
```

On the serving host, run these in separate processes in the configured
vLLM-Omni environment. Select the devices and API keys for the host.

```bash
vllm serve Qwen/Qwen3-VL-8B-Instruct \
  --revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b \
  --served-model-name qwen3-vl --port 8000 --enable-lora --max-lora-rank 16 \
  --lora-modules cuwm-textual-lora=/models/handoff/textual/best_adapter

vllm serve /models/handoff/checkpoints/flux2-klein --omni \
  --served-model-name flux2-klein-cuwm --port 8001
```

Set `OPENAI_BASE_URL` and `IMAGE_BASE_URL` to those endpoints with the
`/v1` suffix. Set `OPENAI_API_KEY` and `IMAGE_API_KEY` to the serving keys,
or use placeholder values for unauthenticated loopback servers.

```bash
uv run python scripts/smoke_cuwm_inference.py --config handoff/cuwm.toml \
  --dataset-dir data/processed/cuwm_export_edit --image-root data/raw/cuwm \
  --output-dir .artifacts/training/serving-smoke
```

This check saves one fixed validation transition and its generated image. The
image request names `/models/handoff/visual/best_adapter`, so a server that
cannot load the adapter fails the check instead of silently using the base
model.
The original server, CUWM and agent configs select the frozen baseline.

If the textual runtime rejects direct LoRA loading, export a separate merged
Qwen3-VL copy and serve it on a dedicated endpoint so the policy still uses
the original checkpoint. The merge needs host memory and disk for the full
backbone.

```bash
cuwm scripts/export_adapter.py merge-textual --config /content/cuwm-textual.toml \
  --adapter "$drive/handoff/textual/best_adapter" --output-dir /content/cuwm-merged
```

## Verification status

The full dataset and archive round trip were verified on CPU. CPU tests cover
completion masking, sparse-loss parity, the paired FLUX objective, a tiny
Diffusers adapter round trip, checkpoint corruption recovery and handoff
checksum verification. Colab CUDA execution, full pretrained-weight reload,
interruption drills, production adapter serving, and final model quality
still require a GPU. No paid training has run.
