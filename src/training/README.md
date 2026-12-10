# CUWM LoRA training

This package fine-tunes the two CUWM stages independently with LoRA:

1. The textual state transition model, Qwen3-VL, learns to predict the annotated
   transition description from the current screenshot and a candidate action.
2. The visual state realization model, Mage-Flow-Edit, learns to render the next
   screenshot from the current screenshot and the annotated transition.

Both trainers read one shared, versioned transition dataset and are independent at
runtime: neither loads the other model. The package is separate from the agent pipeline
and the inference API clients. It reuses the CUWM prompt renderers in
`world_models/cuwm.py`, so training prompts are the inference prompts.

**Status.** The code is implemented but has not been run with models. No model weights
were downloaded, and no training, evaluation, or GPU inference was executed. The data
pipeline, configuration validation, label masking, image geometry, metrics, cache keys,
and run metadata are covered by CPU unit tests. Everything that touches torch,
transformers, PEFT, Accelerate, diffusers, or `mage_flow` is runtime-unverified. See
[Verification status](#verification-status).

## Layout

| Module                                | Responsibility                                                                    |
| ------------------------------------- | --------------------------------------------------------------------------------- |
| `config.py`                           | TOML schemas for data preparation and both trainers (pydantic, unknown keys fail) |
| `sources.py`                          | Source adapters: AgentNet trajectories with a label table, or canonical records   |
| `manifest.py`                         | Canonical schema, validation, report, quality filters, split selection            |
| `splits.py`                           | Deterministic trajectory-level splits and evaluation subsets                      |
| `preparation.py`                      | Writes the manifest, splits, validation report, and dataset metadata              |
| `selection.py`                        | Stage-specific sample selection, shared by trainers and `--check-config`          |
| `transition_text.py`, `sequences.py`  | Inference-aligned chat messages and completion-only labels                        |
| `images.py`, `metrics.py`             | Screenshot geometry and reconstruction metrics                                    |
| `flow_matching.py`, `latent_cache.py` | Noise-level sampling and latent cache keys                                        |
| `runs.py`, `prompt_templates.py`      | Run directories, metadata, fingerprints, resumption checks                        |
| `textual.py`                          | Qwen3-VL dataset, collator, LoRA, Trainer, evaluation, merging                    |
| `visual.py`                           | Mage-Flow-Edit encodings, flow-matching loss, Accelerate loop, evaluation, export |

Entry points live in `scripts/`: `prepare_transitions.py`, `train_textual.py`,
`train_visual.py`, `evaluate_textual.py`, `evaluate_visual.py`, and `export_adapter.py`.
Configurations live in `config/training/`.

## Training environment

The optional `training` dependency group in `pyproject.toml` holds the training stack and
is locked in `uv.lock`; the default environment does not install it. Install it with:

```bash
uv sync --group training
```

| Package        | Locked version | Why                                                                 |
| -------------- | -------------- | ------------------------------------------------------------------- |
| `transformers` | 5.5.4          | Qwen3-VL and the Mage-Flow condition encoder (`<5.6` for mage-flow) |
| `peft`         | 0.22.0         | LoRA adapters                                                       |
| `accelerate`   | 1.16.0         | Distributed and mixed-precision training                            |
| `diffusers`    | 0.40.0         | Flow-matching scheduler and learning-rate schedules                 |
| `mage-flow`    | 0.1.0          | Official Mage-Flow model code, Git commit `ebe8581c`                |
| `safetensors`  | 0.8.0          | Adapter and cache serialization                                     |
| `einops`       | 0.8.2          | Latent token reshaping                                              |
| `scikit-image` | 0.26.0         | SSIM                                                                |
| `bitsandbytes` | 0.50.2         | Optional QLoRA, Linux only                                          |

Adding the group changed no previously locked version; `huggingface_hub` stays at
1.27.0, which is why transformers stays below 5.18 and diffusers below 0.41. `mage-flow`
also pulls in `gradio`, which its package declares for its demo app.

Requirements and open points:

- uv 0.13.0 or newer, as required by `[tool.uv]`.
- The official Mage-Flow loader needs `flash-attn==2.8.3`, built against the installed
  torch with build isolation disabled. It is not part of the group, and a build on
  Python 3.14 is unverified.
- **CUDA torch is not configured yet.** On Linux the project resolves torch from the
  CPU-only PyTorch index. A permanent setup needs torch moved out of the base
  dependencies into conflicting `cpu` and `cuda` groups with group-scoped
  `[tool.uv.sources]`, or a separate uv project; keeping torch in the base dependencies
  with an extra CUDA source fails with conflicting indexes. torch 2.14.1 has Python 3.14
  wheels on the `cu126`, `cu130`, and `cu132` indexes; choose the one that matches the
  GPU host's driver.
- numpy 1.26.4 and Pillow 11.0.0 have no Python 3.14 wheels and build from source; see
  [dependency compatibility](../../docs/dependency-compatibility.md).
- transformers 5.5 supports every Trainer argument and Qwen3-VL input used here
  (`warmup_steps` as a ratio, `mm_token_type_ids`), checked in its source.

Until the CUDA layout is decided, a GPU host can replace the resolved CPU wheels inside
the synchronized environment and then avoid re-synchronization:

```bash
uv sync --locked --group training
uv pip install --reinstall "torch==2.14.1" "torchvision==0.29.1" \
  --index-url https://download.pytorch.org/whl/cu130
uv pip install --no-build-isolation "flash-attn==2.8.3"
uv run --no-sync python scripts/train_textual.py --config config/training/textual.toml --check-config
```

The CI lint job installs the group so that `ty check` resolves the training imports.
Locally, the pre-commit `ty` hook needs `uv sync --group training` for the same reason.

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

## Textual model: Qwen3-VL LoRA SFT

**Checkpoint.** The inference server serves `Qwen/Qwen3-VL-2B-Instruct` under the alias
`qwen3-vl` (`config/server-qwen3vl.json`, vLLM 0.30.0). Training loads it with
`Qwen3VLForConditionalGeneration` and `AutoProcessor` at the pinned revision
`89644892e4d85e24eaac8bacfd4f463576704203`.

**Prompt alignment.** Each example renders `<prompt_set>/textual_state_transition.j2`
through `world_models.cuwm.render_transition_prompt` and builds the message structure of
`OpenAITextModel`: an empty system message and one user message with the screenshot
before the prompt. The official chat template renders it as
`<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>PROMPT<|im_end|>\n<|im_start|>assistant\n`.
The next screenshot and the annotation never enter the input. The default prompt set is
`cuwm-qwen3vl`, used by the agent; `cuwm` additionally requires `app_name`.

**Objective.** Completion-only causal language modeling. The full conversation is
tokenized by the processor, and the completion is tokenized separately and must be the
exact suffix of the example. System, user, image, and padding tokens receive label -100.
The annotation and its `<|im_end|>` are supervised, because generation stops at
`<|im_end|>`; the template newline after it is not. The official qwen-vl-finetune code
also supervises that newline. Examples with an empty target, no end token, or vision
tokens in the target fail. Examples longer than `max_sequence_length` fail instead of
being truncated. A 1920x1080 screenshot is 2040 visual tokens with the processor
defaults, which vLLM also uses, so the default limit is 4096. `--check-data` measures all
lengths with the processor only.

**Adapters.** LoRA on the 196 language-model projections
(`model.language_model.layers.N.self_attn.{q,k,v,o}_proj` and `mlp.{gate,up,down}_proj`).
The regular expression excludes the vision tower and the mergers, whose modules are also
named `proj` and `linear_fc*`. The vision encoder, mergers, embeddings, and tied
`lm_head` stay frozen. Defaults: rank 16, alpha 32, dropout 0.05, learning rate 1e-4,
cosine schedule with 3% warmup, weight decay 0, effective batch 16, two epochs, gradient
clipping 1.0. The CUWM paper used rank 32, alpha 32, learning rate 1e-4, and effective
batch 16 for Qwen2.5-VL-7B; the smaller rank is a conservative choice for a small, noisy
dataset and fits the vLLM default `--max-lora-rank 16`.

**Efficiency.** bf16 autocast with float32 adapters, gradient checkpointing
(non-reentrant), SDPA or FlashAttention 2, lazy screenshot loading in DataLoader workers,
pinned memory, right padding, and optional QLoRA (`quantization = "nf4"`, vision tower and
`lm_head` kept unquantized). The Hugging Face Trainer handles gradient accumulation,
checkpointing, and distributed data parallelism.

```bash
uv run python scripts/train_textual.py --config config/training/textual.toml --check-config
uv run python scripts/train_textual.py --config config/training/textual.toml --check-data
uv run python scripts/train_textual.py --config config/training/textual.toml
uv run python scripts/train_textual.py --config config/training/textual.toml --resume
uv run accelerate launch --num_processes 4 scripts/train_textual.py --config config/training/textual.toml
```

`--check-config` validates the configuration, the data selection, a screenshot path, and
prompt rendering without loading model weights or initializing CUDA.

## Visual model: Mage-Flow-Edit LoRA

**Checkpoint choice.** The deployed visual model is `microsoft/Mage-Flow-Edit-Turbo`,
which was distilled from Mage-Flow-Edit with Decoupled DMD and an adversarial feature
discriminator for four steps without guidance. Ordinary flow-matching fine-tuning
optimizes a multi-step velocity field and does not preserve that distilled behavior, so
the trainer starts from **Mage-Flow-Edit**, the non-distilled teacher that Turbo was
initialized from (Mage-Flow-Edit-Base is the earlier editing checkpoint). All six
Mage-Flow checkpoints share the transformer configuration and tensor names, so the adapter
loads into Turbo structurally, but whether it transfers to four-step sampling must be
measured with the evaluation script.

**Checkpoint availability.** The official `huggingface.co/microsoft/Mage-Flow*`
repositories return HTTP 401, and the weights were removed from the Microsoft collection.
The default configuration uses the community mirror
`mage-flow-community/Mage-Flow-Edit` at revision
`fd7119d80fff2e5be21178edf2a93877955540b9`. All observed mirrors have identical file
digests, which indicates byte copies of the release, but they cannot be checked against
the official repository. Point `model_id` to a trusted local copy when available.

**Model code.** There is no diffusers support and no official training code. The trainer
uses the official `mage_flow` package at a pinned commit: `load_from_repo` loads the
transformer, VAE, Qwen3-VL-4B condition encoder, and scheduler; `_encode_edits_packed`,
`_preprocess_ref_image`, and `_resize_long_edge` reproduce the editing conditioning; and
`generate_edits` performs evaluation sampling. The underscore helpers are private to that
commit, so upgrading `mage_flow` requires reviewing them.

**Objective, derived from the released sampler.** With target latent `x0` and Gaussian
noise `e`, `x_sigma = (1 - sigma) * x0 + sigma * e`, and the transformer predicts the
velocity `e - x0`; the Euler step `x + (sigma_next - sigma) * v` of the scheduler and the
`c_out = -sigma` of stable-diffusion.cpp agree with this sign, which is opposite to the
formula printed in the Mage paper. The transformer receives `sigma` in [0, 1]. The loss is
the mean squared error on the target tokens only, in float32. Latents are the raw
128-channel, 16x downsampled VAE latents without scaling or shift, sampled from the VAE
posterior as the official encoder does. The source screenshot is encoded at the target
size and concatenated after the noisy target tokens in one sequence, with RoPE frames 0
and 1. The instruction is the CUWM image prompt with the ground-truth annotation
(teacher forcing), embedded by the frozen Qwen3-VL-4B with the official editing template
and the screenshot downscaled to a 384-pixel long edge.

**Assumption.** The training noise-level distribution of the released checkpoints is
unpublished. The default draws `u` uniformly and applies the scheduler's static shift
`sigma = 6u / (1 + 5u)`, matching how inference allocates noise levels; `logit_normal`
sampling and other shifts are configurable. Validation averages the loss over fixed noise
levels, seeds, and posterior means, so it is comparable across evaluations.

**One transition per forward pass.** Mage-Flow numbers RoPE frames across a packed
sequence, so packing several transitions would give later samples frame indices never
used in single-image editing. The effective batch comes from gradient accumulation.

**Geometry.** Both screenshots are downscaled to `max_size` on the longest side with
Lanczos resampling and padded with white on the right and bottom to `padding_multiple`,
exactly like `StableDiffusionImageModel`. No flips, crops, rotations, or color changes are
applied. Pairs of different sizes are excluded. The default `max_size = 1344` keeps about
one megapixel per image, close to the 1,048,576 pixels used in the CUWM paper; set the
same `max_size` in `[image_model]` of `config/cuwm.toml` so inference uses the trained
geometry.

**Adapters.** LoRA on the 144 transformer projections used by the CUWM paper for
Qwen-Image-Edit, whose names Mage-Flow shares: `attn.{to_q,to_k,to_v,to_out.0}`,
`attn.{add_q_proj,add_k_proj,add_v_proj,to_add_out}`, `img_mlp.net.2`, `txt_mlp.net.2`,
`img_mod.1`, and `txt_mod.1` in all 12 blocks. The VAE, condition encoder, and base
transformer stay frozen. Defaults follow the paper where it reports values: rank 32,
alpha 32, learning rate 1e-4, weight decay 0.01, plus a 2% warmup and an effective batch
of 8 for stability on noisy labels.

**Efficiency.** bf16 weights and autocast with float32 adapters, the transformer's own
non-reentrant gradient checkpointing, FlashAttention varlen kernels, lazy loading, and
Accelerate for accumulation and data parallelism. The optional latent cache
(`[cache] enabled = true`) stores VAE posterior moments of both screenshots and the
condition embeddings as safetensors on disk, then releases the VAE and condition encoder
from the accelerator. Cache keys combine the checkpoint revision, package versions,
geometry, editing template, the rendered instruction (which contains the label), and both
screenshot digests, so changed labels, prompts, images, or models never reuse stale
entries. The encoders are frozen, so entries stay valid during training. At about one
megapixel an entry is several megabytes; delete the cache directory to reclaim space.

```bash
uv run python scripts/train_visual.py --config config/training/visual.toml --check-config
uv run python scripts/train_visual.py --config config/training/visual.toml
uv run python scripts/train_visual.py --config config/training/visual.toml --resume
uv run accelerate launch --num_processes 4 scripts/train_visual.py --config config/training/visual.toml
```

## Runs, checkpoints, and resumption

Each run uses `output_dir/run_name/`:

| Path                        | Content                                                                                                                                                                            |
| --------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `run.json`                  | Base model and revision, LoRA settings, resolved configuration, dataset, split, and selection fingerprints, prompt template fingerprint, package versions, Git commit, resumptions |
| `metrics.jsonl`             | Training loss, learning rate, gradient norm, throughput, peak GPU memory, validation loss                                                                                          |
| `checkpoints/checkpoint-N/` | Resumable state: adapter weights, optimizer, scheduler, step, random states                                                                                                        |
| `adapter/`                  | Final lightweight adapter (`adapter_model.safetensors`, `adapter_config.json`, `training_metadata.json`)                                                                           |

A new run refuses a nonempty directory. `--resume` continues from the latest complete
checkpoint, skipping one interrupted while saving, and restarts from step 0 when the run
has none yet. It fails if the stage, base model, LoRA settings, selected data, or prompt
template differ from `run.json`. These checks run on every distributed process before the
main process writes anything, so an invalid start fails everywhere instead of leaving
processes waiting. Only adapter weights are saved; pretrained weights are never
modified. Merging and inference export are separate commands. `report_to` adds trackers
such as TensorBoard; the local files are always written and need no tracking server.

## Evaluation

```bash
uv run python scripts/evaluate_textual.py --config config/training/textual.toml \
  --adapter .artifacts/training/textual/qwen3vl-2b-cuwm-lora-r16/adapter \
  --output-dir .artifacts/training/textual/qwen3vl-2b-cuwm-lora-r16/evaluation/validation
uv run python scripts/evaluate_visual.py --config config/training/visual.toml \
  --adapter .artifacts/training/visual/mage-flow-edit-cuwm-lora-r32/adapter \
  --output-dir .artifacts/training/visual/mage-flow-edit-cuwm-lora-r32/evaluation/validation
uv run python scripts/evaluate_visual.py --config config/training/visual.toml \
  --adapter .artifacts/training/visual/mage-flow-edit-cuwm-lora-r32/adapter \
  --model-id mage-flow-community/Mage-Flow-Edit-Turbo \
  --revision 66df6fa1aba5b40cd4120739134292eab9779da3 --steps 4 --cfg 1 \
  --output-dir .artifacts/training/visual/mage-flow-edit-cuwm-lora-r32/evaluation/turbo
```

Omit `--adapter` to evaluate the base model as the baseline on the same subset. Subsets
are chosen by a seeded hash of sample identifiers.

- Textual: validation loss on supervised tokens during training; the evaluation script
  saves, per sample, the supervised loss, greedy prediction with the inference limit of
  512 new tokens, the reference, and lengths in characters, words, and tokens, plus
  whether the token limit was reached. Lexical overlap is not reported because it does not
  measure semantic correctness; the stored predictions are meant for a semantic review,
  such as the existing `cuwm/transition_judge.j2` prompt.
- Visual: deterministic validation flow-matching loss during training; the evaluation
  script renders a fixed subset with fixed seeds through the official sampler and saves
  current, expected, and generated screenshots without padding. Metrics are MAE, PSNR,
  and SSIM for the generation and for the unchanged-input baseline, plus MAE on changed
  and unchanged pixels, where the change mask is the per-channel difference between the
  current and expected screenshots above `change_threshold`. Region errors are diagnostics,
  not a semantic evaluation. LPIPS is not computed, because it would add a dependency that
  downloads pretrained network weights. The official sampler runs a content-policy check
  and may replace a refused sample with a placeholder image.

The defaults for the Mage-Flow-Edit (RL) checkpoint are 30 steps and guidance 5.0.

## Export and deployment

```bash
uv run python scripts/export_adapter.py textual --adapter RUN/adapter --merged-dir MERGED_DIR
uv run python scripts/export_adapter.py visual --adapter RUN/adapter \
  --sdcpp-lora cuwm_visual_lora.safetensors --merged-dir MERGED_DIR
```

Textual, vLLM 0.30: Qwen3-VL supports LoRA for language-model modules. Serve the base
model with the adapter and request it by name, then set `model = "qwen3-vl-cuwm"` in
`[text_model]` of `config/cuwm.toml`:

```bash
vllm serve Qwen/Qwen3-VL-2B-Instruct --revision 89644892e4d85e24eaac8bacfd4f463576704203 \
  --served-model-name qwen3-vl --max-model-len 60000 \
  --enable-lora --max-lora-rank 16 --lora-modules qwen3-vl-cuwm=/path/to/adapter
```

The inference server launcher (`src/kernels/inference-server/core.template.py`) does not
pass LoRA flags, so it needs this change, or it can serve a merged checkpoint uploaded to
a location the server can download. Adapters must keep `bias = "none"` and no
`modules_to_save`, and vision-tower adapters would need vLLM's experimental tower LoRA flag.

Visual, stable-diffusion.cpp: its Mage-Flow loader accepts PEFT `lora_A`/`lora_B` tensors
under the `diffusion_model.` prefix but applies scale 1 unless alpha is present, so the
export writes a per-module `alpha` tensor that restores `alpha / rank`. Place the file in
the server's LoRA directory and request it per call: the native endpoints take
`lora: [{path, multiplier}]`, and the OpenAI-compatible endpoint documents the same field
inside `<sd_cpp_extra_args>`, which `StableDiffusionImageModel` does not send yet. The
server refuses LoRA changes while a job is running. The adapter is trained on
Mage-Flow-Edit; serving Mage-Flow-Edit with 30 steps and guidance 5.0 matches training,
while serving Turbo with four steps is an unverified transfer. stable-diffusion.cpp does
not apply the 384-pixel cap to the condition encoder's image, unlike the official
pipeline used for training. `--merged-dir` writes a complete Mage-Flow repository copy
with merged transformer weights for the official pipeline; converting it for
stable-diffusion.cpp follows the same procedure as the base model and is unverified.

## Configuration reference

All tables reject unknown keys. Omitted keys use the defaults in `config.py`.

| File                           | Tables                                                                                                                                  |
| ------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------- |
| `config/training/data.toml`    | root (`output_dir`, `image_root`, `seed`, `decode_images`, `workers`), `[source]`, `[splits]`                                           |
| `config/training/textual.toml` | `[model]`, `[data]`, `[data.train_quality]`, `[data.eval_quality]`, `[lora]`, `[optimization]`, `[runtime]`, `[evaluation]`, `[output]` |
| `config/training/visual.toml`  | as textual, plus `[flow_matching]` and `[cache]`                                                                                        |

Key settings: `model_id` and `revision` select the checkpoint; `prompt_set` selects the
CUWM templates; `min_pixels` and `max_pixels` (textual, set together) bound the visual token budget;
`max_size`, `padding_multiple`, and `vl_condition_long_edge` (visual) set the geometry;
`micro_batch_size`, `gradient_accumulation_steps`, `precision`, `gradient_checkpointing`,
`dataloader_workers`, and `pin_memory` configure GPU usage; `eval_steps`, `save_steps`,
`save_total_limit`, and `logging_steps` set cadences; `seed` defaults to 2026. Paths are
relative to the repository root or absolute; secrets such as `HF_TOKEN` stay in the
environment.

## Verification status

Executed locally on CPU (Python 3.14.10, scratch environment with Pillow 11.3.0 instead
of 11.0.0 because no Python 3.14 wheel exists, without the `training` group): unit tests for configuration validation,
record parsing, canonicalization, image validation, AgentNet pairing, label joins,
trajectory splits, quality filters, stage selection, dataset preparation, completion
masks, chat message structure, template fingerprints, target-module patterns, image
geometry, metrics, cache keys, noise levels, and run metadata; black, isort, flake8, and
ty on the new code; the prepare and `--check-config` commands on synthetic screenshots.

Not executed: model loading, tokenization with the real processor, training, resumption,
evaluation, export, and inference serving of adapters. The following are therefore
runtime-unverified: the Trainer and Accelerate loops, PEFT injection into the plain
`MageFlow` module, the `mage_flow` private helper signatures at the pinned commit, the
latent cache round trip, memory and throughput, installation of the locked `training`
group, flash-attn on Python 3.14, adapter loading in vLLM and stable-diffusion.cpp,
and the transfer of an Edit adapter to Turbo.

## Limitations

- The AgentNet action converter follows PyAutoGUI signatures and the argument names seen
  in the EDA, but the real `value.code` variants have not been inspected here; check
  `source.unconvertible_actions` in the first validation report. Actions convert to the
  agent's default `relative` coordinate type; an agent configured with `absolute`
  coordinates would need processed-image pixels instead.
- The official Mage-Flow weights are unavailable from Microsoft; the default mirror is
  unverifiable against them.
- The noise-level distribution is an assumption, and no Mage-Flow training recipe exists
  for LoRA or for the distilled Turbo model.
- Teacher-forced visual training follows the requested setup; the CUWM paper describes
  conditioning on predicted transitions.
- The CUDA torch setup needs a team decision on the torch index layout.
- Generation-based evaluation is a separate command and is never run during training.
