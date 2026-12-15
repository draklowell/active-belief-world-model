# Active Belief World Models for Computer-Use Agents (ABWM)

![CI](https://github.com/draklowell/active-belief-world-model/actions/workflows/lint.yml/badge.svg)
![license](https://img.shields.io/badge/license-MIT-blue.svg)

Semester project of the course "Artificial Intelligence" at the Faculty of Applied Sciences,
Ukrainian Catholic University, 2026. Proposal: [`docs/proposal/proposal.pdf`](docs/proposal/proposal.pdf).

|                   |                                                                |
| ----------------- | -------------------------------------------------------------- |
| Team              | Andrii Kryvyi, Nikita Lenyk, Luka Konovalov                    |
| Mentor            | Marta Sumyk                                                    |
| Repository        | <https://github.com/draklowell/active-belief-world-model>      |
| Poster and slides | [`docs/poster/`](docs/poster/), [`docs/slides/`](docs/slides/) |

Contents: [Problem](#problem-and-motivation) · [Data](#data) · [Approach](#approach-and-pipeline) ·
[Results](#results) · [Reproduce](#how-to-run-and-reproduce) · [AI usage](#ai-usage) ·
[Contribution statement](#contribution-statement) · [Data and ethics](#data-and-ethics) ·
[Development](#development) · [License and citation](#license-and-citation)

## Problem and motivation

A computer-use agent (CUA) acts on a desktop through screenshots and GUI actions. One wrong
action can destroy earlier progress, and a screenshot does not show every relevant state, for
example a file that was already saved or a dialog that was already dismissed. A world model
helps by predicting the outcome of a candidate action before it runs. Existing world models for
CUAs either keep no history (CUWM, [arXiv 2602.17365](https://arxiv.org/abs/2602.17365)) or put
the full history into the context, which grows with the trajectory.

**Question.** Does a CUA on Ubuntu act better when its world model also conditions on a compact
text belief `b_t` about hidden state, updated after every step by a belief tracker?

- **Input:** a task instruction and the current screenshot `o_t`.
- **Output:** a GUI action, here chosen among several candidates using the world model's
  prediction of their outcome.
- **Success criterion:** the agent with a world model and a belief tracker
  beats both the plain agent and the world model without a belief on OSWorld.

The proposal asked seven questions, Q1 to Q7. The answers, each tied to a measured result, are in
[Results](#answers-to-the-proposal-questions).

## Data

Details, license and construction scripts are in [`data/README.md`](data/README.md).

| Item                 | Value                                                                                                                                               |
| -------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| Source               | AgentNet (`xlangai/AgentNet` @ `d76ee50`), Ubuntu trajectories, MIT license per the dataset card                                                    |
| Transitions          | 3,310 `(screenshot, action, next screenshot)` triples                                                                                               |
| Split                | 2,873 train, 98 validation, 339 test, split by trajectory                                                                                           |
| Text training split  | 2,698 transitions (T1, T2)                                                                                                                          |
| Image training split | 2,640 transitions (T3)                                                                                                                              |
| Labels               | A description `Δ_t` of the change, written by one teacher model, Qwen3.5-35B-A3B-FP8, with no filtering                                             |
| Export               | Hugging Face dataset `ABWM/agentnet-cuwm` @ `658d52d` (private)                                                                                     |
| Online benchmark     | OSWorld, `evaluation_examples/small.json`: 36 tasks across all ten domains, without the Google Drive and Google account tasks that need credentials |

**Label quality (audit A1, 48 random items, LLM raters, one rater per item).** 50% of labels are
fully correct, 42% partially correct and 8% incorrect. The main change is right in 96%, so the
offline evaluation scores the main change and reports agreement with the labels, not
correctness. No evaluation in this project uses human annotation.

## Approach and pipeline

The agent follows the proposal's factorization on top of CUWM.

```mermaid
flowchart LR
    task["Task g"] --> policy
    screen["Screenshot o_t"] --> policy
    belief["Belief b_t"] --> text_model
    screen --> text_model
    policy["Policy π<br/>Qwen3-VL-8B"] -- "N candidate actions" --> text_model
    text_model["Text world model π_θ<br/>predicts change Δ_t"] --> image_model
    text_model -- "text outcome" --> select
    image_model["Image world model π_ω<br/>FLUX.2-klein-4B + T3 LoRA"] -- "predicted screen" --> select
    select["Policy selects<br/>one candidate"] --> action["Executed action a_t"]
    action --> env["OSWorld VM"]
    env --> next_screen["Screenshot o_t+1"]
    next_screen --> tracker
    action --> tracker
    screen --> tracker
    belief --> tracker
    tracker["Belief tracker π_λ<br/>none, structured, evu"] --> belief
```

| Component                                              | Role                                                              | Model in the final grid                                                                                          |
| ------------------------------------------------------ | ----------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| Policy `π`                                             | Proposes candidate actions from `o_t` and the task, and picks one | Qwen3-VL-8B-Instruct @ `0c351dd`, also the plain baseline G0                                                     |
| Text world model `π_θ(Δ_t given o_t, â_t, b_t)`        | Predicts the change each candidate would cause                    | Base Qwen3-VL-8B. LoRA adapters T1 and T2 were compared offline only                                             |
| Image world model `π_ω(ô_t+1 given Δ_t, o_t)`          | Renders the predicted next screen                                 | FLUX.2-klein-4B @ `e7b7dc2` with the T3 LoRA                                                                     |
| Belief tracker `π_λ(b_t+1 given o_t, o_t+1, a_t, b_t)` | Keeps a text belief about state the screen does not show          | Qwen3-VL-8B, prompted: `structured` or `evu` (Estimate-Verify-Update). `freeform` was measured in E1 and dropped |
| Selection input                                        | What the policy sees about each candidate                         | `text`, `image`, or `image_text`                                                                                 |

**Own contribution versus existing components.** CUWM, OSWorld, AgentNet and the base models are
existing work. The belief tracker variants and their integration into the CUWM agent, the
teacher labeling and export pipeline, the SFT runs T1 to T3, the offline evaluations E1,
E1-SFT and V1, the experiment log and the OSWorld grid are this project's.

Code map: [`src/agents/`](src/agents/qwen3vl_cuwm/README.md) (agents),
[`src/world_models/`](src/world_models/README.md) (CUWM facade and backends),
[`src/belief/`](src/belief/README.md) (tracker and belief state),
[`src/transition_eval/`](src/transition_eval/README.md) (E1 and E1-SFT),
[`src/training/`](src/training/README.md) (LoRA training), [`src/inference_server/`](src/inference_server/README.md)
(GPU launcher).

## Results

All numbers are measured unless marked as inference. Seeds are 2026 everywhere. Confidence
intervals are 95% intervals from a bootstrap clustered by trajectory (offline experiments) or a
paired bootstrap over tasks (OSWorld). Each experiment ran once, so the intervals describe
sampling over items and not run-to-run variation.

### Headline

1. **The belief `b_t` is not used, by the base model or by a trained one.** Every paired CI
   against no history includes zero in E1 and E1-SFT.
2. **Supervised fine-tuning made `π_θ` worse.** T1 and T2 agree with the teacher labels
   less than the base model. For `π_ω`, T3 gives a small gain, concentrated in large
   screen changes.
3. **The OSWorld grid cannot separate any world-model cell from the plain agent.** All eight
   measured world-model cells are nominally below G0, and no paired test reaches `p < 0.05`.
   With 36 tasks, only differences of about 20 points are detectable, so the proposal's success
   criterion is not met and the result is unresolved, not evidence of no effect.

### E1: does `b_t` help the base `π_θ`?

339 test steps from 192 trajectories. Score: the Mistral-Small-3.2-24B judge compares the main
change of the prediction with the teacher label, in `{0, 0.5, 1}`. Qwen3-VL-8B is `π_θ`
and tracker, temperature 0.

| Condition                |   Mean | 95% CI           | Paired difference vs C0 [95% CI] |
| ------------------------ | -----: | ---------------- | -------------------------------- |
| C0 no history (baseline) | 0.7537 | [0.7139, 0.7928] |                                  |
| C1 last 4 steps          | 0.7552 | [0.7138, 0.7953] |                                  |
| C2 `b_t` `freeform`      | 0.7301 | [0.6856, 0.7744] | −0.0236 [−0.0559, +0.0077]       |
| C3 `b_t` `structured`    | 0.7552 | [0.7151, 0.7935] | +0.0015 [−0.0246, +0.0271]       |
| C4 `b_t` `evu`           | 0.7566 | [0.7121, 0.7991] | +0.0029 [−0.0262, +0.0307]       |

Controls: a label scored against itself gets 1.000, against a label from another trajectory
0.012. The tracker output was unparsed in 6.0% (`structured`) and 7.3% (`evu`) of updates.

### E1-SFT: the same test with the trained adapters

Same 339 items, cached `b_t`, judge and decoding. T1 is a text LoRA without `b_t` in training. T2
adds `b_t` to 50% of the training samples.

| Arm                              | Score | Paired difference [95% CI]                             |
| -------------------------------- | ----: | ------------------------------------------------------ |
| E1C0 base, no history (baseline) | 0.754 |                                                        |
| A1 T1, no history                | 0.560 | −0.193 [−0.240, −0.146] vs base, sign test p = 1.8e−15 |
| A2 T2, no history                | 0.586 | −0.168 [−0.217, −0.120] vs base                        |
| A3 T2 + `structured` `b_t`       | 0.566 | −0.019 [−0.056, +0.019] vs A2                          |
| A4 T2 + `evu` `b_t`              | 0.588 | +0.003 [−0.036, +0.042] vs A2                          |

28 to 32 predictions per arm hit the 1,024-token cap (base had none) and score 0. They account
for 41% of the points T1 lost. T2's validation loss differs by at most 0.0026 with or without
`b_t` (14 paired checkpoints). Inference, not measured: the adapters imitate the teacher's style,
including details a screenshot cannot show, which teacher-forced validation loss does not
penalize.

### V1: image world model, base versus T3

317 visual test items from 178 trajectories, FLUX.2-klein-4B with and without T3. MAE, lower is
better.

| Metric               |   Base |     T3 | Unedited input | T3 − base [95% CI]         |
| -------------------- | -----: | -----: | -------------: | -------------------------- |
| Changed-region MAE   | 0.2467 | 0.2330 |         0.2838 | −0.0138 [−0.0195, −0.0082] |
| Unchanged-region MAE | 0.0293 | 0.0357 |                | +0.0063 [+0.0040, +0.0089] |

The gain is narrow. T3 is better on only 162 of 317 items (sign test p = 0.74), and the mean gain
comes from the third of items with the largest changed region (−0.041). T3 was chosen under a
pre-registered rule.

### OSWorld grid G0 to G8

`small.json`, 36 tasks, 4 Docker environments, at most 15 steps, temperature 0, one run per cell.
Base `π_θ` in every cell, T3 in every image cell. Score is the mean per-task score. G0 is
the baseline.

|                | `π_λ` none           | `π_λ` `structured`                       | `π_λ` `evu`  |
| -------------- | -------------------- | ---------------------------------------- | ------------ |
| No world model | **G0 0.278 (10/36)** |                                          |              |
| Text           | G1 0.222 (8)         | G2 0.167 (6)                             | G3 0.222 (8) |
| Image (T3)     | G4 0.250 (9)         | G6 0.190 (6 + one partial score of 0.85) | G5 0.194 (7) |
| Image and text | G7 0.139 (5)         | G9 dropped                               | G8 0.222 (8) |

G9 (image and text with `structured`) was dropped when the Modal credit ran out.

Paired comparisons with G0 (exact McNemar test on per-task success, paired bootstrap of the score
difference with 20,000 resamples). Discordant counts the tasks only the first cell of the pair
solved, then the tasks only the second cell solved.

| Pair     | Score difference | 95% CI           | Discordant | McNemar p |
| -------- | ---------------: | ---------------- | ---------: | --------: |
| G1 vs G0 |           −0.056 | [−0.194, +0.083] |      2 / 4 |     0.688 |
| G2 vs G0 |           −0.111 | [−0.250, +0.000] |      1 / 5 |     0.219 |
| G3 vs G0 |           −0.056 | [−0.194, +0.083] |      2 / 4 |     0.688 |
| G4 vs G0 |           −0.028 | [−0.111, +0.056] |      1 / 2 |     1.000 |
| G5 vs G0 |           −0.083 | [−0.194, +0.028] |      1 / 4 |     0.375 |
| G6 vs G0 |           −0.088 | [−0.250, +0.071] |      2 / 6 |     0.289 |
| G7 vs G0 |           −0.139 | [−0.250, −0.028] |      0 / 5 |     0.062 |
| G8 vs G0 |           −0.056 | [−0.194, +0.083] |      2 / 4 |     0.688 |

Eight more paired comparisons isolate the belief and the selection input. None is significant,
for example G6 vs G5 (`structured` vs `evu`, image) −0.004, p = 1.000. G8 vs G7 (`evu`, image and text held
fixed) +0.083, p = 0.375. G5 vs G4 −0.056, p = 0.625. G6 vs G4 −0.060, p = 0.375.

G7 vs G0 is the closest to significance. Its bootstrap CI excludes zero, but it rests on 5
discordant tasks, the exact test gives p = 0.0625, and it is one of 16 comparisons. G8, which
differs from G7 only by the belief, scored 8/36. We report it as not significant.

**Power.** With 36 paired tasks, an exact test needs at least 6 discordant tasks all in one
direction to reach `p < 0.05`, about 17 points. The text and image gaps measured here are 0 to
14 points.

**Cost and behavior.** More than one candidate reached the world model in 47.6 to 59.3% of
steps, so the world model had room to act. The tracker's step-0 initialization was unparsed in 19
to 31% of tasks that used a tracker (7 to 11 of 36 per cell). A world-model step took 46 to 91 s
against 6.3 s for the plain agent (different Modal accounts and containers, so not strictly
comparable).

### Answers to the proposal questions

| Q   | Commitment                                  | Answer (measured)                                                                                               |
| --- | ------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| Q1  | Context that preserves latent state         | No measurable effect of `b_t` on `π_θ`, base (E1) or trained (E1-SFT)                                           |
| Q2  | Build `π_θ`, `π_ω`, `π_λ` on CUWM           | Built and run end to end in 9 OSWorld cells                                                                     |
| Q3  | `π_λ ∈` {none, single VLM, EVU}             | `structured` and `evu` tie with none offline and online (G1 to G8)                                              |
| Q4  | SFT of `π_θ` and `π_ω` on labeled AgentNet  | `π_θ`: agreement drops by 0.17 to 0.19. `π_ω`: small gain in changed regions, a small loss in unchanged regions |
| Q5  | RL for `π_θ`, prompt tuning or RL for `π_λ` | RL not done (team decision, 2026-12-12). `π_λ`: three prompt designs compared offline                           |
| Q6  | OSWorld success of the 3 × 3 grid           | Not met on `small.json`. Underpowered                                                                           |
| Q7  | Labels by weak labeling with filtering      | Weak labels used unfiltered, noise measured (A1)                                                                |

### Conclusion

This is a negative or unresolved result, and the course accepts it as a result. The evidence we
measured: the belief did not change the agreement of `π_θ` with the labels, SFT lowered it,
and the OSWorld grid is too small to resolve differences under about 20 points. Inferences, not
measured: the screenshot already shows most of what next-state prediction needs, so `b_t` helps
only when the screen hides the relevant state and hurts when it carries stale state (E1 case
studies, a few paired examples); and an effect of a few points would be invisible in 36 tasks.

### Deviations from the proposal

- Qwen3-VL-8B for the policy, `π_θ` and `π_λ`, FLUX.2-klein-4B for `π_ω` (the
  proposal left the backbones open).
- 3,310 Ubuntu transitions from AgentNet, no GUI-360. Weak labels used unfiltered, because the
  export has no quality field.
- No RL for `π_θ`. `π_λ` uses prompt design only.
- Base `π_θ` in the grid, because T1 and T2 scored below base offline.
- `small.json` (36 tasks) instead of the 369 OSWorld tasks. Eight of nine grid cells, G9 dropped.

### Limitations

- **Underpowered grid:** one run per cell on 36 tasks. Gaps of 1 to 14 points are unresolved.
- **Weak labels and a model judge:** E1 and E1-SFT report agreement with noisy teacher labels
  scored by a model, not correctness.
- **Tracker reliability:** 19 to 31% of grid tasks start with an empty belief because the
  initialization was unparsed, so a belief effect had fewer chances to show.
- **One `π_θ` online:** trained text adapters were not tested on OSWorld.
- **Infrastructure:** cells ran on different Modal accounts, through two host outages. Interrupted
  tasks were rerun from scratch, so scores are unaffected, but step times are not comparable.
- **E1-SFT decoding:** the repetition penalty (1.05) differs from training validation, an untested
  explanation for part of the truncation.

## How to run and reproduce

### Install

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) 0.13.0 or newer and the
native build tools for your OS (Ubuntu: `build-essential pkg-config libjpeg-dev zlib1g-dev libfreetype6-dev`; Apple silicon macOS 14 or newer: Xcode Command Line Tools and
`brew install pkg-config jpeg zlib freetype`). Then:

```bash
git clone git@github.com:draklowell/active-belief-world-model.git
cd active-belief-world-model
make setup        # uv python install 3.14, uv sync, pre-commit install
```

Python 3.14 is required (`.python-version`). Do not substitute an older version if a dependency
fails to build. OSWorld evaluator bounds (NumPy, Pillow, pandas) are explained in
[`docs/dependency-compatibility.md`](docs/dependency-compatibility.md). `pyproject.toml` and
`uv.lock` are the source of truth for dependencies: `uv add <package>`, `uv lock --check`,
`uv sync --locked`.

### Reproduce a key number

The E1-SFT headline, T1 against the base model (−0.193 [−0.240, −0.146], sign test p = 1.8e−15),
is recomputed from stored per-item predictions and judgments on the CPU in a few seconds:

```bash
uv run python scripts/compare_sft_cells.py \
  --base <E1 run dir> --cell t1=<T1 run dir> --cell t2=<T2 run dir> \
  --output-dir <output dir>
```

`<E1 run dir>`, `<T1 run dir>` and `<T2 run dir>` each hold `predictions.jsonl` and
`judgments.jsonl` of the 339 test items. The run directories are not committed (see
[`data/README.md`](data/README.md)). They are produced by the E1 and E1-SFT runs
([`src/transition_eval/README.md`](src/transition_eval/README.md)) or taken from the [results archive](https://drive.google.com/drive/folders/1Cnd33X2aRV31hYv_PSosSJkj4BiJXUUd?usp=drive_link).
In `cells.csv` of the output, cell `A1` has mean 0.560 [0.514, 0.609] and `E1C0` 0.754 [0.714, 0.793]. In `compare.csv`,
the row `A1 - E1C0` on `all` has mean −0.193, CI [−0.240, −0.146] and p 1.8e−15. We ran this command
on the stored run directories and these values appeared. The bootstrap uses seed 2026 and 10,000
resamples from `config/transition-quality-sft-t2.toml`.

Without any stored results, `uv run pytest tests/test_sft_comparison.py tests/test_transition_eval.py` checks the statistics and comparison code on fixtures (32 tests
passed when we ran it).

### Run the OSWorld benchmark

The plain Qwen3-VL agent and the CUWM agents run against one inference server. Set
`INFERENCE_SERVER_API_KEY` in `.env` (never commit it), then launch the VLM and the image editing
model on a GPU backend (see [the inference server README](src/inference_server/README.md)):

```bash
uv run python scripts/host_inference_server.py --backend modal   # or kaggle, colab, vastai
```

Copy the logged `OPENAI_BASE_URL` and `IMAGE_BASE_URL` into `.env`, with `OPENAI_API_KEY` and
`IMAGE_API_KEY` set to the server key, and run an agent in a second shell:

```bash
uv run python scripts/benchmark.py \
  --agent-path agents.qwen3vl.Qwen3VLAgent \
  --agent-config config/agent-qwen3vl.toml \
  --tasks evaluation_examples/small.json --inference-backend modal \
  --experiment-name qwen3vl --experiment-tags agent=qwen3vl
```

Grid cells use `agents.qwen3vl_cuwm.Qwen3VLCUWMAgent` with these configs. The image cells need
the T3 adapter served by `config/cuwm-vllm-omni-t3.toml`.

| Cell | Agent config                                           |
| ---- | ------------------------------------------------------ |
| G0   | `config/agent-qwen3vl.toml`                            |
| G1   | `config/agent-qwen3vl-cuwm-text.toml`                  |
| G2   | `config/agent-qwen3vl-belief-structured-text.toml`     |
| G3   | `config/agent-qwen3vl-belief-evu-text.toml`            |
| G4   | `config/agent-qwen3vl-cuwm-image-t3.toml`              |
| G5   | `config/agent-qwen3vl-belief-evu-image-t3.toml`        |
| G6   | `config/agent-qwen3vl-belief-structured-image-t3.toml` |
| G7   | `config/agent-qwen3vl-cuwm-image-text-t3.toml`         |
| G8   | `config/agent-qwen3vl-belief-evu-image-text-t3.toml`   |

`small.json` holds 36 tasks across all ten domains. It and `test_nogdrive.json` (361 tasks, for a
full run) leave out the Google Drive and Google account tasks of `test_all.json`. A CUWM step
requests several image edits, so a CUWM run takes several times longer than the plain agent. To
rerun the failed and unstarted tasks of an interrupted run, repeat its command with
`--resume .artifacts/experiments/<experiment folder>`. Resuming requires the original agent,
configuration, settings, tags, task manifest and inference deployment. Requests retry connection
errors, rate limits and `5xx` responses for up to 20 minutes, and a task that still errors is
recorded as failed.

Each run writes `experiment.json`, `summary.json`, per-task `task.json`, `spans.jsonl` and a
screen recording to `.artifacts/experiments/<experiment>/`. `average_score` in `summary.json`
is the mean over all tasks of the manifest, with failed and never-run tasks scored 0, so a
partial run is never reported as a higher success rate. Every model request span records its
role (`policy`, `cuwm_text`, `cuwm_image`, `belief`), model, seconds and token usage, and belief
runs add a `belief` span per step. With `--inference-backend`, the run also estimates a lower
bound of the GPU cost (see [GPU cost estimate](src/inference_server/README.md#gpu-cost-estimate)).

### Other pipelines

| Pipeline                            | Entry point                                                                                                                          | Documentation                                                                             |
| ----------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------- |
| Download AgentNet                   | `scripts/download_agentnet.py`, `scripts/download_agentnet_images.py`                                                                | [`data/README.md`](data/README.md)                                                        |
| Build, label and export transitions | `scripts/build_cuwm_transitions.py`, `scripts/label_cuwm_transitions.py`, `scripts/export_cuwm_dataset.py`                           | [`data/README.md`](data/README.md)                                                        |
| LoRA training (T1, T2, T3)          | `scripts/train_textual.py`, `scripts/train_visual.py`, `notebooks/04_cuwm_textual_lora.ipynb`, `notebooks/05_cuwm_visual_lora.ipynb` | [`src/training/README.md`](src/training/README.md)                                        |
| E1 and E1-SFT                       | `scripts/evaluate_transition_quality.py`, `scripts/analyze_transition_quality.py`, `notebooks/07_e1_sft_colab.ipynb`                 | [`src/transition_eval/README.md`](src/transition_eval/README.md)                          |
| V1                                  | `scripts/evaluate_visual.py`, `scripts/compare_visual_conditions.py`                                                                 | [`src/training/README.md`](src/training/README.md), `notebooks/05_cuwm_visual_lora.ipynb` |

GPU runs (OSWorld, training, E1 and E1-SFT, V1) need paid GPU hosts such as Modal, Colab or
Vast.ai and are not run by `pytest`.

### Reproducibility

Perfect reproducibility is not possible here. OSWorld tasks run in a virtual machine with live
applications, and timing, rendering, network access and application state add randomness, so two
runs of one task can diverge even with identical model inputs. We reduce the variation where we
control it: seed 2026 for diffusion and for offline experiments (for example `seed = 2026` in
`config/cuwm.toml`), deterministic decoding (`temperature = 0.0`) for the VLMs as set in
`config/`, and pinned dependencies and model revisions. Seeded sampling is repeatable only within
a fixed server runtime and hardware. Treat one OSWorld run as one sample.

## AI usage

Two AI coding agents were used in the same way: Claude Code (Anthropic) and OpenAI Codex. A team
member gave each task, read the result and opened the pull request under their own account.

**What the agents did**

| Work          | How the agents were used                                                                                                                                       |
| ------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Code          | Wrote and refactored the agents, the world model facade, the belief tracker, the data, training and evaluation scripts and their tests from a task description |
| Experiments   | Drafted experiment plans, launched OSWorld, E1, E1-SFT and V1 runs after a team member approved them, and monitored the runs                                   |
| Documentation | Drafted the READMEs, the data card, experiment reports and this README                                                                                         |

**Harness**

- **Shared instructions.** [`AGENTS.md`](AGENTS.md), read by both agents, fixes the workflow
  (inspect before changing, smallest coherent change, `uv` only), the Python, configuration and
  prompt conventions, and the experiment rules: seed 2026, fixed splits, no leakage, no invented
  or unmeasured results. It forbids staging, committing or pushing unless asked, and running GPU,
  training or other expensive notebooks without authorization.
- **Skills.** [`.agents/skills/`](.agents/skills/), linked into `.claude/skills/` so both agents
  load the same files. `benchmark` runs OSWorld on the remote host and Modal: it keeps the API
  keys on the local machine, requires an approved written plan before every full run, and
  reports only measured values. `experimental-design`, adapted from K-Dense AI's
  `scientific-agent-skills`, plans hypotheses, baselines, pairing and power before a run.
- **Local checks.** Pre-commit hooks run `black`, `isort`, `flake8`, `ty`, `mdformat`, and checks
  for private keys, large files, merge conflicts and whitespace. `AGENTS.md` requires the agent
  to run `isort`, `black`, `flake8`, `ty` and `pytest` after Python changes and never to report
  a check as passed without running it.
- **CI.** GitHub Actions runs a `lint` job (`flake8`, `black --check`, `isort --check`, `ty`,
  `mdformat --check`) and then a `tests` job with the CPU `pytest` suite, on every pull request
  and push to `main`.
- **Review.** Every change reaches `main` through a pull request reviewed by a teammate
  ([`docs/CONTRIBUTING.md`](docs/CONTRIBUTING.md)). All 43 merged pull requests have an approving
  review (checked 2026-12-15).

**How results were checked**

- **Code:** the local checks, CI and review above. Statistics and comparison code is tested on
  fixtures with known answers.
- **Numbers:** every reported number comes from stored run outputs. The headline E1-SFT number was
  recomputed from them ([Reproduce a key number](#reproduce-a-key-number)). E1 controls check the
  judge: a label scored against itself gets 1.000, against another trajectory's label 0.012.
- **Claims:** this README separates measured results from inferences and marks the latter.

## Contribution statement

- **Andrii Kryvyi:** OSWorld benchmark setup and inference infrastructure, the CUWM agent
  integration with Qwen3-VL.
- **Nikita Lenyk:** modular CUWM inference and prompts, LoRA training and Colab training
  workflows, CI and tooling.
- **Luka Konovalov:** AgentNet exploratory analysis, the teacher labeling and export pipeline for
  the CUWM transitions.

## Data and ethics

License, provenance and construction of the data are in [`data/README.md`](data/README.md). API
keys and tokens live in `.env`, are read through `decouple` and are never committed. Raw data is
gitignored and not in the repository.

- **Personal data.** AgentNet screenshots come from annotators' own computers, recorded with
  signed consent and a privacy protection process of the AgentNet authors. This project did not
  screen them again, so screenshots and labels can still show personal data. The export stays
  private.
- **Collection.** Nothing was scraped. AgentNet was downloaded from the Hugging Face Hub at a
  pinned revision, and its prohibited uses (unlawful, harmful, infringing or privacy-violating
  use) apply.
- **License.** The labels and `ABWM/agentnet-cuwm` are derived from AgentNet and stay under its
  MIT license. The teacher, Qwen3.5-35B-A3B-FP8, is Apache 2.0.
- **Risks of a computer-use agent.** Our agents act only in OSWorld virtual machines. On a real
  desktop, an agent can take irreversible actions, sends every screenshot to its inference
  server, and can be steered by text on the screen.

Details: [personal data](data/README.md#personal-data),
[collection and terms of use](data/README.md#collection-and-terms-of-use),
[license of derived data](data/README.md#license-of-derived-data) and
[risks](data/README.md#risks-of-applying-a-computer-use-agent).

## Development

```bash
uv run flake8 src/ scripts/ tests/ app/       # CI runs flake8, black --check and isort --check
uv run black src/ scripts/ tests/ app/ && uv run isort src/ scripts/ tests/ app/
uv run ty check                                # type check
uv run pytest                                  # full test suite (CPU)
uv run pre-commit run --all-files              # all hooks
uv run jupyter lab notebooks/                  # notebooks, see notebooks/README.md
```

GitHub Actions runs `lint` first, then the pytest suite in a separate `tests` job. Contribution
workflow, branches and commit conventions: [`docs/CONTRIBUTING.md`](docs/CONTRIBUTING.md).
Project conventions: [`AGENTS.md`](AGENTS.md). Do not rerun GPU or training notebooks without
authorization and suitable compute ([`notebooks/README.md`](notebooks/README.md)).

```
.
├── src/                  # agents/, world_models/, belief/, transition_eval/, training/, inference_server/
├── scripts/              # benchmark, inference server, data, training and evaluation scripts
├── notebooks/            # research notebooks
├── tests/                # pytest suite
├── config/               # agent, world model, tracker, training and server configurations
├── data/                 # raw data NOT committed; data/README.md (data card) IS
├── results/              # experiment results
├── evaluation_examples/  # OSWorld task definitions
├── docs/                 # proposal, poster, slides, supporting docs
├── docker/               # inference server container
└── app/                  # placeholder results viewer
```

## License and citation

The MIT license at the repository root does not cover third party data or benchmark files.

| Component                                   | License                                                                                                                                                    |
| ------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Code (this repo)                            | MIT, see [`LICENSE`](LICENSE)                                                                                                                              |
| `evaluation_examples/` (OSWorld task files) | Apache 2.0, see [`evaluation_examples/LICENSE`](evaluation_examples/LICENSE). Attribute [OSWorld](https://github.com/xlang-ai/OSWorld) when redistributing |
| AgentNet data (downloaded, not committed)   | MIT per the dataset card, see [`data/README.md`](data/README.md). Cite the AgentNet paper                                                                  |

To cite this project, see [`CITATION.cff`](CITATION.cff). Key references: CUWM
([arXiv 2602.17365](https://arxiv.org/abs/2602.17365)), AgentNet and OpenCUA
([arXiv 2508.09123](https://arxiv.org/abs/2508.09123)), OSWorld
([arXiv 2404.07972](https://arxiv.org/abs/2404.07972)), Estimate-Verify-Update
([arXiv 2604.17252](https://arxiv.org/abs/2604.17252)). The full list is in the proposal.
