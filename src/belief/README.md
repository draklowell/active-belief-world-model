# Active belief state

This package gives the Qwen3-VL CUWM agent an explicit, recursively updated belief about the
parts of the desktop that a screenshot does not show. It implements stages 01 to 03 of the
roadmap in the Active Belief State research and architecture design: a free-form tracker,
a structured tracker with delta updates, and Estimate-Verify-Update (EVU). No model is
trained; every stage prompts the served Qwen3-VL model.

## Notation

The symbols extend the [agent notation](../agents/qwen3vl_cuwm/README.md#notation).

| Symbol                                 | Meaning                                                                   |
| -------------------------------------- | ------------------------------------------------------------------------- |
| `s(t)`                                 | Screenshot at step `t`, a partial observation of the environment state    |
| `x(t)`                                 | Full environment state, visible part and latent part                      |
| `a(t)`, `a_i(t)`                       | Executed action and candidate action `i` at step `t`                      |
| `Δ_i(t)`, `Δ(t)`                       | Predicted transition of `a_i(t)`, and of the executed `a(t)`              |
| `b(t)`                                 | Approximate semantic belief after observing `s(t)`                        |
| `c_i = (e_i, k_i, v_i, u_i, τ_i, E_i)` | Claim: entity, attribute, value, certainty, step of last update, evidence |
| `v(t+1)`                               | Verification of `Δ(t)` against `s(t)` and `s(t+1)`                        |
| `g`, `N`, `K`                          | Task instruction, number of candidates, history length                    |

## Formulation

A screenshot agent acts in a POMDP: `s(t)` is a projection of `x(t)`, whose latent part holds
clipboard contents, unsaved changes, background windows, file system changes, selections,
settings, and pending operations. Two identical screenshots can precede different outcomes of
the same action, so `P(s(t+1) | s(t), a(t), history) != P(s(t+1) | s(t), a(t))`.

The exact belief `P(x(t) | history)` is intractable for a real operating system. The tracker
instead keeps an approximate semantic belief `b(t) = {c_1, ..., c_n}`. A `Claim` holds
`(e_i, k_i, v_i, u_i)`, and its `Evidence` holds `τ_i` with the evidence source and
description. Certainty takes four levels instead of uncalibrated probabilities:

| Certainty   | Meaning                                |
| ----------- | -------------------------------------- |
| `certain`   | Directly visible or strongly confirmed |
| `likely`    | Well-founded indirect inference        |
| `uncertain` | Weak or conflicting evidence           |
| `unknown`   | Information is missing                 |

Evidence sources are `observation`, `executed_action` (an effect that a screenshot cannot
show), and `verification` (a predicted change that the screenshots confirm). The belief
describes the environment, not task progress, so a world model conditioned on it does not
predict an outcome only because it matches the goal.

## Agent integration

With `belief_config` set, the agent in [`agents/qwen3vl_cuwm.py`](../agents/qwen3vl_cuwm.py)
runs this step:

1. Policy: `{a_i(t)} for i = 1..N ~ P({a} | s(t), b(t), g)`, with the last `K` steps when
   `history_n > 0`.
2. Textual world model: `Δ_i(t) ~ P(Δ | s(t), a_i(t), b(t))`.
3. Visual world model: `s_i(t+1) ~ P(s | s(t), Δ_i(t))`, without the belief.
4. Selection: `a(t)` is the candidate the policy selects from `g`, `b(t)`, `s(t)`, and the
   predicted screenshots.
5. Belief update: `b(t+1) = U(b(t), s(t), a(t), s(t+1), Δ(t))`.

`Agent.predict` is called before an action is executed, so the update for `a(t)` runs at the
start of the next `predict`, when `s(t+1)` is available:

1. The first step of a task initializes `b(0)` from `s(0)` and `g`.
2. A later step updates the belief with the pending `ExecutedTransition`: the screenshot the
   action was executed on, the tool call, its description, and `Δ(t)` of the selected
   candidate.
3. The belief is rendered once and passed to the policy prompts, to every CUWM textual
   prediction, or to both, as selected by `belief_targets`. The image-editing prompt is
   unchanged.
4. All `N` candidates are simulated with the same `b(t)`. `BeliefState` is frozen, and only a
   real transition reaches `BeliefTracker.update`, so hypothetical actions cannot contaminate
   the belief.
5. After a selection, the executed action is stored as the pending transition. A step whose
   candidates or selection cannot be parsed executes nothing and stores none, so the next
   step keeps the belief.

`reset` clears the belief and the pending transition. The step trace in the experiment log
gains `belief`, the belief used for the step, and `belief_update`, the raw responses and, in
EVU mode, the verification. Every step also records b_t as a `belief` span in `spans.jsonl`,
with the tracker `mode`, `step`, `claims`, and `text` as outputs, and the tracker's model
requests as `chat_completion` spans with the `belief` role nested inside it.

## Modes

| Mode         | Roadmap stage  | Update                                                                                             | Requests per update |
| ------------ | -------------- | -------------------------------------------------------------------------------------------------- | ------------------- |
| `freeform`   | 01, approach A | `b(t+1) = f(b(t), s(t), a(t), s(t+1))` rewrites a text paragraph                                   | 1                   |
| `structured` | 02, approach B | The VLM returns `upsert` and `invalidate` operations that Python validates and applies             | 1                   |
| `evu`        | 03, approach C | `v(t+1) = V(s(t), a(t), Δ(t), s(t+1))`, then `b(t+1) = apply(b(t), U(v(t+1), b(t), s(t), s(t+1)))` | 2                   |

Every mode sends both screenshots, the prior belief, and the executed action, so `structured`
and `evu` differ only by the verification. EVU reuses the CUWM prediction of the executed
action as its Estimate step. The verifier classifies changes as confirmed, contradicted,
unobservable, or unexpected; unobservable changes, such as clipboard contents, are not
treated as failures.

`upsert` adds a claim or replaces the claim with the same entity and attribute. `invalidate`
keeps the claim as an explicit gap with a null value and `unknown` certainty. Evidence steps
are stamped by Python, not by the model.

An executed action without a world-model prediction, because the step had one candidate or
the agent's `selection_input` runs no world model, is not verified: the EVU mode updates it
as the `structured` mode does. A response that fails JSON or schema validation is logged,
recorded in the trace, and leaves the prior belief unchanged. An invalid initialization starts from an empty belief, and an
invalid EVU verification skips the update of that step.

## Configuration

The agent options are documented in the
[agent README](../agents/qwen3vl_cuwm/README.md#configuration): `belief_config` names the
belief TOML file, and `belief_targets` lists the conditioned components. The belief TOML file
configures the tracker at its root:

| Key           | Default            | Meaning                                                  |
| ------------- | ------------------ | -------------------------------------------------------- |
| `mode`        | required           | `freeform`, `structured`, or `evu`                       |
| `model`       | required           | Served model name: the base model or a LoRA adapter name |
| `max_tokens`  | `512`              | Maximum generated tokens per tracker request             |
| `temperature` | `0.0`              | Sampling temperature                                     |
| `base_url`    | `OPENAI_BASE_URL`  | OpenAI-compatible endpoint                               |
| `api_key_env` | `"OPENAI_API_KEY"` | Environment variable holding the API key                 |
| `timeout`     | `120.0`            | Request timeout in seconds                               |

[`config/belief.toml`](../../config/belief.toml) uses EVU with the base `qwen3-vl` model and
`max_tokens = 4096`. The CUWM text stage truncated at 512 tokens in the baseline run, and at
2048 tokens the E1 replay left 6.0% of `structured` and 7.3% of `evu` updates unparsed.

### Raw models and LoRA adapters

Both agent configurations use the benchmark models, Qwen3-VL-8B-Instruct on vLLM and
FLUX.2-klein-4B on vLLM-Omni:

| Agent configuration                                                             | CUWM configuration         | Server configuration         |
| ------------------------------------------------------------------------------- | -------------------------- | ---------------------------- |
| [`agent-qwen3vl-belief.toml`](../../config/agent-qwen3vl-belief.toml)           | `cuwm-vllm-omni.toml`      | `inference-server.toml`      |
| [`agent-qwen3vl-belief-lora.toml`](../../config/agent-qwen3vl-belief-lora.toml) | `cuwm-vllm-omni-lora.toml` | `inference-server-lora.toml` |

The two adapters use one mechanism each. The text adapter is registered at vLLM startup next
to the base model, under the name `qwen3-vl-cuwm`, and CUWM's textual stage requests it by
that name. The image adapter is selected per request: `lora_path` of `[image_model]` is sent
as the `lora` form field of every edit, and the diffusion server starts without LoRA flags,
because vLLM-Omni deactivates adapters for requests that do not name one. vLLM downloads a
Hugging Face repository given as an adapter path. The
[training handoff](../training/README.md#export-and-handoff) generates the same setup for
trained adapters.

> [!important]
> No adapter has been trained yet. The training configurations target Qwen3-VL-8B-Instruct
> and FLUX.2-klein-4B, the visual adapter being trained on FLUX.2-klein-base-4B. Replace the
> `PLACEHOLDER/...` adapter paths in `config/inference-server-lora.toml` and
> `config/cuwm-vllm-omni-lora.toml` with real adapters before serving. The text adapter rank
> must not exceed `max_lora_rank`.

The tracker and the policy use the base model by default. To run the tracker on an adapter,
set `model` in the belief TOML to `qwen3-vl-cuwm` or to another served adapter, such as
`qwen3-vl-belief` added to `vlm.lora_modules`. Several adapters in one batch need
`--max-loras` in `vlm.extra_args`.

## Experiments

The configuration keys reproduce the rows of Experiment 1 and the cells of Experiment 2 of the
design, with `history_n` for the history axis:

| ID  | Method               | `history_n` | `belief_config` | `mode`       |
| --- | -------------------- | ----------- | --------------- | ------------ |
| B00 | Stateless CUWM       | `0`         | omitted         |              |
| B01 | Existing CUWM agent  | `4`         | omitted         |              |
| B03 | Free-form belief WM  | `0`         | set             | `freeform`   |
| B04 | Structured belief WM | `0`         | set             | `structured` |
| B05 | EVU belief WM        | `0`         | set             | `evu`        |
| B06 | Hybrid               | `4`         | set             | `evu`        |

| `belief_targets`            | Experiment 2 cell  |
| --------------------------- | ------------------ |
| `[]`, or no `belief_config` | Baseline           |
| `["policy"]`                | Policy-only belief |
| `["world_model"]`           | WM-only belief     |
| `["policy", "world_model"]` | Full active belief |

`belief_targets = []` still runs the tracker, which measures its cost without using it.
Copy an agent configuration and change these keys for each row. The shipped configurations
correspond to B06 with the full active belief.

## Limitations

- B02, a world model conditioned on the raw history, is not implemented.
- The offline hidden-state transition benchmark (Experiment 3) is not implemented, so the
  hypotheses H1 (predictive sufficiency), H2 (active correction), and H3 (context efficiency)
  are untested. No OSWorld result with a belief exists yet.
- EVU adds two VLM requests per step and the other modes add one, on top of the two policy
  requests and the `N` textual and `N` visual world-model requests. The rendered belief also
  grows the policy and transition prompts.
- A CUWM text adapter trained without the belief block sees a prompt outside its training
  distribution when `world_model` is in `belief_targets`.
- The tracker cannot observe execution errors of the environment runner; a failed action
  appears only as a contradicted or missing change in the next screenshot.
- The certainty levels are labels chosen by the model, not calibrated probabilities.

## Files

| File                                                        | Purpose                                                     |
| ----------------------------------------------------------- | ----------------------------------------------------------- |
| `state.py`                                                  | `Claim`, `Evidence`, `BeliefState`, schemas, delta updates  |
| `tracker.py`                                                | `BeliefTracker` modes, `ExecutedTransition`, JSON parsing   |
| `config.py`                                                 | TOML loading and tracker construction                       |
| [`prompts/templates/belief/`](../prompts/templates/belief/) | Initialization, update, verification, and rendering prompts |
