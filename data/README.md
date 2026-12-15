# data/

Data card for the datasets used in this project. Raw data is not committed: `data/raw/*`,
`data/interim/*` and `data/processed/*` are gitignored, and only this file and the
`.gitkeep` placeholders are tracked.

## AgentNet

**AgentNet** (`xlangai/AgentNet` on Hugging Face), a dataset of computer-use trajectories
with annotations and screenshots. The full dataset is about 200 GB, almost all of it split
zip archives of screenshots, so this project fetches only parts of it.

- Hugging Face page: <https://huggingface.co/datasets/xlangai/AgentNet>
- License: MIT, as stated on the Hugging Face dataset card (checked 2026-10-23). Raw data is
  not committed, and the dataset's own terms apply to anything derived from it.
- Citation: arXiv 2508.09123, listed on the dataset card.

## How to get it

```bash
uv run python scripts/download_agentnet.py
uv run python scripts/download_agentnet_images.py
```

`download_agentnet.py` fetches the JSONL annotation subsets into `data/raw/agentnet/` and
records the resolved dataset commit in `data/raw/agentnet/REVISION.txt`, so every subset comes
from one snapshot. Subsets and approximate sizes: `meta` 19 MB, `ubuntu` 282 MB, `win_mac`
1.4 GB.

`download_agentnet_images.py` fetches screenshots for a seeded, domain stratified sample of
ubuntu tasks using HTTP range requests against the pinned revision, verifies every image with
CRC32, and writes `data/raw/agentnet/ubuntu_images_manifest.csv` with sha256 digests.

## CUWM transitions

CUWM is trained on transitions `(s_t, a_t, s_t+1)`: a screenshot, the action taken on it, and
the screenshot that follows. `scripts/build_cuwm_transitions.py` builds them from the pinned
ubuntu JSONL and the screenshot archive index, both under `data/raw/agentnet/`, without
downloading screenshots. It then draws the sample that receives textual transition labels:

```bash
uv run python scripts/build_cuwm_transitions.py --config config/cuwm-data.toml
uv run python scripts/download_agentnet_images.py \
  --transitions data/interim/cuwm/sample.parquet \
  --manifest data/interim/cuwm/images_manifest.csv
```

The second command fetches the current and next screenshots of every sampled transition into
`data/raw/agentnet/images/`. With the supplied configuration that is 6,436 screenshots, about
5.8 GB compressed.

### Configuration

`config/cuwm-data.toml` holds every option. All keys are required.

| Key                 | Supplied value                        | Meaning                                                            |
| ------------------- | ------------------------------------- | ------------------------------------------------------------------ |
| `seed`              | `2026`                                | Seed of the split and sample shuffles                              |
| `osworld_tasks`     | `"evaluation_examples/test_all.json"` | OSWorld 1.0 manifest checked for overlap                           |
| `overlap_threshold` | `0.8`                                 | Minimum content-token containment of a near copy                   |
| `output_dir`        | `"data/interim/cuwm"`                 | Directory of the outputs                                           |
| `[split_fractions]` | `train`, `validation`, `test`         | Ordered share of instruction groups per split, sum 1               |
| `[sample_sizes]`    | 2,876, 98 and 339                     | Transitions to sample per split, same names as `[split_fractions]` |
| `[domain_weights]`  | One weight per AgentNet domain        | Relative share of each domain in every split's sample              |

The sample sizes are the training, validation and test sizes of the CUWM paper (Guan et al.,
Table 6). The domain weights are the task counts of the OSWorld 1.0 `test_all.json` manifest for
the ten application domains. `infeasible` and `error_correction` have no OSWorld domain and
receive the weight 26, the number of OSWorld 1.0 tasks in `test_infeasible.json`. A domain
without a weight is not sampled.

### Construction

1. **Pairing.** Each step forms a transition with the step whose `index` follows directly.

2. **Actions.** The AgentNet `code` is parsed with `ast`, never executed, and converted to the
   tool call the Qwen3-VL CUWM agent predicts and passes to CUWM, named after the action,
   for example `{"name": "left_click", "arguments": {"coordinate": [44, 117]}}`. Coordinates are
   fractions of the screen and become `round(fraction * 999)`, the inverse of the agent's
   `adjust_coordinates`. Every converted action must pass the agent's option schema,
   `build_option_schema`, with the AgentNet `action` text as the description.

   | AgentNet code                         | Tool call `name` and `arguments`               |
   | ------------------------------------- | ---------------------------------------------- |
   | `pyautogui.click(x, y)`               | `left_click` with `coordinate`                 |
   | `pyautogui.doubleClick(x, y)`         | `double_click` with `coordinate`               |
   | `pyautogui.rightClick(x, y)`          | `right_click` with `coordinate`                |
   | `pyautogui.moveTo(x, y)`              | `mouse_move` with `coordinate`                 |
   | `pyautogui.write(message)`            | `type` with `text`                             |
   | `pyautogui.press(key)`                | `key` with `keys = [key]`                      |
   | `pyautogui.hotkey(keys)`              | `key` with `keys`                              |
   | `moveTo` calls, then `scroll` calls   | `scroll`, last `coordinate`, summed `pixels`   |
   | `computer.wait()`                     | `wait`                                         |
   | `computer.terminate(status)`          | `terminate` with `status`                      |
   | `moveTo` then `dragTo`, `tripleClick` | Unsupported, no equivalent in the action space |

   A `left_click_drag` only names its end point and starts at the current cursor, which in
   AgentNet is not at the drag start, so drags are excluded. Scroll amounts are copied
   unchanged because both AgentNet and the agent pass them directly to `pyautogui.scroll`.

3. **Exclusions.** Each step receives the first matching reason in this order, or none when it
   is eligible: `osworld_overlap`, `last_step`, `non_consecutive_index`, `missing_image` (absent
   from the archive index), `unsupported_action`, `invalid_action`, `terminate`,
   `unchanged_screenshot` (equal CRC32 and size of both screenshots), and `duplicate_transition`
   (the screenshot and action of an earlier eligible transition).

4. **OSWorld overlap.** Instructions are normalized (NFKC, lowercase, a leading `TaskN:` prefix
   removed, punctuation dropped). An AgentNet task overlaps when any of `instruction`,
   `natural_language_task` or `actual_task` equals an OSWorld 1.0 instruction, contains one of at
   least 30 characters verbatim, or contains at least `overlap_threshold` of its content tokens
   (words outside a stopword list, at least three). Overlapping tasks are excluded as a whole.

5. **Splits.** Tasks are grouped by normalized instruction, shuffled with the seed inside each
   domain, and cut at the cumulative `[split_fractions]` shares. A task and its duplicates stay in one
   split, and every trajectory belongs to exactly one split.

6. **Sample.** For every split, its `[sample_sizes]` count is divided across domains by the largest remainder
   method, and eligible transitions are drawn uniformly within each split and domain. No
   success filter is applied, because a failed trajectory still records real screen changes;
   `judge_status` (`completed`, `failed` or `unscored`) is kept for analysis.

### Outputs

| File in `data/interim/cuwm/` | Contents                                                             |
| ---------------------------- | -------------------------------------------------------------------- |
| `transitions.parquet`        | Every step with its split and exclusion reason                       |
| `sample.parquet`             | Sampled eligible transitions to annotate                             |
| `osworld_overlap.csv`        | Excluded tasks, best OSWorld match, exactness and containment        |
| `build_info.json`            | Revision, settings, exclusion counts, sample coverage and image size |
| `images_manifest.csv`        | Downloaded screenshots of the sample with sha256 digests             |
| `labels.jsonl`               | Teacher labels of the sample with teacher metadata                   |

Both Parquet files have one row per step with `task_id`, `domain`, `instruction`, `index`,
`image`, `next_image`, `code`, `tool_call` (the JSON tool call),
`action_name`, `gui_description` (the AgentNet `action` text), `reflection` (AgentNet's own
comparison of the two screenshots, null on about a third of the sample), `next_observation`
(AgentNet's description of the next screenshot, the `observation` of the next step),
`judge_status`, the
CRC32 and size of both screenshots, `exclusion_reason` and `split`. `tool_call` is serialized
with `json.dumps` exactly as the agent serializes the candidate it passes to `CUWM.predict`.

### Annotation prompt

The textual transition labels `Δ_t` are written by a teacher VLM that sees both screenshots,
using [`cuwm-qwen3vl/transition_annotation.j2`](../src/prompts/templates/cuwm-qwen3vl/transition_annotation.j2).
The template includes the world model's inference prompt,
`cuwm-qwen3vl/textual_state_transition.j2`, verbatim and asks the teacher to answer it as an
ideal world model would, so labels follow the same structure, region order and quoting rules
the trained model is prompted with. Labelling rules after the quoted prompt ground every change
in a comparison of the two screenshots, prefer the screenshots and the action coordinates to a
disagreeing `gui_description`, ignore the clock and exclude the task goal. Wording rules ask for a
single paragraph in the future tense without hedging, name an element as unchanged only after
comparing it, and keep the answer under 300 words to fit the world model's 512 token limit. Label
records name only the template path, so labels of different template versions belong in different
output files. Among the pilot labels of 2026-11-28 and 2026-11-29, the files named `prompt4` were
written with this version, the files named `prompt2` with labelling rules after the quoted prompt
but without the separate wording rules, the files named `prompt3` with wording rules and an example,
and the others with rules before the quoted prompt. The world model prompt is included without a
belief. [`cuwm_labelling_prompt.md`](cuwm_labelling_prompt.md) records the exact rendered prompt of
the 3,312 labels in `data/interim/cuwm/labels.jsonl`, which later template edits do not change.

| Slot               | Value                                                                    |
| ------------------ | ------------------------------------------------------------------------ |
| `image`            | Marker of the current screenshot, attached first                         |
| `next_image`       | Marker of the next screenshot, attached second                           |
| `action`           | The `tool_call` column, the string the agent passes to CUWM at inference |
| `gui_description`  | The AgentNet `action` text                                               |
| `next_observation` | The `next_observation` column as an untrusted hint, or `None` to omit it |

The task instruction and `reflection` are not given to the teacher. `reflection` exists only for
judged tasks, so its coverage depends on the domain, and both AgentNet texts mention the task
goal. `next_observation` exists for every step and is used only to compare labelling with and
without it.

### Teacher server

The teacher runs on vLLM through the project's inference server launcher, on a Colab G4 GPU
with an A100 80GB as backup. The 3,312 labels of `data/interim/cuwm/labels.jsonl` were written
by `Qwen/Qwen3.5-35B-A3B-FP8` on an A100 on 2026-11-29. `Qwen/Qwen3-VL-30B-A3B-Instruct-FP8`
served only the pilot labels:

```bash
uv run python scripts/host_inference_server.py \
  --config config/inference-server-cuwm-teacher-qwen35.toml --backend colab
```

Use `--gpu gpu/A100 --high-mem` for the backup: without `--high-mem` Colab assigns the
standard machine shape with an A100 40GB, too small for the FP8 teacher. The launcher needs the
`colab` CLI logged in and `TAILSCALE_AUTH_KEY` and `HF_TOKEN` in `.env`. The server joins
Tailscale as `teacher-server`, so clients use `http://teacher-server:8000/v1`.

The pilot teacher configuration `config/inference-server-cuwm-teacher.toml` sets:

| Setting in `config/inference-server-cuwm-teacher.toml` | Value                                      | Reason                                                   |
| ------------------------------------------------------ | ------------------------------------------ | -------------------------------------------------------- |
| `vlm.model`                                            | `Qwen/Qwen3-VL-30B-A3B-Instruct-FP8`       | Teacher checkpoint, 32.3 GB of FP8 weights               |
| `--revision` in `vlm.extra_args`                       | `d9748a51ae66354c4dad665aab2c71f26cf2c8cd` | Every label comes from the same weights                  |
| `vlm.served_model_name`                                | `cuwm-teacher`                             | Clients keep one name when the pilot swaps the teacher   |
| `vlm.max_model_len`                                    | 16384                                      | Two 1920x1080 screenshots, the prompt and the answer fit |
| `vlm.enforce_eager`                                    | `false`                                    | CUDA graphs for throughput on a single large GPU         |
| `--limit-mm-per-prompt` in `vlm.extra_args`            | `{"image":2}`                              | Current and next screenshot in one request               |
| `colab.hostname`                                       | `teacher-server`                           | Tailscale host name of the teacher                       |
| `models` of every backend                              | `["vlm"]`                                  | The teacher serves no image model                        |

The launcher has no dedicated settings for the vLLM flags `--revision` and
`--limit-mm-per-prompt`, so they are passed in `extra_args`, where the labelling script also
reads the revision. The launcher requires the `[diffusion]` table and every backend table, which
copy `config/inference-server.toml` with the teacher's host name and models.

`config/inference-server-cuwm-teacher-qwen35.toml` serves the final teacher
`Qwen/Qwen3.5-35B-A3B-FP8` at revision `9d1823d2dee688a6b25e77009dc727688c44936e` (37.5 GB) with
the same host, served name and limits, so only the server configuration changes between the two
teachers. `config/inference-server-cuwm-smoke-l4.toml` serves `Qwen/Qwen3-VL-4B-Instruct` in
eager mode on a Colab L4 to test the pipeline cheaply.

### Labelling

`scripts/label_cuwm_transitions.py` sends every sampled transition to the teacher server and
appends one JSON record per label to the output file:

```bash
uv run python scripts/label_cuwm_transitions.py --config config/cuwm-labels-qwen35.toml \
  --output data/interim/cuwm/labels.jsonl --gpu A100
```

`--split` and `--limit` restrict a run to the first transitions of one split in task id and
step index order, for example `--split validation --limit 30` for a pilot.
`--include-next-observation` adds the hint. `--gpu` names the GPU of the server, which the
client cannot detect, and is stored with every label.

| Key in `config/cuwm-labels.toml` | Supplied value                                | Meaning                                                    |
| -------------------------------- | --------------------------------------------- | ---------------------------------------------------------- |
| `transitions`                    | `"data/interim/cuwm/sample.parquet"`          | Transitions to label                                       |
| `images_dir`                     | `"data/raw/agentnet/images"`                  | Directory of the downloaded screenshots                    |
| `server_config`                  | `"config/inference-server-cuwm-teacher.toml"` | Server configuration the checkpoint and revision come from |
| `workers`                        | `8`                                           | Requests in flight, batched by vLLM                        |
| `[text_model]`                   | `cuwm-teacher` at `teacher-server`            | `OpenAITextModel` options, `max_tokens` 512                |

`config/cuwm-labels-qwen35.toml` wrote the final labels and differs from the pilot configuration
`config/cuwm-labels.toml` above in two keys. It names the Qwen3.5 server configuration and sets
`chat_template_kwargs = { enable_thinking = false }`, because Qwen3.5 thinks before answering by
default and its reasoning would otherwise fill the label.

`max_tokens` is the world model's own limit, so a label the student could not reproduce within
512 tokens is rejected as truncated. Every screenshot of the run must be on disk before the first
request. The script checks that the server serves the checkpoint named by `server_config`, so a
label is never stored with the metadata of another model.

Each record holds `task_id` and `index`, which identify the transition in `sample.parquet`,
`split`, `label`, `has_next_observation_hint`, `labelled_at`, `request_seconds` (from encoding
the screenshots to the answer, including retries), `screenshot_bytes` (both screenshots on disk,
uploaded as base64 at 4/3 of that size) and `teacher` with the `checkpoint`, `revision`,
`served_model`, `gpu`, `max_tokens`, `temperature`, `chat_template_kwargs` and `template` of
the request. A rerun with the same output skips the transitions already in it, so an interrupted run
resumes. A truncated or rejected label is logged and not written, and a rerun requests it again.

Every run appends a summary to the sibling file with the suffix `.runs.jsonl`, for example
`labels.runs.jsonl`. The script reads vLLM's Prometheus histograms at `/metrics` before and after
the requests, so the summary splits the mean request time of the client into the mean
`e2e_request_latency` inside the engine (queue, prefill and decode, with mean prompt and
generated tokens) and `mean_seconds_outside_engine`, the remainder: PNG encoding on the client,
the upload, request parsing and image decoding on the server, and the reply. With several
workers the uploads share the link, so the remainder includes waiting for bandwidth.

### Viewing labels

`scripts/view_cuwm_labels.py` writes an HTML page with the screenshots, action and label of every
labelled transition. With several label files, the labels of one transition are shown side by
side, and a transition one run did not label is marked "No label":

```bash
uv run python scripts/view_cuwm_labels.py data/interim/cuwm/pilot/qwen3vl.jsonl
uv run python scripts/view_cuwm_labels.py data/interim/cuwm/pilot/qwen3vl.jsonl \
  data/interim/cuwm/pilot/qwen3vl-hint.jsonl
```

The page is written next to the first label file, or to `--output`. It marks the pointer position
on the current screenshot, and the pixel difference and `next_observation` fold out.
`--transitions` and `--images-dir` default to `data/interim/cuwm/sample.parquet` and
`data/raw/agentnet/images`. Screenshots are linked relative to the page, so moving it breaks them.

### Export

`scripts/export_cuwm_dataset.py` turns the labels into training records for both CUWM stages:

```bash
uv run python scripts/export_cuwm_dataset.py --config config/cuwm-export.toml
```

| Key in `config/cuwm-export.toml` | Supplied value                       | Meaning                                                                                         |
| -------------------------------- | ------------------------------------ | ----------------------------------------------------------------------------------------------- |
| `labels`                         | `"data/interim/cuwm/labels.jsonl"`   | Labels to export                                                                                |
| `transitions`                    | `"data/interim/cuwm/sample.parquet"` | Transitions of the labels                                                                       |
| `images_dir`                     | `"data/raw/agentnet/images"`         | Directory of the downloaded screenshots                                                         |
| `output_dir`                     | `"data/processed/cuwm"`              | Directory of the export                                                                         |
| `image_max_pixels`               | `1048576`                            | Pixel budget of the screenshots of the image editing model                                      |
| `excluded`                       | Two ids                              | Transitions left out, as `task_id/index`; both labels invent a change although no pixel changes |

| File in `data/processed/cuwm/` | Contents                                                                                 |
| ------------------------------ | ---------------------------------------------------------------------------------------- |
| `text/<split>.jsonl`           | `id`, `domain`, `image`, `prompt`, `response`, `changed_fraction`                        |
| `image/<split>.jsonl`          | `id`, `domain`, `source_image`, `target_image`, `prompt`, `changed_fraction`             |
| `text_images/`                 | Current screenshots, processed like the agent does before it calls CUWM (1920x1088)      |
| `edit_images/`                 | Current and next screenshots within `image_max_pixels`, sides divisible by 16 (1360x768) |
| `export_info.json`             | Settings, dropped ids, rows per split, rewritten labels and teachers                     |

Image paths are relative to the export. The prompts equal those CUWM sends to its models at
inference without a belief. A text record becomes one chat with an empty system message, a user message with the
image before the prompt, and the response, as `OpenAITextModel` sends it. The image records are
smaller than the 1920x1088 screenshots the image model receives at inference with the supplied
`config/cuwm.toml`, which sets no `max_size`.

Labels are cleaned: paragraphs are joined, and phrases that name the second screenshot, such as
"In the Next UI Screenshot,", are cut or reworded. A label that still names it stops the export.
Unlabelled transitions are dropped. `changed_fraction` is the share of pixels whose largest
channel difference exceeds 24, ignoring the top 40 rows, and filters nothing. Existing screenshots
are kept, so a rerun with new labels replaces only the records; delete `edit_images/` after
changing `image_max_pixels`.

| Stage                           | Train | Validation | Test | Total |
| ------------------------------- | ----: | ---------: | ---: | ----: |
| Sampled (`sample.parquet`)      | 2,876 |         98 |  339 | 3,313 |
| Labelled (`labels.jsonl`)       |       |            |      | 3,312 |
| Exported (`text`, `image`)      | 2,873 |         98 |  339 | 3,310 |
| Text training manifest (T1, T2) | 2,698 |         87 |  323 | 3,108 |
| Image training manifest (T3)    | 2,640 |         84 |  317 | 3,041 |

One sampled transition received no label and the two `excluded` transitions were dropped. The
export holds 1,880, 61 and 192 trajectories per split. The training manifests drop the records
whose screenshots were missing when they were prepared, see the
[training README](../src/training/README.md#stage-the-dataset-on-colab). The cleaning rewrote
1,322 labels. No label was filtered by quality, because the labels carry no quality field.

### Hugging Face export

The export is published as the private Hugging Face dataset `ABWM/agentnet-cuwm` at commit
`658d52d39d971f65e86d46cf6533b86e544f6d1a` (2026-12-11). Reading it needs a token with read
access to the `ABWM` organization:

```python
from huggingface_hub import snapshot_download

root = snapshot_download(
    "ABWM/agentnet-cuwm",
    repo_type="dataset",
    revision="658d52d39d971f65e86d46cf6533b86e544f6d1a",
)
```

It has a `text` configuration (default) and an `image` configuration with the files of
`data/processed/cuwm/`, plus `provenance/labels.jsonl` (the 3,312 labels before cleaning),
`provenance/sample.parquet` (the 3,313 sampled transitions), `provenance/cuwm_labelling_prompt.md`
and `LICENSE.txt`, the AgentNet MIT license. Image paths are relative to the repository root.

## Layout

| Path                               | Contents                                                              |
| ---------------------------------- | --------------------------------------------------------------------- |
| `data/raw/agentnet/`               | Downloaded JSONL files, `REVISION.txt`, image index and manifest      |
| `data/raw/cuwm_updated/`           | `text/` and `image/` splits of the export, input of the manifests     |
| `data/raw/cuwm/`                   | `text_images/` and `edit_images/` of the export                       |
| `data/interim/cuwm/`               | CUWM transitions, their sample, overlap report, build summary, labels |
| `data/processed/cuwm/`             | Export written by `scripts/export_cuwm_dataset.py`                    |
| `data/processed/cuwm_export_text/` | Training manifest of the textual stage (T1, T2)                       |
| `data/processed/cuwm_export_edit/` | Training manifest of the image editing stage (T3)                     |

`scripts/prepare_transitions.py` writes the training manifests with
`config/training/cuwm_export_text.toml` and `config/training/cuwm_export_edit.toml`. With
`config/training/data.toml` it instead builds a manifest from the AgentNet JSONL and a label file
in canonical columns in `data/processed/cuwm_transitions/`, which no reported run used. The
manifest format is described in the [training README](../src/training/README.md#dataset-contract).

Exploration of the data is in `notebooks/01_agentnet_eda.ipynb` and
`notebooks/02_agentnet_images_eda.ipynb`.

## Personal data

AgentNet screenshots are recordings of real desktops. According to the OpenCUA paper (arXiv
2508.09123, Section 2.2), the annotation tool ran on the annotators' personal computers, the
annotators were recruited from crowdsourcing platforms and annotation companies, all of them
signed consent forms, and a multi-layer privacy protection mechanism safeguarded their data.

This project did not screen the screenshots or labels for personal data. Screenshots can still
show names, email addresses, file names, browser history or document contents, and the teacher
labels can quote such text, because they describe what changes on the screen. To limit exposure,
raw screenshots, labels and exports are gitignored and never committed, the export
`ABWM/agentnet-cuwm` is private, and the teacher ran on a server the team launched itself on
Colab. Check screenshots and labels for personal data before showing them in a publication.

## Collection and terms of use

No data was scraped. The AgentNet annotation files were downloaded from the Hugging Face Hub
with the `huggingface_hub` client at the pinned revision
`d76ee50a63fad81cfdbe576416757d7c2091ed50`. Screenshots were read from the dataset's own zip
archives at the same revision with HTTP range requests, which fetch only the needed images.
OSWorld task files come from the OSWorld repository under Apache 2.0.

The AgentNet card lists prohibited uses: uses that violate applicable laws, illegal, unethical or
harmful uses, reproduction or distribution that infringes intellectual property, and uses that
do not respect the privacy rights and confidentiality of the data subjects. This project uses the
data for research only.

## License of derived data

The transitions, teacher labels and the export `ABWM/agentnet-cuwm` are derived from AgentNet and
are released under its MIT license (copyright 2025 The OpenCUA Authors), which the export keeps in
`LICENSE.txt`. The AgentNet prohibited uses apply to them as well. The labels were written by
`Qwen/Qwen3.5-35B-A3B-FP8`, released by Qwen under Apache 2.0. Work that uses the export should
acknowledge AgentNet and cite the OpenCUA paper, as the AgentNet card asks.

## Risks of applying a computer-use agent

The agents of this project act only inside OSWorld virtual machines in Docker, without personal
accounts; the Google Drive and Google account tasks are left out. Applied to a real desktop, a
computer-use agent and its world model bring risks that this project did not mitigate:

- **Irreversible actions.** A wrong click or key can delete files, send messages or submit forms.
  The world model predicts outcomes but does not block actions, and its predictions can be wrong
  (see the offline results in the root README).
- **Privacy.** Every step sends a screenshot of the whole screen to the inference server, which
  sees everything that is open, including messages and credentials.
- **Untrusted screen content.** Text on a web page or in a document reaches the policy as input
  and can steer it, as a prompt injection.
- **Misuse.** An agent that operates a GUI can automate spam, scraping against terms of service
  or account abuse.

Running such an agent outside a sandbox would require a disposable environment without personal
data, human confirmation of irreversible actions and limits on network access.
