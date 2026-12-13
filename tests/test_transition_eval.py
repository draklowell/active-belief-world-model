import asyncio
import base64
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from prompts import render
from transition_eval.analysis import analyze_judgments, build_per_item_table
from transition_eval.config import CONDITIONS, EndpointSettings, load_transition_eval_config
from transition_eval.endpoint import ChatEndpoint, Completion, JsonlWriter, read_jsonl
from transition_eval.evaluation import (
    generate_predictions,
    index_beliefs,
    judge_predictions,
    pair_control_labels,
    parse_judgment,
)
from transition_eval.messages import build_judge_messages, build_prediction_messages
from transition_eval.replay import is_trace_parsed, replay_beliefs, restore_belief
from transition_eval.statistics import cluster_bootstrap_interval, exact_sign_test
from transition_eval.steps import EvaluationItem, FrameStore, build_evaluation_items
from world_models.cuwm import render_transition_prompt

REPO_ROOT = Path(__file__).resolve().parents[1]
INSTRUCTION = "Enable every extension in Chrome."
CLICK = {"name": "left_click", "arguments": {"coordinate": [400, 500]}}
OPERATIONS = {
    "operations": [
        {
            "op": "upsert",
            "entity": "application:Chrome",
            "attribute": "page",
            "value": "chrome://extensions",
            "certainty": "certain",
            "evidence": {"source": "observation", "description": "Extensions page is visible"},
        }
    ]
}
VERIFICATION = {
    "outcome": "confirmed",
    "confirmed_changes": ["The toggle turns on"],
    "contradicted_changes": [],
    "unobservable_changes": [],
    "unexpected_changes": [],
}


class ScriptedEndpoint(ChatEndpoint):
    """Endpoint substitute answering each request with a scripted completion."""

    def __init__(self, respond: Callable[[str], Completion]) -> None:
        self.respond = respond
        self.requests: list[list[dict]] = []

    async def complete(self, messages: list[dict]) -> Completion:
        self.requests.append(messages)
        return self.respond(prompt_text(messages))


def prompt_text(messages: list[dict]) -> str:
    return "\n".join(part["text"] for part in messages[-1]["content"] if part["type"] == "text")


def images_of(messages: list[dict]) -> list[bytes]:
    return [
        base64.b64decode(part["image_url"]["url"].split(",", 1)[1])
        for part in messages[-1]["content"]
        if part["type"] == "image_url"
    ]


def completed(text: str, finish_reason: str = "stop") -> Completion:
    return Completion(text, finish_reason, prompt_tokens=100, completion_tokens=10)


def respond_as_models(prompt: str) -> Completion:
    if "You are verifying" in prompt:
        return completed(json.dumps(VERIFICATION))
    if "World Model assistant" in prompt:
        return completed("The toggle will turn blue.")
    if "Write the complete updated belief" in prompt or "Describe the initial belief" in prompt:
        return completed("Chrome shows the extensions page (certain).")
    return completed(json.dumps(OPERATIONS))


def build_trajectory(tmp_path: Path, length: int) -> tuple[pl.DataFrame, FrameStore]:
    (tmp_path / "text_images").mkdir()
    rows = []
    for index in range(length):
        name = f"frame-{index}.png"
        (tmp_path / "text_images" / name).write_bytes(name.encode())
        is_drag = index == 1
        rows.append(
            {
                "trajectory_id": "trajectory-a",
                "domain": "Chrome",
                "instruction": INSTRUCTION,
                "index": index,
                "image": name,
                "code": "pyautogui.dragTo(x=0.5, y=0.5)" if is_drag else "pyautogui.click()",
                "gui_description": f"Action {index}",
                "tool_call": None if is_drag else json.dumps(CLICK),
            }
        )
    return pl.DataFrame(rows), FrameStore(tmp_path)


def build_samples(step_ids: list[int], trajectory_id: str = "trajectory-a") -> pl.DataFrame:
    return pl.DataFrame(
        {
            "sample_id": [f"{trajectory_id}/{step_id}" for step_id in step_ids],
            "trajectory_id": [trajectory_id] * len(step_ids),
            "step_id": step_ids,
            "current_screenshot": [f"text_images/frame-{step_id}.png" for step_id in step_ids],
            "action": [json.dumps(CLICK)] * len(step_ids),
            "gui_description": ["Click the toggle"] * len(step_ids),
            "text_description": [f" Label of step {step_id}. " for step_id in step_ids],
        }
    )


def build_item(sample_id: str, trajectory_id: str, domain: str, step_id: int) -> EvaluationItem:
    return EvaluationItem(
        sample_id=sample_id,
        trajectory_id=trajectory_id,
        step_id=step_id,
        position=step_id,
        domain=domain,
        instruction=INSTRUCTION,
        current_screenshot=f"text_images/frame-{step_id}.png",
        action=json.dumps(CLICK),
        gui_description="Click the toggle",
        label=f"Label {sample_id}",
    )


def test_shipped_config_loads_with_documented_models() -> None:
    config = load_transition_eval_config(REPO_ROOT / "config/transition-quality.toml")

    assert config.seed == 2026
    assert config.history_steps == 4
    assert config.policy_model.temperature == config.belief_model.temperature == 0.0
    assert config.judge_model.temperature == 0.0
    assert config.judge_model.base_url_env == "JUDGE_BASE_URL"


def test_prediction_without_context_matches_the_agent_text_request() -> None:
    messages = build_prediction_messages(b"current", json.dumps(CLICK), "Click the toggle")

    assert messages[0] == {"role": "system", "content": ""}
    assert images_of(messages) == [b"current"]
    assert prompt_text(messages) == render_transition_prompt(
        "cuwm-qwen3vl", json.dumps(CLICK), gui_description="Click the toggle"
    )


def test_prediction_with_belief_adds_the_belief_block() -> None:
    messages = build_prediction_messages(
        b"current", json.dumps(CLICK), "Click the toggle", belief="Clipboard holds A1."
    )

    assert "Belief About Environment State:\nClipboard holds A1." in prompt_text(messages)
    assert images_of(messages) == [b"current"]


def test_prediction_with_history_puts_earlier_steps_before_the_current_screenshot(
    tmp_path: Path,
) -> None:
    steps, _ = build_trajectory(tmp_path, 3)
    _, trajectories = build_evaluation_items(build_samples([2]), steps)
    history = [(step, step.image.encode()) for step in trajectories["trajectory-a"][:2]]

    messages = build_prediction_messages(
        b"current", json.dumps(CLICK), "Click the toggle", history=history
    )
    parts = messages[-1]["content"]

    assert images_of(messages) == [b"frame-0.png", b"frame-1.png", b"current"]
    assert parts[0]["text"].startswith("Recent history of this session, oldest first: the last 2")
    assert parts[2]["text"] == f"Step 1 executed action:\n{json.dumps(CLICK)}"
    assert parts[4]["text"].startswith('Step 2 executed action:\n{"code"')
    assert parts[5]["text"] == render("cuwm-qwen3vl/current_screenshot.j2")
    assert parts[-1]["text"] == render_transition_prompt(
        "cuwm-qwen3vl", json.dumps(CLICK), gui_description="Click the toggle"
    )


def test_judge_prompt_holds_only_the_label_and_prediction() -> None:
    messages = build_judge_messages("The menu opens.", 'The "File" menu {opens}.')
    prompt = prompt_text(messages)

    assert "REFERENCE:\n<<<\nThe menu opens.\n>>>" in prompt
    assert 'PREDICTION:\n<<<\nThe "File" menu {opens}.\n>>>' in prompt
    assert prompt.rstrip().endswith('{"reason": "<one sentence>", "score": <0|0.5|1>}')
    assert not any(name in prompt for name in CONDITIONS)


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ('{"reason": "Same menu opens.", "score": 1}', (1.0, "Same menu opens.")),
        ('Sure: {"reason": "Wrong item.", "score": 0.5} done', (0.5, "Wrong item.")),
        ('{"reason": "No change.", "score": 0}', (0.0, "No change.")),
        ('{"reason": "Unsure.", "score": 0.7}', None),
        ('{"reason": "Boolean.", "score": true}', None),
        ("no json here", None),
    ],
)
def test_parse_judgment_accepts_only_the_three_scores(
    response: str, expected: tuple[float, str] | None
) -> None:
    assert parse_judgment(response) == expected


def test_cluster_bootstrap_interval_of_constant_scores_is_degenerate() -> None:
    result = cluster_bootstrap_interval(
        np.ones(6), np.array(["a", "a", "b", "b", "c", "c"]), resamples=200, seed=2026
    )

    assert result == {"n": 6, "clusters": 3, "mean": 1.0, "ci_low": 1.0, "ci_high": 1.0}


def test_cluster_bootstrap_interval_is_reproducible_and_covers_the_mean() -> None:
    values = np.array([1.0, 0.0, 0.5, 1.0, 0.0, 1.0, 0.5, 0.0])
    clusters = np.array(["a", "a", "b", "c", "c", "d", "e", "e"])

    first = cluster_bootstrap_interval(values, clusters, resamples=1000, seed=2026)
    second = cluster_bootstrap_interval(values, clusters, resamples=1000, seed=2026)

    assert first == second
    assert first["ci_low"] <= first["mean"] <= first["ci_high"]


def test_cluster_bootstrap_interval_of_no_values_is_zero() -> None:
    result = cluster_bootstrap_interval(np.array([]), np.array([]), resamples=10, seed=2026)

    assert result["mean"] == result["ci_low"] == result["ci_high"] == 0.0


def test_exact_sign_test_counts_only_discordant_items() -> None:
    assert exact_sign_test(np.array([1.0, 0.5, 0.5, 1.0, 0.5, 0.0, 0.0])) == {
        "positive": 5,
        "negative": 0,
        "p_value": 0.0625,
    }
    assert exact_sign_test(np.zeros(4))["p_value"] == 1.0


def test_trajectory_table_keeps_unsupported_actions_as_code(tmp_path: Path) -> None:
    steps, _ = build_trajectory(tmp_path, 3)

    items, trajectories = build_evaluation_items(build_samples([2, 1]), steps)
    trajectory = trajectories["trajectory-a"]

    assert [item.sample_id for item in items] == ["trajectory-a/1", "trajectory-a/2"]
    assert items[1].position == 2
    assert items[1].label == "Label of step 2."
    assert items[1].instruction == INSTRUCTION
    assert trajectory[1].tool_call == {"code": "pyautogui.dragTo(x=0.5, y=0.5)"}
    assert not trajectory[1].is_supported
    assert trajectory[0].is_supported


def test_replay_mirrors_the_online_update_order_and_records_every_belief(tmp_path: Path) -> None:
    steps, frames = build_trajectory(tmp_path, 4)
    items, trajectories = build_evaluation_items(build_samples([2]), steps)
    belief_endpoint = ScriptedEndpoint(respond_as_models)
    policy_endpoint = ScriptedEndpoint(respond_as_models)
    writer = JsonlWriter(tmp_path / "beliefs.jsonl")

    asyncio.run(
        replay_beliefs(
            items,
            trajectories,
            frames,
            belief_endpoint,
            policy_endpoint,
            ("structured", "evu"),
            2,
            writer,
            [],
        )
    )
    records = read_jsonl(tmp_path / "beliefs.jsonl")
    evu = sorted((record for record in records if record["mode"] == "evu"), key=lambda r: r["step"])

    assert sorted((record["mode"], record["step"]) for record in records) == [
        ("evu", 0),
        ("evu", 1),
        ("evu", 2),
        ("structured", 0),
        ("structured", 1),
        ("structured", 2),
    ]
    assert [record["screenshot"] for record in evu] == [
        "frame-0.png",
        "frame-1.png",
        "frame-2.png",
    ]
    assert evu[2]["action"] == {"code": "pyautogui.dragTo(x=0.5, y=0.5)"}
    assert evu[2]["predicted_transition"] == "The toggle will turn blue."
    assert evu[2]["trace"]["verification"] == VERIFICATION
    assert all(record["is_parsed"] for record in records)
    assert len(policy_endpoint.requests) == 2
    assert "Belief About Environment State" in prompt_text(policy_endpoint.requests[0])
    verify_requests = [
        request for request in belief_endpoint.requests if "verifying" in prompt_text(request)
    ]
    assert [images_of(request) for request in verify_requests] == [
        [b"frame-0.png", b"frame-1.png"],
        [b"frame-1.png", b"frame-2.png"],
    ]
    assert restore_belief(evu[2]["belief"]).claims[0].value == "chrome://extensions"


def test_replay_passes_a_truncated_prediction_as_none_and_resumes(tmp_path: Path) -> None:
    steps, frames = build_trajectory(tmp_path, 3)
    items, trajectories = build_evaluation_items(build_samples([2]), steps)

    def truncate_predictions(prompt: str) -> Completion:
        if "World Model assistant" in prompt:
            return completed("The toggle will", "length")
        return respond_as_models(prompt)

    belief_endpoint = ScriptedEndpoint(truncate_predictions)
    writer = JsonlWriter(tmp_path / "beliefs.jsonl")
    existing_step = {
        "trajectory_id": "trajectory-a",
        "mode": "evu",
        "step": 1,
        "belief": {"step": 1, "claims": [], "text": ""},
    }

    asyncio.run(
        replay_beliefs(
            items,
            trajectories,
            frames,
            belief_endpoint,
            ScriptedEndpoint(truncate_predictions),
            ("evu",),
            1,
            writer,
            [existing_step],
        )
    )
    records = read_jsonl(tmp_path / "beliefs.jsonl")

    assert [record["step"] for record in records] == [2]
    assert records[0]["predicted_transition"] is None
    assert records[0]["prediction_call"]["finish_reason"] == "length"
    assert "verification_response" not in records[0]["trace"]


def test_unparsable_tracker_response_keeps_the_record_step(tmp_path: Path) -> None:
    steps, frames = build_trajectory(tmp_path, 2)
    items, trajectories = build_evaluation_items(build_samples([1]), steps)
    writer = JsonlWriter(tmp_path / "beliefs.jsonl")

    asyncio.run(
        replay_beliefs(
            items,
            trajectories,
            frames,
            ScriptedEndpoint(lambda prompt: completed("not json")),
            ScriptedEndpoint(respond_as_models),
            ("structured",),
            1,
            writer,
            [],
        )
    )
    records = read_jsonl(tmp_path / "beliefs.jsonl")

    assert [record["step"] for record in records] == [0, 1]
    assert not any(record["is_parsed"] for record in records)
    assert is_trace_parsed("freeform", {"update_response": "plain text"})


def test_predictions_use_the_belief_of_the_item_step_and_raw_history(tmp_path: Path) -> None:
    steps, frames = build_trajectory(tmp_path, 3)
    items, trajectories = build_evaluation_items(build_samples([2]), steps)
    beliefs = index_beliefs(
        [
            {"trajectory_id": "trajectory-a", "mode": mode, "step": 2, "rendered_belief": mode}
            for mode in ("freeform", "structured", "evu")
        ]
    )
    endpoint = ScriptedEndpoint(lambda prompt: completed("The toggle will turn blue."))
    writer = JsonlWriter(tmp_path / "predictions.jsonl")

    asyncio.run(generate_predictions(items, trajectories, frames, beliefs, endpoint, 4, writer, []))
    records = {record["condition"]: record for record in read_jsonl(writer.path)}
    asyncio.run(
        generate_predictions(
            items, trajectories, frames, beliefs, endpoint, 4, writer, list(records.values())
        )
    )

    assert set(records) == set(CONDITIONS)
    assert len(endpoint.requests) == len(CONDITIONS)
    assert records["raw_history"]["history_steps"] == 2
    assert records["evu"]["belief_characters"] == len("evu")
    assert records["no_history"]["belief_characters"] is None
    prompts = {prompt_text(request) for request in endpoint.requests}
    assert any("Belief About Environment State:\nstructured" in prompt for prompt in prompts)


def test_control_pairing_uses_another_trajectory_of_the_same_domain() -> None:
    items = [
        build_item("a/1", "a", "Chrome", 1),
        build_item("a/2", "a", "Chrome", 2),
        build_item("b/1", "b", "Chrome", 1),
        build_item("c/1", "c", "GIMP", 1),
    ]

    partners = pair_control_labels(items, 2026)

    assert partners["a/1"] == partners["a/2"] == "Label b/1"
    assert partners["b/1"] in {"Label a/1", "Label a/2"}
    assert partners["c/1"] is None
    assert partners == pair_control_labels(items, 2026)


def test_judge_scores_failed_predictions_zero_without_a_request(tmp_path: Path) -> None:
    items = [build_item("a/1", "a", "Chrome", 1), build_item("b/1", "b", "Chrome", 1)]
    predictions = [
        {
            "condition": "no_history",
            "sample_id": "a/1",
            "prediction": "Menu opens.",
            "finish_reason": "stop",
        },
        {"condition": "evu", "sample_id": "a/1", "prediction": "Menu", "finish_reason": "length"},
        {"condition": "freeform", "sample_id": "b/1", "prediction": "", "finish_reason": "stop"},
        {
            "condition": "structured",
            "sample_id": "b/1",
            "prediction": "Odd.",
            "finish_reason": "stop",
        },
    ]

    def respond(prompt: str) -> Completion:
        if "Odd." in prompt:
            return completed("I cannot decide.")
        return completed('{"reason": "Same change.", "score": 1}')

    endpoint = ScriptedEndpoint(respond)
    writer = JsonlWriter(tmp_path / "judgments.jsonl")

    asyncio.run(judge_predictions(items, predictions, endpoint, 2026, writer, []))
    records = {
        (record["condition"], record["sample_id"]): record for record in read_jsonl(writer.path)
    }

    assert len(endpoint.requests) == 2 + 2 + 2
    assert records["no_history", "a/1"]["score"] == 1.0
    assert records["evu", "a/1"]["judge_call"] is None
    assert records["evu", "a/1"]["score"] == 0.0
    assert records["evu", "a/1"]["is_prediction_failure"]
    assert records["freeform", "b/1"]["is_prediction_failure"]
    assert records["structured", "b/1"]["is_judge_failure"]
    assert records["structured", "b/1"]["score"] == 0.0
    assert records["label_self", "a/1"]["score"] == 1.0
    assert ("label_other", "b/1") in records


def build_records(items: list[EvaluationItem]) -> tuple[list[dict], list[dict]]:
    scores = {"no_history": 0.5, "raw_history": 0.5, "freeform": 1.0, "structured": 0.0, "evu": 1.0}
    predictions = [
        {
            "condition": condition,
            "sample_id": item.sample_id,
            "history_steps": 0,
            "belief_characters": 10 if condition in ("freeform", "structured", "evu") else None,
            "finish_reason": "stop",
            "prompt_tokens": 200 if condition in ("freeform", "structured", "evu") else 150,
            "completion_tokens": 50,
            "prediction": "Prediction.",
        }
        for condition in CONDITIONS
        for item in items
    ]
    judgments = [
        {
            "condition": condition,
            "sample_id": item.sample_id,
            "score": score,
            "reason": "Reason.",
            "is_prediction_failure": False,
            "is_judge_failure": False,
        }
        for condition, score in scores.items()
        for item in items
    ]
    judgments += [
        {
            "condition": control,
            "sample_id": item.sample_id,
            "score": 1.0 if control == "label_self" else 0.0,
            "reason": "Control.",
            "is_prediction_failure": False,
            "is_judge_failure": False,
        }
        for control in ("label_self", "label_other")
        for item in items
    ]
    return predictions, judgments


def test_per_item_table_reads_belief_characters_past_the_inference_window() -> None:
    items = [build_item(f"a/{step}", "a", "Chrome", step) for step in range(1, 102)]
    predictions, judgments = build_records(items)

    table = build_per_item_table(items, predictions, judgments)

    freeform = table.filter(pl.col("condition") == "freeform")
    assert freeform["belief_characters"].null_count() == 0
    assert freeform["belief_characters"].unique().to_list() == [10]


def test_per_item_table_rejects_an_incomplete_stage() -> None:
    items = [build_item("a/1", "a", "Chrome", 1)]
    predictions, judgments = build_records(items)

    with pytest.raises(ValueError, match="no judgment"):
        build_per_item_table(items, predictions, judgments[1:])


def test_analysis_writes_paired_differences_and_controls(tmp_path: Path) -> None:
    items = [
        build_item(f"{trajectory}/{step}", trajectory, "Chrome", step)
        for trajectory in ("a", "b", "c")
        for step in (1, 4)
    ]
    predictions, judgments = build_records(items)

    summary = analyze_judgments(items, predictions, judgments, [], 500, 2026, 3, tmp_path)
    per_item = pl.read_csv(tmp_path / "per_item.csv")
    paired = {(row["comparison"], row["subgroup"]): row for row in summary["paired_differences"]}

    assert per_item.height == len(items) * (len(CONDITIONS) + 2)
    assert summary["conditions"]["freeform"]["all"]["mean"] == 1.0
    assert summary["conditions"]["evu"]["mean_added_prompt_tokens"] == 50
    assert summary["late_step_items"] == 3
    assert paired["C2 - C0", "all"]["mean"] == 0.5
    assert paired["C3 - C1", "step >= 3"]["negative"] == 3
    assert paired["C3 - C1", "step >= 3"]["positive"] == 0
    assert summary["controls"]["label_self"]["mean"] == 1.0
    assert summary["controls"]["label_other"]["mean"] == 0.0
    assert (tmp_path / "paired_differences.html").exists()


def test_endpoint_settings_reject_unknown_keys() -> None:
    with pytest.raises(ValueError):
        EndpointSettings.model_validate({"model": "judge", "max_tokens": 8, "top_k": 1})
