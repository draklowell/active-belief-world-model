import json
from pathlib import Path

import polars as pl
import pytest

from training.actions import action_function_name, convert_agentnet_action
from training.config import AgentNetSource
from training.sources import convert_agentnet_actions, load_source_transitions


@pytest.mark.parametrize(
    ("code", "tool_call"),
    [
        (
            "pyautogui.click(x=0.41, y=0.22)",
            {"name": "left_click", "arguments": {"coordinate": [410, 220]}},
        ),
        (
            "pyautogui.click(0.5, 1.0, clicks=2)",
            {"name": "double_click", "arguments": {"coordinate": [500, 999]}},
        ),
        (
            "pyautogui.click(x=0.1, y=0.1, button='right')",
            {"name": "right_click", "arguments": {"coordinate": [100, 100]}},
        ),
        (
            "pyautogui.doubleClick(x=0.2, y=0.3)",
            {"name": "double_click", "arguments": {"coordinate": [200, 300]}},
        ),
        (
            "pyautogui.moveTo(x=0.999, y=0)",
            {"name": "mouse_move", "arguments": {"coordinate": [998, 0]}},
        ),
        (
            "pyautogui.dragTo(x=0.3, y=0.4)",
            {"name": "left_click_drag", "arguments": {"coordinate": [300, 400]}},
        ),
        (
            "pyautogui.write(message='hello\\nworld')",
            {"name": "type", "arguments": {"text": "hello\nworld"}},
        ),
        ("pyautogui.press('enter')", {"name": "key", "arguments": {"keys": ["enter"]}}),
        ("pyautogui.hotkey('ctrl', 'c')", {"name": "key", "arguments": {"keys": ["ctrl", "c"]}}),
        (
            "pyautogui.hotkey(['ctrl', 'shift', 't'])",
            {"name": "key", "arguments": {"keys": ["ctrl", "shift", "t"]}},
        ),
        ("pyautogui.scroll(-5)", {"name": "scroll", "arguments": {"pixels": -5}}),
        (
            "pyautogui.moveTo(x=0.38, y=0.451)\npyautogui.scroll(-6)",
            {"name": "scroll", "arguments": {"coordinate": [380, 451], "pixels": -6}},
        ),
        (
            "pyautogui.moveTo(x=0.302, y=0.262)\n"
            "pyautogui.moveTo(x=0.201, y=0.175)\n"
            "pyautogui.scroll(-8)",
            {
                "name": "scroll",
                "arguments": {
                    "coordinate": [201, 175],
                    "pixels": -8,
                    "pointer_path": [[302, 262]],
                },
            },
        ),
        (
            "pyautogui.scroll(3, x=0.5, y=0.5)",
            {"name": "scroll", "arguments": {"pixels": 3, "coordinate": [500, 500]}},
        ),
        ("computer.wait(seconds=2)", {"name": "wait", "arguments": {"time": 2}}),
        ("computer.wait()", {"name": "wait", "arguments": {}}),
        (
            "computer.terminate(status='success')",
            {"name": "terminate", "arguments": {"status": "success"}},
        ),
    ],
)
def test_convert_agentnet_action_matches_agent_tool_calls(code: str, tool_call: dict) -> None:
    """Translate AgentNet calls into the tool-call JSON the CUWM agent sends."""
    converted = convert_agentnet_action(code)
    assert converted == json.dumps(tool_call)


@pytest.mark.parametrize(
    "code",
    [
        "computer.tripleClick(x=0.2, y=0.3)",
        "pyautogui.click(x=0.1, y=0.2, clicks=3)",
        "pyautogui.press(['a', 'b'])",
        "pyautogui.press('tab', presses=3)",
        "pyautogui.click(x=12, y=30)",
        "pyautogui.write(message='')",
        "pyautogui.click(x=0.1, y=0.2)\npyautogui.write('a')",
        "pyautogui.moveTo(0.1, 0.2, duration=0.5)\npyautogui.scroll(3)",
        "pyautogui.moveTo(0.1, 0.2)\npyautogui.scroll(3, x=0.3, y=0.4)",
        "pyautogui.moveTo(0.1, x=0.2, y=0.3)\npyautogui.scroll(3)",
        "pyautogui.moveTo(x=0.2, x=0.3, y=0.5)\npyautogui.scroll(3)",
        "pyautogui.click(x=position, y=0.2)",
        "__import__('os').system('true')",
        "not python (",
    ],
)
def test_convert_agentnet_action_rejects_unfaithful_translations(code: str) -> None:
    """Return None for calls without an exact agent equivalent instead of approximating."""
    assert convert_agentnet_action(code) is None


def test_action_function_name_reports_calls_and_unparsable_text() -> None:
    """Name the called function for conversion statistics."""
    assert action_function_name("computer.tripleClick(x=0.2, y=0.3)") == "computer.tripleClick"
    assert action_function_name("not python (") == "unparsable"


def test_convert_agentnet_actions_counts_unconvertible_calls() -> None:
    """Convert a frame of actions and count failures by function."""
    transitions = pl.DataFrame(
        {
            "action": [
                "pyautogui.click(x=0.5, y=0.5)",
                "computer.tripleClick(x=0.2, y=0.3)",
                "computer.tripleClick(x=0.4, y=0.3)",
                None,
            ]
        }
    )
    converted, statistics = convert_agentnet_actions(transitions)
    assert converted["action"].to_list() == [
        '{"name": "left_click", "arguments": {"coordinate": [500, 500]}}',
        None,
        None,
        None,
    ]
    assert statistics == {
        "converted_actions": 1,
        "unconvertible_actions": {"computer.tripleClick": 2},
    }


def write_trajectories(path: Path) -> Path:
    """Write a two-step AgentNet trajectory.

    Args:
        path: Destination JSON Lines file.

    Returns:
        The destination file.
    """
    trajectory = {
        "task_id": "task",
        "traj": [
            {
                "index": 0,
                "image": "a.png",
                "value": {"code": "pyautogui.click(x=0.1, y=0.2)", "action": "Click."},
            },
            {
                "index": 1,
                "image": "b.png",
                "value": {"code": "computer.tripleClick(x=0.3, y=0.4)", "action": "Select."},
            },
            {
                "index": 2,
                "image": "c.png",
                "value": {"code": "computer.terminate(status='success')", "action": "Done."},
            },
        ],
    }
    path.write_text(json.dumps(trajectory) + "\n", encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("action_format", "expected"),
    [
        (
            "qwen3vl_tool_call",
            ['{"name": "left_click", "arguments": {"coordinate": [100, 200]}}', None],
        ),
        (
            "agentnet_code",
            ["pyautogui.click(x=0.1, y=0.2)", "computer.tripleClick(x=0.3, y=0.4)"],
        ),
    ],
)
def test_agentnet_source_uses_the_configured_action_format(
    tmp_path: Path, action_format: str, expected: list
) -> None:
    """Convert actions for the agent format by default and keep code when requested."""
    source = AgentNetSource.model_validate(
        {
            "format": "agentnet",
            "trajectories": str(write_trajectories(tmp_path / "trajectories.jsonl")),
            "action_format": action_format,
        }
    )
    transitions, statistics = load_source_transitions(source)
    assert transitions.sort("step_id")["action"].to_list() == expected
    assert statistics["transitions"] == 2
    assert ("unconvertible_actions" in statistics) == (action_format == "qwen3vl_tool_call")
