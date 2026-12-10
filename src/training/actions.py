import ast
import json

RELATIVE_COORDINATE_MAX = 999
POINTER_ACTIONS = {
    "pyautogui.click": "left_click",
    "pyautogui.doubleClick": "double_click",
    "pyautogui.rightClick": "right_click",
    "pyautogui.middleClick": "middle_click",
    "pyautogui.moveTo": "mouse_move",
    "pyautogui.dragTo": "left_click_drag",
}
BUTTON_ACTIONS = {"left": "left_click", "right": "right_click", "middle": "middle_click"}
TYPE_FUNCTIONS = ("pyautogui.write", "pyautogui.typewrite")
TERMINATION_STATUSES = ("success", "failure")


def parse_calls(code: str) -> list[tuple[str, list, dict]]:
    """Parse consecutive function calls with literal arguments without executing them.

    Args:
        code: Source text with one or more standalone calls.

    Returns:
        Ordered dotted function names and their positional and keyword arguments.
        An empty list indicates that the source is empty or includes unsupported syntax.
    """
    try:
        tree = ast.parse(code.strip())
        calls = []
        for statement in tree.body:
            if not isinstance(statement, ast.Expr) or not isinstance(statement.value, ast.Call):
                return []
            call = statement.value
            keyword_names = {keyword.arg for keyword in call.keywords}
            if None in keyword_names or len(keyword_names) != len(call.keywords):
                return []
            positional = [ast.literal_eval(argument) for argument in call.args]
            keywords = {keyword.arg: ast.literal_eval(keyword.value) for keyword in call.keywords}
            calls.append((ast.unparse(call.func), positional, keywords))
    except ValueError, TypeError, SyntaxError:
        return []
    return calls


def parse_call(code: str) -> tuple[str, list, dict] | None:
    """Parse exactly one literal call.

    Args:
        code: Source text of one standalone call.

    Returns:
        Dotted function name and arguments, or None when the source is not a single literal call.
    """
    calls = parse_calls(code)
    return calls[0] if len(calls) == 1 else None


def relative_coordinate(x: object, y: object) -> list[int] | None:
    """Map screen fractions to the agent's relative coordinate grid.

    The agent maps relative coordinates to pixels as value * size / 999, so a fraction f
    becomes round(f * 999).

    Args:
        x: Horizontal screen fraction.
        y: Vertical screen fraction.

    Returns:
        Coordinate pair in [0, 999], or None when either value is not a number in [0, 1].
    """
    if not isinstance(x, int | float) or not isinstance(y, int | float):
        return None
    if isinstance(x, bool) or isinstance(y, bool) or not (0 <= x <= 1 and 0 <= y <= 1):
        return None
    return [round(x * RELATIVE_COORDINATE_MAX), round(y * RELATIVE_COORDINATE_MAX)]


def key_list(keys: object) -> list[str] | None:
    """Normalize a key argument to a list of key names.

    Args:
        keys: Parsed argument value, a key name or a sequence of key names.

    Returns:
        Nonempty list of nonblank key names, or None for any other value.
    """
    if isinstance(keys, str):
        keys = [keys]
    if not isinstance(keys, list | tuple) or not keys:
        return None
    names = [key for key in keys if isinstance(key, str) and key.strip()]
    return names if len(names) == len(keys) else None


def argument(positional: list, keywords: dict, index: int, name: str) -> object:
    """Read an argument passed by keyword or by position.

    Args:
        positional: Positional argument values.
        keywords: Keyword argument values.
        index: Position of the argument in the function signature.
        name: Keyword name of the argument.

    Returns:
        Argument value, or None when it was not passed.
    """
    return keywords.get(name, positional[index] if index < len(positional) else None)


def build_tool_call(name: str, positional: list, keywords: dict) -> dict | None:
    """Translate one parsed AgentNet call into the CUWM agent's Qwen3-VL tool call.

    Pointer actions use the relative 1000x1000 grid of the agent's default `relative`
    coordinate type. Calls without an equivalent agent action, such as triple clicks,
    repeated presses, or sequential multi-key presses, yield None instead of an
    approximation.

    Args:
        name: Dotted function name, such as `pyautogui.click`.
        positional: Positional argument values, following the PyAutoGUI signatures.
        keywords: Keyword argument values.

    Returns:
        Tool call with `name` and `arguments`, or None when no faithful translation exists.
    """
    if name in POINTER_ACTIONS:
        action = POINTER_ACTIONS[name]
        if name == "pyautogui.click":
            clicks = argument(positional, keywords, 2, "clicks")
            button = argument(positional, keywords, 4, "button")
            clicks = 1 if clicks is None else clicks
            button = "left" if button is None else button
            if clicks == 2 and button == "left":
                action = "double_click"
            elif clicks == 1 and isinstance(button, str) and button in BUTTON_ACTIONS:
                action = BUTTON_ACTIONS[button]
            else:
                return None
        coordinate = relative_coordinate(
            argument(positional, keywords, 0, "x"), argument(positional, keywords, 1, "y")
        )
        return {"name": action, "arguments": {"coordinate": coordinate}} if coordinate else None
    if name in TYPE_FUNCTIONS:
        text = argument(positional, keywords, 0, "message")
        if not isinstance(text, str) or not text:
            return None
        return {"name": "type", "arguments": {"text": text}}
    if name == "pyautogui.press":
        keys = key_list(argument(positional, keywords, 0, "keys"))
        presses = argument(positional, keywords, 1, "presses")
        if presses not in (None, 1) or keys is None or len(keys) != 1:
            return None
        return {"name": "key", "arguments": {"keys": keys}}
    if name == "pyautogui.hotkey":
        is_key_sequence = len(positional) == 1 and isinstance(positional[0], list | tuple)
        keys = key_list(keywords.get("keys", positional[0] if is_key_sequence else positional))
        return {"name": "key", "arguments": {"keys": keys}} if keys is not None else None
    if name == "pyautogui.scroll":
        clicks = argument(positional, keywords, 0, "clicks")
        if not isinstance(clicks, int) or isinstance(clicks, bool):
            return None
        x = argument(positional, keywords, 1, "x")
        y = argument(positional, keywords, 2, "y")
        if x is None and y is None:
            return {"name": "scroll", "arguments": {"pixels": clicks}}
        coordinate = relative_coordinate(x, y)
        if coordinate is None:
            return None
        return {"name": "scroll", "arguments": {"pixels": clicks, "coordinate": coordinate}}
    if name == "computer.wait":
        seconds = argument(positional, keywords, 0, "seconds")
        if seconds is None:
            return {"name": "wait", "arguments": {}}
        if not isinstance(seconds, int | float) or isinstance(seconds, bool):
            return None
        return {"name": "wait", "arguments": {"time": seconds}}
    if name == "computer.terminate":
        status = argument(positional, keywords, 0, "status")
        if status not in TERMINATION_STATUSES:
            return None
        return {"name": "terminate", "arguments": {"status": status}}
    return None


def build_scroll_sequence(calls: list[tuple[str, list, dict]]) -> dict | None:
    """Combine ordered cursor moves and a wheel scroll in one tool call.

    Args:
        calls: Parsed calls in source order, with at least one move and a final scroll.

    Returns:
        Scroll tool call or None when any part requires extra behavior.
    """
    name, positional, keywords = calls[-1]
    if name != "pyautogui.scroll" or len(positional) + len(keywords) != 1:
        return None
    scroll = build_tool_call(name, positional, keywords)
    if scroll is None:
        return None

    coordinates = []
    for name, positional, keywords in calls[:-1]:
        coordinate_names = ("x", "y")
        if (
            name != "pyautogui.moveTo"
            or len(positional) + len(keywords) != len(coordinate_names)
            or set(keywords) != set(coordinate_names[len(positional) :])
        ):
            return None
        move = build_tool_call(name, positional, keywords)
        if move is None:
            return None
        coordinates.append(move["arguments"]["coordinate"])

    arguments = {"coordinate": coordinates[-1]} | scroll["arguments"]
    if len(coordinates) > 1:
        arguments["pointer_path"] = coordinates[:-1]
    return {"name": "scroll", "arguments": arguments}


def convert_agentnet_action(code: str) -> str | None:
    """Convert an AgentNet executable action into the tool-call text the CUWM agent sends.

    The result is serialized like `json.dumps(candidate["tool_call"])` in the Qwen3-VL CUWM
    agent, so training sees the inference action format.

    Args:
        code: AgentNet `value.code`, such as `pyautogui.click(x=0.41, y=0.22)`.

    Returns:
        JSON tool call such as `{"name": "left_click", "arguments": {"coordinate": [410, 220]}}`,
        or None when the source has no supported equivalent, including unsupported sequences.
    """
    calls = parse_calls(code)
    if not calls:
        return None
    tool_call = build_tool_call(*calls[0]) if len(calls) == 1 else build_scroll_sequence(calls)
    return json.dumps(tool_call) if tool_call is not None else None


def action_function_name(code: str) -> str:
    """Name the called function of an action for conversion statistics.

    Args:
        code: Action source text.

    Returns:
        Dotted function name, or `unparsable` when the text is not one literal call.
    """
    parsed = parse_call(code)
    return parsed[0] if parsed is not None else "unparsable"
