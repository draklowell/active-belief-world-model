#!/usr/bin/env python

import argparse
import json
import logging
import sys
from pathlib import Path

import polars as pl
from jinja2 import Environment, StrictUndefined

from agentnet import IMAGES_DIR
from cuwm_dataset import COORDINATE_SCALE

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
    stream=sys.stdout,
    force=True,
)
logger = logging.getLogger(__name__)

DESCRIPTION = (
    "Write an HTML page showing CUWM labels next to the screenshots of their transitions. "
    "With several label files, the labels of the same transition are shown side by side."
)
PAGE_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>CUWM labels: {{ runs | map(attribute="name") | join(" vs ") }}</title>
<style>
  body { font: 15px/1.5 system-ui, sans-serif; margin: 1.5rem;
         background: #f4f4f5; color: #18181b; }
  table { border-collapse: collapse; background: #fff; }
  th, td { border: 1px solid #d4d4d8; padding: .3rem .7rem; text-align: left; }
  article { background: #fff; border: 1px solid #d4d4d8; border-radius: 8px;
            margin: 1.5rem 0; padding: 1rem; }
  h2 { font-size: 1rem; margin: 0 0 .5rem; }
  h3 { font-size: .85rem; margin: 0 0 .3rem; color: #52525b; }
  pre { margin: .3rem 0; white-space: pre-wrap; overflow-wrap: anywhere; }
  p { margin: .3rem 0; white-space: pre-wrap; }
  img { display: block; width: 100%; }
  summary { cursor: pointer; color: #52525b; }
  .columns { display: grid; grid-auto-columns: minmax(0, 1fr); grid-auto-flow: column;
             gap: 1rem; margin: .7rem 0; }
  .screenshot { position: relative; border: 1px solid #d4d4d8; overflow: hidden; }
  .marker { position: absolute; width: 22px; height: 22px; margin: -14px 0 0 -14px;
            border: 3px solid #ef4444; border-radius: 50%; pointer-events: none; }
  .label { border-left: 4px solid #6366f1; padding-left: .8rem; }
  .label.missing { border-color: #ef4444; }
  .difference { position: relative; isolation: isolate; max-width: 60rem; }
  .difference img + img { position: absolute; inset: 0; mix-blend-mode: difference; }
</style>
</head>
<body>
<h1>CUWM labels</h1>
<table>
  <tr><th>Run</th><th>Labels</th><th>Teacher</th><th>GPU</th><th>Next observation hint</th></tr>
  {% for run in runs %}
  <tr>
    <td>{{ run.name }}</td><td>{{ run.records | length }}</td><td>{{ run.teachers }}</td>
    <td>{{ run.gpus }}</td><td>{{ run.hints }}</td>
  </tr>
  {% endfor %}
</table>
{% for transition in transitions %}
<article id="{{ transition.task_id }}-{{ transition.index }}">
  <h2>{{ loop.index }}. {{ transition.domain }}, {{ transition.action_name }},
    {{ transition.task_id }} step {{ transition.index }}</h2>
  <p>{{ transition.gui_description }}</p>
  <pre>{{ transition.tool_call }}</pre>
  <div class="columns">
    {% for title, source in [("Current", transition.image), ("Next", transition.next_image)] %}
    <div>
      <h3>{{ title }} screenshot</h3>
      <a class="screenshot" style="display: block" href="{{ source }}" target="_blank">
        <img loading="lazy" src="{{ source }}" alt="{{ title }} screenshot">
        {% if transition.marker and title == "Current" %}
        <span class="marker"
          style="left: {{ transition.marker[0] }}%; top: {{ transition.marker[1] }}%"></span>
        {% endif %}
      </a>
    </div>
    {% endfor %}
  </div>
  <details>
    <summary>Pixel difference</summary>
    <div class="difference">
      <img loading="lazy" src="{{ transition.image }}" alt="Current screenshot">
      <img loading="lazy" src="{{ transition.next_image }}" alt="Next screenshot">
    </div>
  </details>
  <div class="columns">
    {% for run in runs %}
    {% set record = run.records.get((transition.task_id, transition.index)) %}
    {% if record %}
    <div class="label">
      <h3>{{ run.name }}, {{ record.label.split() | length }} words</h3>
      <p>{{ record.label }}</p>
    </div>
    {% else %}
    <div class="label missing"><h3>{{ run.name }}</h3><p>No label</p></div>
    {% endif %}
    {% endfor %}
  </div>
  <details>
    <summary>AgentNet observation of the next step</summary>
    <p>{{ transition.next_observation }}</p>
  </details>
</article>
{% endfor %}
</body>
</html>
"""


def read_run(path: Path) -> dict:
    """Read the labels of one run and summarize how they were generated.

    Args:
        path: JSON Lines file written by label_cuwm_transitions.py.

    Returns:
        Run `name`, its `records` keyed by task id and step index, and the distinct `teachers`,
        `gpus` and `hints` of the records as text.
    """
    with path.open() as lines:
        records = [json.loads(line) for line in lines if line.strip()]
    return {
        "name": path.stem,
        "records": {(record["task_id"], record["index"]): record for record in records},
        "teachers": ", ".join(sorted({record["teacher"]["checkpoint"] for record in records})),
        "gpus": ", ".join(sorted({record["teacher"]["gpu"] for record in records})),
        "hints": ", ".join(
            sorted({"yes" if record["has_next_observation_hint"] else "no" for record in records})
        ),
    }


def locate_marker(tool_call: str) -> list[float] | None:
    """Locate the pointer position of an action on its screenshot.

    Args:
        tool_call: JSON tool call with relative coordinates.

    Returns:
        Distance from the left and top edges in percent, or None without a coordinate.
    """
    coordinate = json.loads(tool_call)["arguments"].get("coordinate")
    return coordinate and [value / COORDINATE_SCALE * 100 for value in coordinate]


def select_labelled(transitions: pl.DataFrame, runs: list[dict]) -> list[dict]:
    """Select the transitions labelled by at least one run, in task id and step index order.

    A label without a transition raises a ValueError, because it has no screenshots to show.

    Args:
        transitions: Transitions with task_id and index columns.
        runs: Runs returned by `read_run`.

    Returns:
        Rows of the labelled transitions.
    """
    labelled = set().union(*(run["records"] for run in runs))
    selected = [
        row
        for row in transitions.sort("task_id", "index").iter_rows(named=True)
        if (row["task_id"], row["index"]) in labelled
    ]
    unknown = labelled - {(row["task_id"], row["index"]) for row in selected}
    if unknown:
        raise ValueError(f"{len(unknown)} labels have no transition, such as {min(unknown)}.")
    return selected


def render_page(rows: list[dict], runs: list[dict], images_dir: Path, output_dir: Path) -> str:
    """Render the labels and screenshots of the transitions as an HTML page.

    Screenshots are linked relative to the page instead of embedded, which keeps the page small.

    Args:
        rows: Transitions returned by `select_labelled`.
        runs: Runs returned by `read_run`.
        images_dir: Directory holding the screenshots.
        output_dir: Directory the page is written to.

    Returns:
        HTML text of the page.
    """
    images_path = images_dir.resolve().relative_to(output_dir.resolve(), walk_up=True)
    transitions = [
        row
        | {
            "image": (images_path / row["image"]).as_posix(),
            "next_image": (images_path / row["next_image"]).as_posix(),
            "marker": locate_marker(row["tool_call"]),
        }
        for row in rows
    ]
    environment = Environment(autoescape=True, undefined=StrictUndefined)
    return environment.from_string(PAGE_TEMPLATE).render(transitions=transitions, runs=runs)


def main() -> None:
    """Write the HTML page of one label file or of several label files for comparison."""
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("labels", type=Path, nargs="+", help="JSON Lines label files to show")
    parser.add_argument(
        "--transitions", type=Path, default=Path("data/interim/cuwm/sample.parquet")
    )
    parser.add_argument("--images-dir", type=Path, default=IMAGES_DIR)
    parser.add_argument(
        "--output", type=Path, help="HTML file, by default next to the first label file"
    )
    args = parser.parse_args()
    output = args.output or args.labels[0].with_name(
        "_vs_".join(path.stem for path in args.labels) + ".html"
    )

    runs = [read_run(path) for path in args.labels]
    rows = select_labelled(pl.read_parquet(args.transitions), runs)
    missing = [
        name
        for row in rows
        for name in (row["image"], row["next_image"])
        if not (args.images_dir / name).exists()
    ]
    if missing:
        logger.warning("%d screenshots are missing from %s", len(missing), args.images_dir)

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_page(rows, runs, args.images_dir, output.parent))
    logger.info("Wrote %d transitions to %s", len(rows), output)


if __name__ == "__main__":
    main()
