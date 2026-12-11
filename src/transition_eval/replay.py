import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

from belief.state import OPERATIONS_SCHEMA, BeliefState, Claim, Evidence
from belief.tracker import BeliefTracker, ExecutedTransition, parse_json_response
from transition_eval.endpoint import ChatEndpoint, JsonlWriter, ReplayTextModel
from transition_eval.messages import build_step_prediction_messages
from transition_eval.steps import EvaluationItem, FrameStore, TrajectoryStep

logger = logging.getLogger(__name__)


def restore_belief(record: dict) -> BeliefState:
    """Rebuild a belief from its dictionary form in a belief record.

    Args:
        record: Mapping produced by `dataclasses.asdict` on a BeliefState.

    Returns:
        Equal belief state.
    """
    claims = tuple(
        Claim(
            claim["entity"],
            claim["attribute"],
            claim["value"],
            claim["certainty"],
            Evidence(**claim["evidence"]) if claim["evidence"] else None,
        )
        for claim in record["claims"]
    )
    return BeliefState(step=record["step"], claims=claims, text=record["text"])


def is_trace_parsed(mode: str, trace: dict) -> bool:
    """Check whether the tracker could parse every response of one tracker call.

    Args:
        mode: Tracker mode.
        trace: Trace returned by `BeliefTracker.initialize` or `BeliefTracker.update`.

    Returns:
        False when a verification or operations response could not be parsed, in which case
        the tracker kept the prior belief.
    """
    if "verification_response" in trace and trace["verification"] is None:
        return False
    if mode == "freeform":
        return True
    response = trace.get("update_response", trace.get("initialize_response"))
    return response is not None and parse_json_response(response, OPERATIONS_SCHEMA) is not None


def find_chain_targets(items: list[EvaluationItem]) -> dict[str, int]:
    """Find how far each trajectory's belief chain must be replayed.

    Args:
        items: Evaluation items.

    Returns:
        Trajectory identifiers mapped to the largest position of their evaluated steps.
    """
    targets: dict[str, int] = {}
    for item in items:
        targets[item.trajectory_id] = max(targets.get(item.trajectory_id, 0), item.position)
    return targets


def build_belief_record(
    trajectory_id: str,
    step: int,
    tracker: BeliefTracker,
    belief: BeliefState,
    trace: dict,
    observed: TrajectoryStep,
    executed: TrajectoryStep | None,
    prediction_call: dict | None,
    predicted_transition: str | None,
    calls: list[dict],
) -> dict:
    """Build the cached record of one belief b_t with the inputs that produced it.

    Args:
        trajectory_id: AgentNet trajectory identifier.
        step: Number t of executed actions the belief b_t follows; a belief kept after an
            unparsable response still has the step of the belief it was copied from.
        tracker: Tracker that produced the belief.
        belief: Belief b_t.
        trace: Raw responses returned by the tracker call.
        observed: Step whose screenshot the belief was updated with.
        executed: Executed step whose outcome the belief reflects, or None for b_0.
        prediction_call: Completion of the world-model prediction of the executed step, or None.
        predicted_transition: Prediction passed to the tracker, or None.
        calls: Metadata of the tracker requests.

    Returns:
        JSON-compatible belief record.
    """
    return {
        "trajectory_id": trajectory_id,
        "mode": tracker.mode,
        "step": step,
        "agentnet_index": observed.index,
        "screenshot": observed.image,
        "previous_screenshot": executed.image if executed else None,
        "action": executed.tool_call if executed else None,
        "action_description": executed.gui_description if executed else None,
        "is_supported_action": executed.is_supported if executed else None,
        "predicted_transition": predicted_transition,
        "prediction_call": prediction_call,
        "belief": asdict(belief),
        "rendered_belief": tracker.render_belief(belief),
        "trace": trace,
        "is_parsed": is_trace_parsed(tracker.mode, trace),
        "calls": calls,
    }


async def replay_beliefs(
    items: list[EvaluationItem],
    trajectories: dict[str, list[TrajectoryStep]],
    frames: FrameStore,
    belief_endpoint: ChatEndpoint,
    policy_endpoint: ChatEndpoint,
    modes: tuple[str, ...],
    concurrency: int,
    writer: JsonlWriter,
    existing: list[dict],
) -> None:
    """Replay the belief tracker teacher-forced over each trajectory and record every b_t.

    The order of calls mirrors the online CUWM agent. The tracker initializes b_0 from the
    first screenshot and the task instruction. Before each executed action, in `evu` mode,
    the textual world model predicts the action's outcome conditioned on the current belief,
    as the agent simulates its selected candidate. The tracker then updates the belief with the
    executed action, the screenshot it was executed on, that prediction, and the screenshot
    that followed. A truncated prediction is passed as no prediction, as the agent drops a
    truncated candidate. Chains run concurrently, longest first, and each resumes from its last
    recorded belief.

    Args:
        items: Evaluation items, which determine the trajectories and how far to replay them.
        trajectories: Trajectory identifiers mapped to their steps.
        frames: Reader of processed screenshots.
        belief_endpoint: Endpoint of the belief tracker.
        policy_endpoint: Endpoint of the textual world model, used in `evu` mode.
        modes: Tracker modes to replay.
        concurrency: Maximum number of chains replayed at once.
        writer: Destination of the belief records, one per belief b_t.
        existing: Belief records already written, used to resume.
    """
    loop = asyncio.get_running_loop()
    targets = find_chain_targets(items)
    instructions = {item.trajectory_id: item.instruction for item in items}
    last_records = {(record["trajectory_id"], record["mode"]): record for record in existing}
    chain_slots = asyncio.Semaphore(concurrency)

    with ThreadPoolExecutor(concurrency) as executor:

        async def replay_chain(trajectory_id: str, mode: str) -> None:
            steps = trajectories[trajectory_id]
            target = targets[trajectory_id]
            instruction = instructions[trajectory_id]
            previous = last_records.get((trajectory_id, mode))
            if previous is not None and previous["step"] >= target:
                return
            async with chain_slots:
                model = ReplayTextModel(belief_endpoint, loop)
                tracker = BeliefTracker(model, mode)
                if previous is None:
                    belief, trace = await loop.run_in_executor(
                        executor, tracker.initialize, frames.load(steps[0].image), instruction
                    )
                    writer.append(
                        build_belief_record(
                            trajectory_id,
                            0,
                            tracker,
                            belief,
                            trace,
                            steps[0],
                            None,
                            None,
                            None,
                            model.drain_calls(),
                        )
                    )
                else:
                    belief = restore_belief(previous["belief"])
                start = previous["step"] if previous is not None else 0
                for position in range(start, target):
                    step, next_step = steps[position], steps[position + 1]
                    screenshot = frames.load(step.image)
                    prediction_call = None
                    predicted_transition = None
                    if mode == "evu":
                        completion = await policy_endpoint.complete(
                            build_step_prediction_messages(
                                step, screenshot, tracker.render_belief(belief)
                            )
                        )
                        prediction_call = asdict(completion)
                        if completion.text and not completion.is_truncated:
                            predicted_transition = completion.text
                    transition = ExecutedTransition(
                        step=position + 1,
                        screenshot=screenshot,
                        tool_call=step.tool_call,
                        action=step.gui_description,
                        predicted_transition=predicted_transition,
                    )
                    belief, trace = await loop.run_in_executor(
                        executor,
                        tracker.update,
                        belief,
                        transition,
                        frames.load(next_step.image),
                        instruction,
                    )
                    writer.append(
                        build_belief_record(
                            trajectory_id,
                            position + 1,
                            tracker,
                            belief,
                            trace,
                            next_step,
                            step,
                            prediction_call,
                            predicted_transition,
                            model.drain_calls(),
                        )
                    )
            logger.info("Replayed %s beliefs of %s up to step %d", mode, trajectory_id, target)

        chains = sorted(
            ((trajectory_id, mode) for trajectory_id in targets for mode in modes),
            key=lambda chain: -targets[chain[0]],
        )
        await asyncio.gather(*(replay_chain(trajectory_id, mode) for trajectory_id, mode in chains))
