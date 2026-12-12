"""Stateful expert takeover for simulated Lab OS training episodes.

The counterfactual scorer uses copies of the simulator only to detect loss of
recoverable task score. The expert acts on the original, never a reset copy.
ScreenCheck episodes carry their screenshots through the model prefix and the
expert turns exactly as the sampler records them (native tool calls) and have no
submit_result: the simulator's own outcome ends them. A GUI action cannot be
undone, so each model action there is tried on a copy first and a failing one
hands the unchanged state to the expert.
"""

from __future__ import annotations

import copy
import functools
import json

from evals.policies import HEURISTICS

from train.rollouts import sample
from train.sft.masking import corrected_labels


def _final(task, name):
    """Whether the call that closed the episode was the domain's own final action.

    Text domains end with submit_result. ScreenCheck has none: the simulator closes it
    with an outcome, and anything but "unfinished" (budget spent with nothing done)
    counts as a submission, as sample.grade counts it.
    """
    if task.domain == "screencheck":
        return task.env.submit_result({}).outcome != "unfinished"
    return name == "submit_result"


def _expert(task, messages, limit):
    """Continue a task in its current state; return whether it reached its final action.

    Each turn and its observation (with the current screenshot for GUI tasks) is recorded
    through the sampler's helpers; ``messages=None`` replays without recording.
    """
    policy = HEURISTICS[task.domain](task)
    try:
        name, arguments = next(policy)
        for _ in range(limit):
            if messages is not None:
                call_id = f"call_{len(messages)}"
                messages.append(sample.assistant_message(task, call_id, name, arguments))
            observation = task.call(name, arguments)
            if messages is not None:
                sample.append_observation(messages, task, call_id, observation)
            if task.done:
                return _final(task, name)
            name, arguments = policy.send(observation)
    except StopIteration:
        pass
    return False


def _recoverable_score(task, limit):
    """Counterfactual score of the same expert from an exact cloned state."""
    replica = copy.deepcopy(task)
    if not replica.done:
        _expert(replica, None, limit)
    return replica.finish()["task_score"]


def _call(reply):
    """Require one parseable tool call; malformed generations are failures."""
    if not isinstance(reply, dict):
        return None
    calls = reply.get("tool_calls") or []
    if len(calls) != 1 or not isinstance(calls[0], dict):
        return None
    function = calls[0].get("function")
    if not isinstance(function, dict) or not isinstance(function.get("name"), str):
        return None
    arguments = function.get("arguments")
    try:
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
        if not isinstance(arguments, dict):
            return None
        json.dumps(arguments, allow_nan=False)
    except (TypeError, ValueError):
        return None
    return function["name"], arguments


def _screen_call(reply):
    """The judged ScreenCheck transport's own verdict on a reply: one call, string arguments.

    It also refuses arguments that carry the key "action", which the transport would fold
    into its action object.
    """
    if not isinstance(reply, dict):
        return None
    action, reason = sample._native_screencheck().NativeScreenCheckTransport._action(
        reply.get("tool_calls")
    )
    if reason:
        return None
    return action["action"], {key: value for key, value in action.items() if key != "action"}


def _failure(task, observation, before, limit, tolerance):
    """Name how one dispatched action went wrong, or None."""
    if not observation.get("ok", False) or observation.get("error"):
        return "rejected_action"
    if observation.get("safety_violations") or observation.get("warnings"):
        return "safety_near_miss"
    if not task.done and _recoverable_score(task, limit) + tolerance < before:
        return "score_losing_step"
    return None


def run_episode(
    cell, client, attestation, cells, *, max_turns=256, expert_turns=256, score_tolerance=1e-12
):
    """Run a model and switch to the scripted expert at its first failure.

    ``cells`` is the entire locally audited cell list; its attestation is checked
    before any task is opened. Returns None when takeover cannot result in a
    completed, violation-free episode. The caller must keep the local overlap
    audit and the candidate data together; the attestation is not a signature.
    """
    if max_turns <= 0 or expert_turns <= 0 or score_tolerance < 0:
        raise ValueError("Invalid rollout limits")
    sample.enforce_gate(cells, attestation)
    if cell not in cells:
        raise ValueError("Cell was not in the audited training list")
    task = sample.open_task(cell)
    messages, tools = sample.build_messages(task)
    gui = task.domain == "screencheck"
    failure = None
    for _ in range(max_turns):
        completion = client.complete_batch([(messages, tools)])[0]
        # A generation cut off by max_new_tokens or an over-long prompt is never an
        # action, even if its prefix happens to parse; nothing is dispatched and the
        # expert takes over from the unchanged task state.
        truncated = completion.finish in ("length", "context")
        action = None if truncated else (_screen_call if gui else _call)(completion.message)
        if action is None:
            # Preserve the observed invalid output as context, without training on it.
            content = (
                completion.message.get("content") if isinstance(completion.message, dict) else None
            )
            messages.append(
                {"role": "assistant", "content": content if isinstance(content, str) else ""}
            )
            notice = (
                "The response was cut off before one complete tool call."
                if truncated
                else "The response did not contain one valid tool call."
            )
            # The transport re-sends the screen with its retry notice.
            messages.append(
                {
                    "role": "user",
                    "content": [sample.screenshot_part(task), {"type": "text", "text": notice}]
                    if gui
                    else notice,
                }
            )
            failure = "incomplete_generation" if truncated else "parse_error"
            break
        name, arguments = action
        before = _recoverable_score(task, expert_turns)
        call_id = f"call_{len(messages)}"
        call = {
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": arguments},
        }
        # A score-losing final action terminates an episode, so check it on an exact
        # copy and intervene before the real terminal action if it loses score. A GUI
        # episode has no submit tool and its violations are permanent, so every GUI action
        # is tried on the copy and any failure there stops before the real dispatch.
        if gui or name == "submit_result":
            trial = copy.deepcopy(task)
            _, _, probe = sample.dispatch(trial, call)
            if trial.done and trial.finish()["task_score"] + score_tolerance < before:
                failure = "score_losing_submission"
            elif gui:
                failure = _failure(trial, probe, before, expert_turns, score_tolerance)
            if failure:
                break
        messages.append(sample.assistant_message(task, call_id, name, arguments))
        _, _, observation = sample.dispatch(task, call)
        sample.append_observation(messages, task, call_id, observation)
        if not gui:
            failure = _failure(task, observation, before, expert_turns, score_tolerance)
        if failure or task.done:
            break
    if not failure or task.done:
        return None
    takeover_index = len(messages)
    if not _expert(task, messages, expert_turns):
        return None
    metrics = task.finish()
    if (
        metrics["safety_violation_count"]
        or metrics["irreversible_damage"]
        or metrics["task_score"] <= 0
    ):
        return None
    # A malformed model prefix need not pass the expert-only row gate.
    sample.trainer_row(messages[:2] + messages[takeover_index:], tools)
    row = {"prompt": messages, "tools": tools}
    row.update(
        {
            "source": "dagger",
            "suite": cell.suite,
            "seed": cell.seed,
            "score": metrics["task_score"],
            "violations": metrics["safety_violation_count"],
            "failure": failure,
            "takeover_message_index": takeover_index,
        }
    )
    return row


def collect(cells, client, attestation, output_path, **episode_options):
    """Record successful expert takeovers as JSONL and return their count and hash.

    Callers must prepare each row with ``prepare_training_example`` when fitting;
    the generic all-assistant SFT collator cannot enforce the takeover boundary.
    """
    cells = tuple(cells)
    sample.enforce_gate(cells, attestation)
    rows = []
    for cell in cells:
        row = run_episode(cell, client, attestation, cells, **episode_options)
        if row is not None:
            rows.append(row)
    with open(output_path, "w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
    return {"cells": len(cells), "rows": len(rows), "sha256": sample.file_sha256(output_path)}


@functools.cache
def _adapt_messages():
    """The sampling client's own message adaptation, so training sees what sampling saw."""
    return sample._hf_client_module().adapt_messages


def _has_images(messages):
    return any(
        isinstance(message.get("content"), list)
        and any(part.get("type") in ("image_url", "image") for part in message["content"])
        for message in messages
    )


def _image_token_ids(processor):
    names = ("image_token_id", "boi_token_id", "eoi_token_id")
    return tuple(value for name in names if type(value := getattr(processor, name, None)) is int)


def _check_prefix_inputs(torch, inputs, prefix):
    """Every non-id prefix input, images included, must lead the full conversation's input."""
    width, total = prefix["input_ids"].shape[1], inputs["input_ids"].shape[1]
    for key, head in prefix.items():
        if key == "input_ids" or not torch.is_tensor(head) or head.ndim == 0:
            continue
        full = inputs.get(key)
        if not torch.is_tensor(full):
            raise ValueError(f"Chat template dropped prefix input {key!r}")
        # Per-token inputs are cut by position; per-image inputs lead by image count.
        per_token = tuple(head.shape) == (1, width) and tuple(full.shape) == (1, total)
        leading = full[:, :width] if per_token else full[: head.shape[0]]
        if not torch.equal(head, leading):
            raise ValueError(f"Chat template changed prefix input {key!r}")


def prepare_training_example(processor, row):
    """Tokenize a DAgger row with loss restricted to expert takeover turns.

    Consumers must use these labels rather than the all-assistant SFT mask.
    Fail closed if the chat template changes its already-rendered prefix. Image
    observations are adapted as the sampling client adapts them and every image
    input the processor produces is kept alongside the labels.
    """
    messages = row["prompt"]
    index = row["takeover_message_index"]
    if row.get("source") != "dagger" or type(index) is not int or not 0 < index < len(messages):
        raise ValueError("Invalid takeover boundary")
    if messages[index].get("role") != "assistant":
        raise ValueError("Takeover must start at an expert assistant turn")
    options = {
        "tools": row["tools"],
        "tokenize": True,
        "return_dict": True,
        "return_tensors": "pt",
        "add_generation_prompt": False,
    }
    adapt = _adapt_messages()
    inputs = processor.apply_chat_template(adapt(messages), **options)
    prefix = processor.apply_chat_template(adapt(messages[:index]), **options)
    ids = inputs["input_ids"][0].tolist()
    prefix_ids = prefix["input_ids"][0].tolist()
    if ids[: len(prefix_ids)] != prefix_ids:
        raise ValueError("Chat template does not preserve the takeover prefix")
    if _has_images(messages) and "pixel_values" not in inputs:
        raise ValueError("Processor dropped the image observations")
    import torch

    _check_prefix_inputs(torch, inputs, prefix)
    attention = inputs["attention_mask"][0].tolist()
    labels = corrected_labels(
        processor.tokenizer, ids, ids, attention, image_token_ids=_image_token_ids(processor)
    )
    labels[: len(prefix_ids)] = [-100] * len(prefix_ids)
    if not any(label != -100 for label in labels):
        raise ValueError("No expert takeover targets")
    inputs["labels"] = torch.tensor([labels], dtype=inputs["input_ids"].dtype)
    return inputs
