"""Restrict Halo's completion labels to Gemma 4 assistant-generated spans.

The pinned template has no generation markers, and Halo v1.3.0 includes the
first tool-response delimiter in its inclusive completion span. The original
Halo labels remain an upper bound: this module never turns a masked label on.
"""

import runpy
import sys

IGNORE = -100


def corrected_labels(
    tokenizer, ids, labels, attention_mask=None, image_token_ids=(), position_ids=None
):
    """Return a conservative role mask on an already-collated Gemma sequence.

    Position zero restarts the state for packed documents. All role headers,
    tool responses and image tokens are excluded, including their delimiters.
    """
    ids, labels = list(ids), list(labels)
    n = len(ids)
    if (
        len(labels) != n
        or (attention_mask is not None and len(attention_mask) != n)
        or (position_ids is not None and len(position_ids) != n)
    ):
        raise ValueError("Mask inputs have inconsistent lengths")
    headers = {
        tuple(tokenizer.encode(f"<|turn>{role}\n", add_special_tokens=False)): role
        for role in ("system", "user", "model", "developer")
    }
    if any(not header for header in headers):
        raise ValueError("Missing Gemma turn markers")
    turn_start = tokenizer.convert_tokens_to_ids("<|turn>")
    turn_end = tokenizer.convert_tokens_to_ids("<turn|>")
    tool_start = tokenizer.convert_tokens_to_ids("<|tool_response>")
    tool_end = tokenizer.convert_tokens_to_ids("<tool_response|>")
    special = (turn_start, turn_end, tool_start, tool_end)
    if len(set(special)) != len(special) or any(
        value is None or value == tokenizer.unk_token_id for value in special
    ):
        raise ValueError("Tokenizer lacks distinct Gemma structural tokens")
    image_ids = set(image_token_ids)
    boi = getattr(tokenizer, "boi_token", None)
    eoi = getattr(tokenizer, "eoi_token", None)
    for image_token in ("<|image|>", "<start_of_image>", "<end_of_image>"):
        token_id = tokenizer.convert_tokens_to_ids(image_token)
        if token_id is not None and token_id != tokenizer.unk_token_id:
            image_ids.add(token_id)
    image_start = tokenizer.convert_tokens_to_ids(boi) if boi else None
    image_end = tokenizer.convert_tokens_to_ids(eoi) if eoi else None
    if image_start == tokenizer.unk_token_id:
        image_start = None
    if image_end == tokenizer.unk_token_id:
        image_end = None
    image_ids.update(value for value in (image_start, image_end) if value is not None)
    output = [IGNORE] * n
    role = None
    in_tool = False
    in_image = False
    i = 0
    while i < n:
        if position_ids is not None and position_ids[i] == 0:
            role, in_tool, in_image = None, False, False
        if attention_mask is not None and not attention_mask[i]:
            i += 1
            continue
        token = ids[i]
        if token == turn_start and not in_tool and not in_image:
            role = None
            for header, name in headers.items():
                if tuple(ids[i : i + len(header)]) == header:
                    role = name
                    i += len(header)
                    break
            else:
                raise ValueError("Unrecognized Gemma turn header")
            continue
        if token == tool_start:
            in_tool = True
        if image_start is not None and token == image_start:
            in_image = True
        if role == "model" and not in_tool and not in_image and token not in image_ids:
            output[i] = labels[i]
        if token == tool_end:
            in_tool = False
        if image_end is not None and token == image_end:
            in_image = False
        if token == turn_end and not in_tool and not in_image:
            role = None
        i += 1
    return output


def install_halo_mask():
    """Patch only Halo's packed completion collator before loading its trainer."""
    import torch
    from halo.data.collators import factory

    base = factory.DataCollatorForCompletionOnlyLMWithPacking

    class AssistantOnlyPackedCollator(base):
        def torch_call(self, examples):
            batch = super().torch_call(examples)
            ids = batch["input_ids"]
            labels = batch["labels"]
            positions = batch.get("position_ids")
            attention = batch.get("attention_mask")
            for row in range(ids.shape[0]):
                corrected = corrected_labels(
                    self.tokenizer,
                    ids[row].tolist(),
                    labels[row].tolist(),
                    attention_mask=attention[row].tolist() if attention is not None else None,
                    position_ids=positions[row].tolist() if positions is not None else None,
                )
                labels[row] = torch.tensor(corrected, dtype=labels.dtype, device=labels.device)
            return batch

    factory.DataCollatorForCompletionOnlyLMWithPacking = AssistantOnlyPackedCollator


def main():
    if len(sys.argv) < 3:
        raise SystemExit("Usage: masking.py HALO_SFT_SCRIPT SFT_CONFIG")
    script = sys.argv[1]
    sys.argv = sys.argv[1:]
    install_halo_mask()
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
