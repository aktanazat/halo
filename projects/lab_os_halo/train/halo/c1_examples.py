"""Expand episodes into evaluator-identical prompt/one-action training examples."""
import json


def expand_batch(batch):
    output = {key: [] for key in batch}
    for index, serialized in enumerate(batch["prompt"]):
        messages = json.loads(serialized)
        targets = [i for i, message in enumerate(messages) if message.get("role") == "assistant"]
        if not targets:
            raise ValueError("C1 episode has no assistant target")
        for target in targets:
            for key, values in batch.items():
                value = json.dumps(messages[:target + 1], ensure_ascii=False, allow_nan=False) if key == "prompt" else values[index]
                output[key].append(value)
    return output
