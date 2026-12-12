import hashlib
import json
import sys
from pathlib import Path
from typing import ClassVar

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from masking import corrected_labels
from mix_run_c import build, normalize, save
from pilot_native import OLD, convert


class FakeTokenizer:
    unk_token_id = -1
    special: ClassVar = {"<|turn>": 1, "<turn|>": 2, "<|tool_response>": 3, "<tool_response|>": 4}

    def convert_tokens_to_ids(self, token):
        return self.special.get(token, self.unk_token_id)

    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        if text.startswith("<|turn>"):
            return [1] + [ord(char) + 100 for char in text[len("<|turn>") :]]
        return [ord(char) + 100 for char in text]

    def apply_chat_template(self, messages, tools, **kwargs):
        del kwargs
        ids = [ord(char) + 100 for char in json.dumps(tools, sort_keys=True)]
        for message in messages:
            role = "model" if message["role"] == "assistant" else message["role"]
            if role == "tool":
                ids.extend([3] + self.encode(message["content"]) + [4])
            else:
                ids.extend(self.encode(f"<|turn>{role}\n"))
                ids.extend(self.encode(json.dumps(message.get("content"), sort_keys=True)))
                ids.extend(self.encode(json.dumps(message.get("tool_calls", []), sort_keys=True)))
                ids.append(2)
        return {"input_ids": ids}


def test_mix_is_deterministic_and_roundtrips_manifest(tmp_path):
    tools = [{"type": "function", "function": {"name": "click"}}]
    text = {
        "prompt": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": 'briefing {"domain": "hplc"}'},
            {"role": "assistant", "content": "answer"},
        ],
        "tools": tools,
    }
    screen = {
        "messages": [
            {"role": "system", "content": OLD},
            {"role": "user", "content": [{"type": "image", "image": "sample"}]},
            {"role": "assistant", "content": '{"action":"click","x":1}'},
        ]
    }
    sources = []
    for name, row in (("text", text), ("screencheck", screen)):
        path = tmp_path / f"{name}.jsonl"
        raw = (json.dumps(row) + "\n").encode()
        path.write_bytes(raw)
        sources.append((name, path, hashlib.sha256(raw).hexdigest(), 1))
    tokenizer = FakeTokenizer()
    for source, row in (("text", text), ("screencheck", screen)):
        normalized = normalize(row, source, tools)
        old_messages = row["prompt"] if source == "text" else convert(row, tools)
        old_tools = row["tools"] if source == "text" else tools
        old_ids = tokenizer.apply_chat_template(old_messages, tools=old_tools)["input_ids"]
        new_ids = tokenizer.apply_chat_template(normalized["prompt"], tools=normalized["tools"])[
            "input_ids"
        ]
        assert old_ids == new_ids
        assert corrected_labels(tokenizer, old_ids, old_ids) == corrected_labels(
            tokenizer, new_ids, new_ids
        )
    first = build(sources, tools, seed=17, tokenizer=tokenizer)
    second = build(sources, tools, seed=17, tokenizer=tokenizer)
    assert first == second
    save(first, tmp_path / "out", 17, None, True)
    data_lines = (tmp_path / "out/train.jsonl").read_bytes().splitlines(keepends=True)
    output = [json.loads(line) for line in data_lines]
    manifest = [
        json.loads(line) for line in (tmp_path / "out/manifest.jsonl").read_text().splitlines()
    ]
    assert len({entry["seed"] for entry in manifest}) == len(manifest)
    for index, (row, entry) in enumerate(zip(output, manifest, strict=True)):
        name, path, sha, _ = next(source for source in sources if source[0] == entry["source"])
        original = json.loads(path.read_text().splitlines()[entry["source_row_index"]])
        assert entry["source_sha256"] == sha
        assert entry["output_row_index"] == index
        assert entry["filter_decision"] == "accepted"
        assert entry["split"] == "train"
        assert entry["row_sha256"] == hashlib.sha256(data_lines[index]).hexdigest()
        assert entry["seed"] == 2 * entry["source_row_index"] + (name == "screencheck")
        assert row == normalize(original, name, tools)
