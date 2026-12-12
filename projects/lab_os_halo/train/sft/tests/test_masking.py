"""Regression tests for the Gemma 4 role and tool-response loss boundary."""

import sys
from pathlib import Path
from typing import ClassVar

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from masking import IGNORE, corrected_labels


class Tokenizer:
    unk_token_id = 0
    boi_token = "<image>"
    eoi_token = "</image>"
    vocabulary: ClassVar = {
        "<|turn>": 1,
        "<turn|>": 2,
        "<|tool_response>": 3,
        "<tool_response|>": 4,
        "<image>": 5,
        "</image>": 6,
    }
    roles: ClassVar = {"system": 10, "user": 11, "model": 12, "developer": 13}

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return [1, self.roles[text.removeprefix("<|turn>").strip()]]

    def convert_tokens_to_ids(self, token):
        return self.vocabulary.get(token, 0)


@pytest.mark.parametrize(
    ("ids", "expected"),
    [
        # User asks, assistant calls a tool, tool returns, assistant continues.
        (
            [1, 10, 20, 2, 1, 11, 21, 2, 1, 12, 22, 23, 3, 24, 4, 25, 2],
            [
                -100,
                -100,
                -100,
                -100,
                -100,
                -100,
                -100,
                -100,
                -100,
                -100,
                22,
                23,
                -100,
                -100,
                -100,
                25,
                2,
            ],
        ),
        # Two packed conversations, including image content and response headers.
        (
            [
                1,
                11,
                5,
                31,
                6,
                2,
                1,
                12,
                32,
                2,
                1,
                11,
                33,
                2,
                1,
                12,
                34,
                3,
                35,
                4,
                36,
                2,
            ],
            [
                -100,
                -100,
                -100,
                -100,
                -100,
                -100,
                -100,
                -100,
                32,
                2,
                -100,
                -100,
                -100,
                -100,
                -100,
                -100,
                34,
                -100,
                -100,
                -100,
                36,
                2,
            ],
        ),
    ],
)
def test_assistant_only(ids, expected):
    before = ids.copy()
    before[0] = IGNORE
    positions = list(range(len(ids)))
    if len(ids) == 22:
        positions[10:] = range(len(ids) - 10)
        before[10] = IGNORE
    assert corrected_labels(Tokenizer(), ids, before, position_ids=positions) == expected
    assert (
        corrected_labels(Tokenizer(), ids, before, position_ids=positions)[ids.index(3)] == IGNORE
    )
