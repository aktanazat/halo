"""Compare Run A with the judge recipe, independently of CWD or import order.

Set LABOS_RUN_A_YAML and LABOS_RUN_COMMAND_MD to the two recipe artifacts.
The comparison is skipped when both paths are unset.
"""

import os
import re
import unittest
from pathlib import Path

import yaml


class UniqueKeyLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        mapping = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if key in mapping:
                raise ValueError(f"duplicate YAML key: {key!r}")
            mapping[key] = self.construct_object(value_node, deep=deep)
        return mapping


def load_mapping(text):
    result = yaml.load(text, Loader=UniqueKeyLoader)
    if not isinstance(result, dict):
        raise TypeError("recipe must be a YAML mapping")
    return result


def recipe_sources():
    run_env = os.environ.get("LABOS_RUN_A_YAML")
    command_env = os.environ.get("LABOS_RUN_COMMAND_MD")
    if run_env is None and command_env is None:
        raise unittest.SkipTest("set LABOS_RUN_A_YAML and LABOS_RUN_COMMAND_MD")
    if not run_env or not command_env:
        raise ValueError("set both LABOS_RUN_A_YAML and LABOS_RUN_COMMAND_MD")
    run_text = Path(run_env).read_text(encoding="utf-8")
    command_text = Path(command_env).read_text(encoding="utf-8")
    matches = re.findall(
        r"(?m)^cat >\"\$cfg\" <<'LABOS_CONFIG'\r?\n(.*?)^LABOS_CONFIG\s*$",
        command_text,
        flags=re.DOTALL,
    )
    if len(matches) != 1:
        raise ValueError("expected exactly one inline LABOS_CONFIG in judge command")
    return run_text, matches[0]


class RecipeParityTest(unittest.TestCase):
    def test_run_a_matches_judge_recipe(self):
        run_text, judge_text = recipe_sources()
        run = load_mapping(run_text)
        judge = load_mapping(judge_text)
        self.assertEqual(run.keys(), judge.keys(), "recipe key sets differ")
        self.assertEqual(run["dataset"], ["runpod-input/train.jsonl"])
        self.assertEqual(len(judge["dataset"]), 1)
        self.assertTrue(judge["dataset"][0].startswith("hf://datasets/"))
        self.assertEqual(run["output_dir"], "runpod-output/checkpoints")
        self.assertIsInstance(judge["output_dir"], str)
        self.assertTrue(judge["output_dir"])
        for key in run.keys() - {"dataset", "output_dir"}:
            with self.subTest(key=key):
                self.assertIs(type(run[key]), type(judge[key]), key)
                self.assertEqual(run[key], judge[key], key)


if __name__ == "__main__":
    unittest.main()
