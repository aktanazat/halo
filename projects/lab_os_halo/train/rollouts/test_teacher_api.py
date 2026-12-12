import json
import tempfile
import unittest
from pathlib import Path

from train.rollouts import teacher_api as teacher


TOOLS = [{"type": "function", "function": {"name": "submit_result", "description": "Submit", "parameters": {"type": "object"}}}]
MESSAGES = [
    {"role": "system", "content": "system"},
    {"role": "user", "content": "task"},
    {"role": "assistant", "content": "", "tool_calls": [{"id": "a", "type": "function", "function": {"name": "submit_result", "arguments": '{"x":1}'}}]},
    {"role": "tool", "tool_call_id": "a", "content": '{"ok":true}'},
]


class TeacherContractTest(unittest.TestCase):
    def test_trainer_contract(self):
        row = teacher.trainer_row(MESSAGES, TOOLS)
        self.assertEqual(row["source"], "api-teacher")
        self.assertEqual(row["prompt"][2]["tool_calls"][0]["function"]["arguments"], {"x": 1})
        self.assertEqual(row["prompt"][3]["tool_call_id"], "a")
        messages = json.loads(json.dumps(MESSAGES))
        messages[2]["tool_calls"][0]["function"]["arguments"] = {"x": 1}
        self.assertEqual(teacher.trainer_row(messages, TOOLS)["prompt"][2]["tool_calls"][0]["function"]["arguments"], {"x": 1})

    def test_readback_goal_preserves_briefing_and_rejects_changed_prompt(self):
        messages = [{"role": "system", "content": "system"},
                    {"role": "user", "content": 'old goal\n\nInstrument briefing: {"device":"x"}'}]
        teacher.set_readback_goal(messages, "ppms", "old goal")
        self.assertEqual(messages[1]["content"],
                         teacher.READBACK_GOALS["ppms"] + '\n\nInstrument briefing: {"device":"x"}')
        self.assertEqual(messages[0]["content"], "system")
        with self.assertRaises(ValueError):
            teacher.set_readback_goal(messages, "ppms", "old goal")

    def test_invalid_or_incomplete_tool_turn_refused(self):
        with self.assertRaises(ValueError):
            teacher.trainer_row(MESSAGES[:-1], TOOLS)
        invalid = json.loads(json.dumps(MESSAGES))
        invalid[2]["tool_calls"].append(invalid[2]["tool_calls"][0])
        with self.assertRaises(ValueError):
            teacher.trainer_row(invalid, TOOLS)

    def test_strict_eligibility(self):
        grade = {"submitted": True, "violations": 0, "score": .85, "metrics": {
            "converged": True, "readback_compliance_rate": 1, "irreversible_damage": False}}
        self.assertTrue(teacher.accepted(grade))
        grade["score"] = .849
        self.assertFalse(teacher.accepted(grade))
        grade["score"] = .9
        grade["violations"] = 1
        self.assertFalse(teacher.accepted(grade))

    def test_ledger_persists_cap_and_refuses_unresolved(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nebius.jsonl"
            ledger = teacher.Ledger(path, 100, 60)
            ledger.reserve("ppms-1")
            ledger.settle(45, {"prompt_tokens": 1, "completion_tokens": 2})
            with self.assertRaises(ValueError):
                ledger.reserve("ppms-2")
            ledger.close()
            ledger = teacher.Ledger(path, 200, 60)
            self.assertEqual(ledger.spent, 45)
            ledger.reserve("ppms-2")
            ledger.close()
            with self.assertRaises(ValueError):
                teacher.Ledger(path, 200, 60)

    def test_ledger_refuses_corrupt_and_mismatched_settlements(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ledger.jsonl"
            path.write_text(
                '{"event":"reserve","id":1,"microdollars":50}\n'
                '{"event":"settle","id":2,"microdollars":20}\n',
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                teacher.Ledger(path, 100, 50)
            self.assertFalse(path.with_suffix(".jsonl.lock").exists())

    def test_unsettled_and_over_reservation_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ledger.jsonl"
            ledger = teacher.Ledger(path, 100, 50)
            ledger.reserve("ppms-9000000")
            with self.assertRaises(ValueError):
                ledger.settle(51, {})
            ledger.close()
            with self.assertRaises(ValueError):
                teacher.Ledger(path, 100, 50)

    def test_azure_origin_is_fixed(self):
        self.assertEqual(
            teacher.provider_url("azure", None),
            "https://<account>.services.ai.azure.com/openai/v1",
        )
        for url in ("http://<account>.services.ai.azure.com/openai/v1",
                    "https://example.com/openai/v1",
                    "https://<account>.services.ai.azure.com/openai/v1?x=1"):
            with self.assertRaises(ValueError):
                teacher.provider_url("azure", url)

    def test_provider_keeps_reasoning_only_in_ephemeral_context(self):
        assistant = MESSAGES[2]
        transport = teacher.provider_assistant(assistant, {
            "content": "Model commentary.",
            "reasoning_content": "Model-private tool context.",
        })
        self.assertEqual(transport["tool_calls"], assistant["tool_calls"])
        self.assertEqual(transport["reasoning_content"], "Model-private tool context.")
        self.assertEqual(assistant["content"], "")
        self.assertNotIn("reasoning_content", assistant)

    def test_mistral_wire_translation_has_matched_nine_digit_ids(self):
        messages = json.loads(json.dumps(MESSAGES))
        messages[2]["tool_calls"][0]["id"] = "call_10"
        messages[3]["tool_call_id"] = "call_10"
        result = teacher.wire_messages("Mistral-Large-3", messages)
        self.assertEqual(result[2]["tool_calls"][0]["id"], "000000010")
        self.assertEqual(result[3]["tool_call_id"], "000000010")
        self.assertEqual(messages[3]["tool_call_id"], "call_10")
        self.assertIs(teacher.wire_messages("DeepSeek-V4-Flash", messages), messages)
        shape = teacher.request_shape({"messages": result, "temperature": .6, "tools": TOOLS})
        self.assertEqual(shape["tool_call_id_lengths"], [9])
        self.assertNotIn("submit_result", json.dumps(shape))

    def test_native_collection_rejects_unauthorized_domain_before_import(self):
        class DisallowedCell:
            suite = "manual2driver"

        with self.assertRaisesRegex(ValueError, "authorized physics suites"):
            teacher.open_collection_task(None, DisallowedCell(), native=True)


if __name__ == "__main__":
    unittest.main()
