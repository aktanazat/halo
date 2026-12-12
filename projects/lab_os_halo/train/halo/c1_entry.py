"""Run Halo SFT with the audited Gemma assistant-only mask on the VLM collator."""

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "train" / "halo"))


def install_vlm_mask():
    """Conservatively remove headers and tool/image replies from Halo labels."""
    import torch
    from halo.data.collators.vlm import VLMDataCollator
    from halo.data.vlm_render import _decode_message_fields, run_vlm_processor, vlm_row_template_kwargs
    from evals.halo.hf_client import adapt_messages
    import json
    import datasets
    import halo.data.pipeline.vlm_rows as vlm_rows

    original_processor_factory = vlm_rows.build_vlm_row_processor
    original_features = vlm_rows.vlm_map_features

    def processor_factory(*args, **kwargs):
        processor = original_processor_factory(*args, **kwargs)
        conversation_field = args[0] if args else kwargs["conversation_field"]

        def process(row):
            result = processor(row)
            conversation = row[conversation_field]
            if isinstance(conversation, str):
                conversation = json.loads(conversation)
            if len(conversation) != len(result["history"]):
                raise ValueError("C1 requires unchanged conversation turns")
            for original, mapped in zip(conversation, result["history"], strict=True):
                content = original.get("content")
                if original.get("role") != mapped["role"]:
                    raise ValueError("C1 conversation role changed during mapping")
                if isinstance(content, str) and content:
                    if mapped["content"] != [{"type": "text", "text": content}]:
                        raise ValueError("C1 text content changed during mapping")
                    # Gemma's template trims string content but not text parts.
                    mapped["content"] = content
            for message in result["history"]:
                message["content"] = json.dumps(message["content"], ensure_ascii=False, allow_nan=False)
            return result
        return process

    def features():
        result = original_features()
        result["history"].feature["content"] = datasets.Value("string")
        return result

    vlm_rows.build_vlm_row_processor = processor_factory
    vlm_rows.vlm_map_features = features

    def decoded_history(history):
        decoded = adapt_messages([
            _decode_message_fields({**message, "content": json.loads(message["content"])})
            for message in history
        ])
        if not decoded or decoded[-1]["role"] != "assistant":
            raise ValueError("C1 examples must end in exactly one assistant target")
        return decoded

    def render_prompt(processor, messages, kwargs):
        return processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **kwargs
        )

    def render(self, history, example):
        decoded = decoded_history(history)
        kwargs = {**vlm_row_template_kwargs(example), "enable_thinking": False}
        prompt = render_prompt(self.processor, decoded[:-1], kwargs)
        # A blank assistant has the same turn framing as the target. After a
        # native tool response the stock template continues the existing model
        # turn, so there may be no new model header to slice at.
        blank = self.processor.apply_chat_template(
            [*decoded[:-1], {"role": "assistant", "content": ""}],
            tokenize=False, add_generation_prompt=False, **kwargs
        )
        full = self.processor.apply_chat_template(
            decoded, tokenize=False, add_generation_prompt=False, **kwargs
        )
        close = "<turn|>\n"
        if not blank.endswith(close) or not full.startswith(blank[:-len(close)]):
            raise ValueError("C1 assistant target cannot be separated from its context")
        target = full[len(blank) - len(close):].rstrip()
        if target in {"", "<turn|>"} or not target.endswith(("<turn|>", "<tool_call|><|tool_response>")):
            raise ValueError("C1 assistant target is empty or has no stock-template terminator")
        return prompt + target

    def collate(self, examples, history_of, subject):
        batch = self._process_batch(examples, history_of, subject)
        prompts = [
            render_prompt(
                self.processor, decoded_history(history_of(example))[:-1],
                {**vlm_row_template_kwargs(example), "enable_thinking": False},
            )
            for example in examples
        ]
        prefix = run_vlm_processor(self.processor, prompts,
                                   [example.get("images") or () for example in examples],
                                   padding=True)
        labels = batch["input_ids"].clone()
        labels[batch["attention_mask"] == 0] = -100
        for index in range(len(examples)):
            input_positions = batch["attention_mask"][index].nonzero(as_tuple=True)[0]
            prefix_positions = prefix["attention_mask"][index].nonzero(as_tuple=True)[0]
            n = len(prefix_positions)
            if n >= len(input_positions) or not torch.equal(
                batch["input_ids"][index, input_positions[:n]],
                prefix["input_ids"][index, prefix_positions],
            ):
                raise ValueError("C1 target is not preceded by the exact evaluator prompt")
            labels[index, input_positions[:n]] = -100
            if int(batch["input_ids"][index, input_positions[-1]]) not in (
                self.tokenizer.convert_tokens_to_ids("<turn|>"),
                self.tokenizer.convert_tokens_to_ids("<|tool_response>"),
            ):
                raise ValueError("C1 target lacks its generation stop token")
            if any(int(token) in self.image_token_ids for token in labels[index, input_positions[n:]]):
                raise ValueError("C1 assistant target unexpectedly contains image tokens")
        batch["labels"] = labels
        return batch

    VLMDataCollator._render = render
    VLMDataCollator._collate = collate


def install_step_timer():
    """Record real optimizer-update elapsed time on the main process."""
    import json
    import time
    import transformers.trainer as hf_trainer
    from transformers import TrainerCallback

    class StepTimer(TrainerCallback):
        def on_step_begin(self, args, state, control, **kwargs):
            self.started = time.monotonic()

        def on_step_end(self, args, state, control, **kwargs):
            if state.is_world_process_zero:
                path = Path("runpod-output/step-timing.jsonl")
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a", encoding="utf-8") as out:
                    out.write(json.dumps({"step": state.global_step,
                                          "seconds": time.monotonic() - self.started}) + "\n")

    hf_trainer.DEFAULT_CALLBACKS.append(StepTimer)


if __name__ == "__main__":
    install_vlm_mask()
    install_step_timer()
    runpy.run_path(str(ROOT / "train" / "halo" / "live_loss.py"), run_name="__main__")
