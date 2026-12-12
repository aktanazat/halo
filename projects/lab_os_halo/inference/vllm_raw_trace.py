"""Private, opt-in vLLM 0.25.0 non-streaming chat generation evidence."""

import json
import os
from functools import wraps
from importlib.metadata import version

from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat

_TRACE = os.environ["LABOS_VLLM_RAW_TRACE"]
if version("vllm") != "0.25.0":
    raise RuntimeError("The Lab OS raw trace hook requires vLLM 0.25.0.")
_full = OpenAIServingChat.chat_completion_full_generator


@wraps(_full)
async def _traced_full(self, request, result_generator, request_id, *args, **kwargs):
    async def traced_results():
        final = None
        async for final in result_generator:
            yield final
        if final is not None:
            names = [tool.function.name for tool in request.tools or ()]
            with open(_TRACE, "a", encoding="utf-8") as out:
                out.writelines(
                    json.dumps(
                        {
                            "request_id": request_id,
                            "choice": output.index,
                            "declared_tools": names,
                            "finish_reason": output.finish_reason,
                            "text": output.text,
                            "token_ids": list(output.token_ids),
                        },
                        separators=(",", ":"),
                    )
                    + "\n"
                    for output in final.outputs
                )

    return await _full(self, request, traced_results(), request_id, *args, **kwargs)


OpenAIServingChat.chat_completion_full_generator = _traced_full


async def capture(request, call_next):
    """vLLM middleware import hook; response traffic is passed unchanged."""
    return await call_next(request)
