"""Opt-in native Gemma 4 grammar plugin for vLLM 0.25.0 chat completions."""

import json
from functools import lru_cache

import xgrammar
from jsonschema.exceptions import SchemaError
from jsonschema.validators import validator_for
from referencing import Registry
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionNamedToolChoiceParam,
    ChatCompletionRequest,
)
from vllm.entrypoints.openai.engine.protocol import ExtractedToolCallInformation
from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import StructuredOutputsParams
from vllm.tool_parsers import ToolParserManager
from vllm.tool_parsers.gemma4_engine_tool_parser import Gemma4EngineToolParser

from inference.tool_grammar import TOOL_OPEN, build_tool_tag, decode_tool_spans

_EMPTY = {"type": "object", "properties": {}, "additionalProperties": False}


@lru_cache(maxsize=128)
def _constraint(declarations: str, required: bool, parallel: bool):
    schemas = json.loads(declarations)
    validators = {}
    for name, schema in schemas.items():
        cls = validator_for(schema)
        cls.check_schema(schema)
        validators[name] = cls(schema, registry=Registry())
    tag = build_tool_tag(schemas, required=required, parallel=parallel)
    xgrammar.Grammar.from_structural_tag(tag)
    return tag, validators


def _request_constraint(request):
    choice = request.tool_choice
    schemas = {}
    for tool in request.tools:
        fn = tool.function
        if fn.name in schemas:
            raise ValueError(f"Duplicate function declaration: {fn.name!r}")
        schemas[fn.name] = _EMPTY if fn.parameters is None else fn.parameters
    if isinstance(choice, ChatCompletionNamedToolChoiceParam):
        name = choice.function.name
        if name not in schemas:
            raise ValueError(f"Function {name!r} was not declared.")
        schemas = {name: schemas[name]}
    declarations = json.dumps(schemas, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return _constraint(declarations, choice not in (None, "auto"),
                       request.parallel_tool_calls is not False)


@ToolParserManager.register_module("gemma4-grammar")
class Gemma4GrammarToolParser(Gemma4EngineToolParser):
    """Decode only declared calls and fail closed if parsing or generation is incomplete."""

    def adjust_request(self, request):
        request = super().adjust_request(request)
        if not request.tools or request.tool_choice == "none":
            return request
        if not isinstance(request, ChatCompletionRequest) or request.stream:
            raise VLLMValidationError("Gemma tool grammar requires non-streaming chat completions.")
        if request.structured_outputs is not None or request.response_format is not None:
            raise VLLMValidationError("Gemma tool grammar conflicts with other output formats.")
        try:
            tag, _ = _request_constraint(request)
        except (SchemaError, ValueError, RuntimeError) as exc:
            raise VLLMValidationError(str(exc), parameter="tools") from exc
        request.structured_outputs = StructuredOutputsParams(structural_tag=tag)
        return request

    def extract_tool_calls(self, model_output, request):
        result = super().extract_tool_calls(model_output, request)
        if not request.tools or request.tool_choice == "none":
            return result
        _, validators = _request_constraint(request)
        try:
            spans = decode_tool_spans(model_output)
            if (len(spans) != len(result.tool_calls)
                    or (request.parallel_tool_calls is False and len(spans) > 1)):
                raise ValueError("Unexpected number of Gemma tool calls.")
            for (name, args), call in zip(spans, result.tool_calls, strict=True):
                validator = validators.get(name)
                if name != call.function.name or validator is None or not validator.is_valid(args):
                    raise ValueError("Gemma tool call does not match its declared schema.")
                # Compare canonical JSON so e.g. True does not compare equal to 1.
                wire = json.dumps(args, allow_nan=False, sort_keys=True)
                parsed = json.dumps(json.loads(call.function.arguments), allow_nan=False, sort_keys=True)
                if wire != parsed:
                    raise ValueError("Native parser changed the decoded Gemma arguments.")
        except (TypeError, ValueError, RecursionError):
            # vLLM 0.25.0 ignores replacement content when tools_called is false.
            # Mark the syntax consumed but return no executable calls.
            return ExtractedToolCallInformation(
                tools_called=True, tool_calls=[], content=model_output.partition(TOOL_OPEN)[0] or None,
            )
        return result
