"""Single-process, greedy Gemma inference using Halo's Transformers stack."""

import hashlib
import json
import logging
import os
import re
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

_TOOL_OPEN = "<|tool_call>"
_TOOL_CLOSE = "<tool_call|>"
_TOOL_FRAME = re.compile(
    re.escape(_TOOL_OPEN) + r"\s*call\s*:\s*(\w+)\s*(\{.*?\})\s*" + re.escape(_TOOL_CLOSE),
    re.DOTALL,
)
_JSON_TYPES = {
    "object": (dict,),
    "array": (list,),
    "number": (int, float),
    "integer": (int,),
    "boolean": (bool,),
    "string": (str,),
    "null": (type(None),),
}


class MalformedActionError(ValueError):
    """The model's output does not match the offered tool protocol."""


def _unique_argument_object(pairs):
    arguments = dict(pairs)
    if len(arguments) != len(pairs):
        raise MalformedActionError("A tool argument object contains duplicate keys")
    return arguments


def _validate_argument(value, schema):
    kind = schema.get("type")
    kinds = kind if isinstance(kind, list) else [kind]
    if kind is not None and not any(type(value) in _JSON_TYPES.get(item, ()) for item in kinds):
        raise MalformedActionError("A tool argument has the wrong JSON type")
    if isinstance(value, dict):
        fields = schema.get("properties", {})
        if set(schema.get("required", ())) - value.keys():
            raise MalformedActionError("A required tool argument is missing")
        if schema.get("additionalProperties") is False and value.keys() - fields.keys():
            raise MalformedActionError("A tool argument is not in the schema")
        for key in value.keys() & fields.keys():
            _validate_argument(value[key], fields[key])
    elif isinstance(value, list) and isinstance(schema.get("items"), dict):
        for item in value:
            _validate_argument(item, schema["items"])


def _decode_tool_arguments(function, schema):
    arguments = function.get("arguments")
    try:
        if isinstance(arguments, str):
            arguments = json.loads(arguments, object_pairs_hook=_unique_argument_object)
        if not isinstance(arguments, dict):
            raise MalformedActionError("Tool arguments must be a JSON object")
        _validate_argument(arguments, schema)
        return json.dumps(arguments, allow_nan=False)
    except (ValueError, TypeError) as exc:
        if isinstance(exc, MalformedActionError):
            raise
        raise MalformedActionError("Tool arguments must be a finite JSON object") from exc


def checkpoint_tree_sha256(root):
    root = Path(root).resolve()
    files = []
    for current, directories, names in os.walk(root):
        directory = Path(current)
        if any((directory / name).is_symlink() for name in directories):
            raise ValueError("Checkpoint tree may not contain directory symlinks")
        if directory == root and ".cache" in directories:
            directories.remove(".cache")
        files.extend(directory / name for name in names)
    for path in files:
        if not path.resolve().is_relative_to(root):
            raise ValueError("Checkpoint file resolves outside the checkpoint directory")
        if path.name.endswith(".safetensors.index.json"):
            index = json.loads(path.read_text(encoding="utf-8"))
            weight_map = index.get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError("Checkpoint index has no weight map")
            for shard in weight_map.values():
                if (
                    not isinstance(shard, str)
                    or not shard.endswith(".safetensors")
                    or ".." in shard
                    or "/" in shard
                    or "\\" in shard
                    or ":" in shard
                    or Path(shard).is_absolute()
                    or (root / shard) not in files
                    or not (root / shard).resolve().is_relative_to(root)
                ):
                    raise ValueError("Checkpoint index contains an unsafe shard path")
    if not any(path.suffix == ".safetensors" for path in files):
        raise ValueError("Checkpoint has no safetensors weights")
    digest = hashlib.sha256()
    for path in sorted(files, key=lambda item: item.relative_to(root).as_posix()):
        name = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(name).to_bytes(8, "big"))
        digest.update(name)
        digest.update(path.stat().st_size.to_bytes(8, "big"))
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


class ModelArgumentError(ValueError):
    """Invalid model or revision command-line arguments."""


def normalize_model(model_id, revision):
    """Return the local path or Hub repo ID and the requested revision."""
    model_id = (model_id or "").strip()
    revision = revision.strip() or None if revision is not None else None
    if not model_id:
        raise ModelArgumentError("--model must be a local directory or Hugging Face model ID")
    if Path(model_id).is_dir():
        return model_id, revision
    if revision and ("$" in revision or any(c.isspace() for c in revision)):
        raise ModelArgumentError("Invalid --revision")

    uri_revision = None
    if model_id.startswith("hf://"):
        repo_id, separator, uri_revision = model_id[5:].partition("@")
        if separator and not uri_revision:
            raise ModelArgumentError("Model URI revision cannot be empty")
        if not separator:
            uri_revision = None
    elif "://" in model_id:
        try:
            url = urlsplit(model_id)
        except ValueError as exc:
            raise ModelArgumentError("Invalid model URL") from exc
        if url.scheme != "https" or url.netloc != "huggingface.co" or url.query or url.fragment:
            raise ModelArgumentError("Model URL must be a Hugging Face model URL")
        parts = url.path.strip("/").split("/")
        if len(parts) == 2:
            repo_id = "/".join(parts)
        elif len(parts) >= 4 and parts[2] == "tree" and all(parts[3:]):
            repo_id = "/".join(parts[:2])
            uri_revision = "/".join(parts[3:])
        else:
            raise ModelArgumentError("Invalid Hugging Face model URL")
        if parts[0] in ("datasets", "spaces"):
            raise ModelArgumentError("Datasets and spaces are not model URLs")
    else:
        repo_id = model_id
    components = repo_id.split("/")
    if len(components) != 2 or any(
        not re.fullmatch(r"[A-Za-z0-9_](?:[A-Za-z0-9._-]{0,94}[A-Za-z0-9_])?", part)
        or "--" in part
        or ".." in part
        for part in components
    ):
        raise ModelArgumentError(
            "--model must be an org/name Hugging Face model ID or local directory"
        )
    if uri_revision and ("$" in uri_revision or any(c.isspace() for c in uri_revision)):
        raise ModelArgumentError("Invalid model URI revision")
    if uri_revision and revision:

        def comparable(value):
            return value.lower() if re.fullmatch(r"[0-9a-fA-F]{40}", value) else value

        if comparable(uri_revision) != comparable(revision):
            raise ModelArgumentError("Model URI revision conflicts with --revision")
    return repo_id, revision or uri_revision


def load_model(model_id, revision, expected_sha256):
    import torch
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    for key in ("HF_TOKEN", "HF_HUB_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        os.environ.pop(key, None)
    model, requested_revision = normalize_model(model_id, revision)
    path = Path(model)
    temporary = None
    resolved_revision = None
    revision_source = "not_applicable_local"
    if not path.is_dir():
        if requested_revision and re.fullmatch(r"[0-9a-fA-F]{40}", requested_revision):
            resolved_revision = requested_revision.lower()
            revision_source = "pinned"
        else:
            revision_source = "resolved" if requested_revision else "default_main"
            resolved_revision = (
                HfApi().model_info(model, revision=requested_revision or "main", token=False).sha
            )
            if not isinstance(resolved_revision, str) or not re.fullmatch(
                r"[0-9a-fA-F]{40}", resolved_revision
            ):
                raise ValueError("Hugging Face did not return a full commit SHA")
            resolved_revision = resolved_revision.lower()
        temporary = tempfile.TemporaryDirectory(prefix="model-")
        path = Path(
            snapshot_download(
                repo_id=model, revision=resolved_revision, token=False, local_dir=temporary.name
            )
        )
    path = path.resolve()
    if (path / "adapter_config.json").exists():
        raise ValueError(
            "Adapter checkpoint is not supported; a merged BF16 checkpoint is required"
        )
    tree_hash = checkpoint_tree_sha256(path)
    if expected_sha256 is not None and tree_hash != expected_sha256.lower():
        raise ValueError("Checkpoint tree SHA-256 does not match the supplied pin")
    config_hash = hashlib.sha256((path / "config.json").read_bytes()).hexdigest()
    processor = AutoProcessor.from_pretrained(str(path), local_files_only=True, token=False)
    if not getattr(processor.tokenizer, "response_template", None):
        raise ValueError("Checkpoint tokenizer has no native response template")
    model = AutoModelForMultimodalLM.from_pretrained(
        str(path),
        local_files_only=True,
        token=False,
        dtype=torch.bfloat16,
        device_map="cuda",
        use_safetensors=True,
        attn_implementation="sdpa",
    )
    model.eval()
    identity = {
        "model": model_id,
        "revision": revision,
        "requested_revision": requested_revision,
        "resolved_revision": resolved_revision,
        "revision_source": revision_source,
        "resolved_path": str(path),
        "config_sha256": config_hash,
        "checkpoint_tree_sha256": tree_hash,
    }
    client = GemmaClient(model, processor, torch)
    client._temporary_directory = temporary
    return client, identity


def adapt_messages(messages):
    adapted = []
    for message in messages:
        item = dict(message)
        if isinstance(item.get("content"), list):
            item["content"] = [
                {"type": "image", "url": part["image_url"]["url"]}
                if part.get("type") == "image_url"
                else part
                for part in item["content"]
            ]
        if item.get("tool_calls"):
            calls = []
            for call in item["tool_calls"]:
                function = dict(call["function"])
                if isinstance(function.get("arguments"), str):
                    function["arguments"] = json.loads(function["arguments"])
                calls.append({**call, "function": function})
            item["tool_calls"] = calls
        adapted.append(item)
    return adapted


class GemmaClient:
    def __init__(self, model, processor, torch):
        self.model = model
        self.processor = processor
        self.torch = torch
        self.max_tokens = None

    def complete(self, messages, tools, seed, *, single_tool=False):
        try:
            return self._complete_once(messages, tools, seed, single_tool)
        except MalformedActionError as exc:
            logger.warning("Malformed model action; retrying once: %s", exc)
            retry = [
                *messages,
                {"role": "assistant", "content": "No action was executed."},
                {
                    "role": "user",
                    "content": f"Invalid action: {exc}. Use the available tool schema and try again.",
                },
            ]
        try:
            return self._complete_once(retry, tools, seed, single_tool)
        except MalformedActionError as exc:
            logger.warning("Malformed model action after retry; no action executed: %s", exc)
            return {"role": "assistant", "content": f"Invalid action: {exc}.", "tool_calls": []}

    def _complete_once(self, messages, tools, seed, single_tool):
        inputs = self.processor.apply_chat_template(
            adapt_messages(messages),
            tools=tools,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
        )
        inputs = {key: value.to(self.model.device) for key, value in inputs.items()}
        self.torch.manual_seed(seed)
        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=self.max_tokens,
                eos_token_id=[1, 106, 50],
            )
        generated = output[0, inputs["input_ids"].shape[1] :]
        text = self.processor.tokenizer.decode(generated, skip_special_tokens=False)
        return self._parse_reply(text, inputs["input_ids"][0], tools, single_tool)

    def _parse_reply(self, text, prefix, tools, single_tool):
        # Tool syntax in private reasoning is not an action. The response template
        # may place the opening thought marker in the prefix instead of the output.
        visible = text.rsplit("<channel|>", 1)[-1]
        if "<|channel>" in visible:
            visible = visible.split("<|channel>", 1)[0]
        frames = list(_TOOL_FRAME.finditer(visible))
        if visible.count(_TOOL_OPEN) != len(frames) or visible.count(_TOOL_CLOSE) != len(frames):
            raise MalformedActionError(
                "Expected complete Gemma tool call markers and an argument object"
            )
        offered = {tool["function"]["name"]: tool["function"]["parameters"] for tool in tools or ()}
        if single_tool and not frames:
            try:
                action = json.loads(
                    re.sub(r"(?:<turn\|>|<eos>)+\s*$", "", visible.strip()).strip(),
                    object_pairs_hook=_unique_argument_object,
                )
            except json.JSONDecodeError as exc:
                raise MalformedActionError("Expected one function call or a JSON action") from exc
            if not isinstance(action, dict):
                raise MalformedActionError("Expected a JSON action object")
            name = action.pop("action", None)
            if not isinstance(name, str) or name not in offered:
                raise MalformedActionError("The model named a tool that was not offered")
            encoded = _decode_tool_arguments({"arguments": action}, offered[name])
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_0",
                        "type": "function",
                        "function": {"name": name, "arguments": encoded},
                    }
                ],
            }
        if single_tool and len(frames) != 1:
            raise MalformedActionError("Expected exactly one tool call")
        try:
            result = self.processor.parse_response(text, prefix=prefix)
        except ValueError as exc:
            if not frames:
                raise MalformedActionError("The Gemma response parser rejected the output") from exc
            result = {}
        if not isinstance(result, dict):
            raise TypeError("Processor returned an invalid response")
        native = result.get("tool_calls") or []
        if not frames and native:
            raise MalformedActionError("No executable tool frame was found outside reasoning")
        if frames and (
            len(native) != len(frames)
            or any(
                frame.group(0) != f"{_TOOL_OPEN}call:{frame[1]}{frame[2]}{_TOOL_CLOSE}"
                for frame in frames
            )
        ):
            # Parse each explicitly framed action with the checkpoint's native
            # argument parser, even if whitespace or prose separates the frames.
            native = []
            for frame in frames:
                normalized = f"{_TOOL_OPEN}call:{frame[1]}{frame[2]}{_TOOL_CLOSE}"
                try:
                    parsed = self.processor.parse_response(normalized, prefix="")
                    parsed_calls = parsed.get("tool_calls") or []
                except (AttributeError, ValueError) as exc:
                    raise MalformedActionError(
                        "The Gemma tool call parser rejected the action"
                    ) from exc
                if len(parsed_calls) != 1:
                    raise MalformedActionError(
                        "The Gemma tool call parser did not return one framed action"
                    )
                native.extend(parsed_calls)
        content = result.get("content") or ""
        if not frames and tools and not content.strip():
            raise MalformedActionError("The model did not return the required tool call")
        calls = []
        for index, (frame, call) in enumerate(zip(frames, native, strict=True)):
            function = call.get("function") if isinstance(call, dict) else None
            name = function.get("name") if isinstance(function, dict) else None
            if name != frame[1] or name not in offered:
                raise MalformedActionError("The model named a tool that was not offered")
            encoded = _decode_tool_arguments(function, offered[name])
            calls.append(
                {
                    "id": f"call_{index}",
                    "type": "function",
                    "function": {"name": name, "arguments": encoded},
                }
            )
        # Do not forward a frame the native parser misclassified as prose.
        if any(marker in content for marker in (_TOOL_OPEN, _TOOL_CLOSE)):
            content = ""
        return {"role": "assistant", "content": content, "tool_calls": calls}
