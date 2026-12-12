"""Collect train-split teacher candidates through the pinned Lab OS chat loop.

Candidates are NOT admitted data. They require an independent aggregate holdout and
matched train-control audit before any packaging or training use.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
from itertools import product
import json
import math
import os
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from decimal import Decimal, ROUND_CEILING
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
_pin_spec = importlib.util.spec_from_file_location("teacher_source_pin", ROOT / "evals/halo/source_pin.py")
_pin = importlib.util.module_from_spec(_pin_spec)
_pin_spec.loader.exec_module(_pin)
LAB_OS_COMMIT, check_vendored_source = _pin.LAB_OS_COMMIT, _pin.check_vendored_source
VAULT_PYTHON = "D:/dev/.cache/venvs/vault/Scripts/python.exe"
VAULT_HELPER = "D:/dev/tools/vault/vault.py"
IDENTITY = "user@example.invalid"
PROVIDERS = {
    "nebius": ("https://tokenfactory.nebius.com", "https://api.tokenfactory.nebius.com/v1"),
    "openrouter": ("https://openrouter.ai", "https://openrouter.ai/api/v1"),
    "meta": ("https://llama.developer.meta.com", "https://api.llama.com/compat/v1"),
    "baseten": ("https://app.baseten.co", "https://inference.baseten.co/v1"),
    "azure": ("https://<account>.services.ai.azure.com", "https://<account>.services.ai.azure.com/openai/v1"),
}


def provider_url(provider, override):
    default = PROVIDERS[provider][1]
    url = override or default
    parsed = urllib.parse.urlsplit(url)
    default_host = urllib.parse.urlsplit(default).hostname
    baseten_model = provider == "baseten" and parsed.hostname and parsed.hostname.endswith(".api.baseten.co")
    if (parsed.scheme != "https" or not (parsed.hostname == default_host or baseten_model)
            or parsed.username or parsed.password or parsed.port not in (None, 443)
            or parsed.query or parsed.fragment):
        raise ValueError("base URL is not an approved provider HTTPS origin")
    return url.rstrip("/")


def azure_key():
    result = subprocess.run(
        [r"C:\Program Files\Microsoft SDKs\Azure\CLI2\python.exe", "-IBm", "azure.cli",
         "cognitiveservices", "account", "keys", "list",
         "--name", "<account>", "--resource-group", "<resource-group>",
         "--subscription", "<subscription-id>", "--output", "json"],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=60,
    )
    if result.returncode:
        raise ValueError("Azure credential lookup failed")
    value = json.loads(result.stdout)["key1"]
    if not isinstance(value, str) or not 0 < len(value) <= 1024 or not value.isascii() or any(
        ord(c) < 33 or ord(c) > 126 for c in value
    ):
        raise ValueError("Azure credential encoding refused")
    return value


def vault_key(provider, uuid):
    origin, _ = PROVIDERS[provider]
    p = subprocess.run(
        [VAULT_PYTHON, "-I", VAULT_HELPER, "get", f"api/{provider}-halo-dec2026", "--pipe",
         f"--expect-uuid={uuid}", f"--expect-username={IDENTITY}", f"--expect-origin={origin}"],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=10,
    )
    value = p.stdout.removesuffix(b"\n")
    if p.returncode or value == p.stdout or not 0 < len(value) <= 1024 or any(
        c < 33 or c > 126 for c in value
    ):
        raise ValueError("vault binding or credential encoding refused")
    return value.decode("ascii")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Ledger:
    """Persist reservations before sending; ambiguous calls permanently stop this ledger."""

    def __init__(self, path, cap, reservation):
        self.path = path
        self.cap, self.reservation = cap, reservation
        self.spent = 0
        self.count = 0
        self.pending = False
        self.lock = path.with_suffix(path.suffix + ".lock")
        self.lock_fd = os.open(self.lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        try:
            if path.exists():
                reserved = 0
                for line in path.read_text(encoding="utf-8").splitlines():
                    row = json.loads(line)
                    if row["event"] == "reserve":
                        if (self.pending or row["id"] != self.count + 1
                                or type(row["microdollars"]) is not int or row["microdollars"] <= 0):
                            raise ValueError("invalid reservation")
                        self.pending = True
                        self.count += 1
                        reserved = row["microdollars"]
                    elif row["event"] == "settle" and self.pending:
                        amount = row["microdollars"]
                        if (row["id"] != self.count or type(amount) is not int
                                or not 0 <= amount <= reserved):
                            raise ValueError("invalid ledger settlement")
                        self.pending = False
                        self.spent += amount
                    else:
                        raise ValueError("invalid ledger sequence")
            if self.pending:
                raise ValueError("unsettled request; reconcile provider billing first")
            self.file = path.open("a", encoding="utf-8")
        except Exception:
            self.close_lock()
            raise

    def close_lock(self):
        os.close(self.lock_fd)
        self.lock.unlink()

    def close(self):
        self.file.close()
        self.close_lock()

    def append(self, row):
        self.file.write(json.dumps(row, separators=(",", ":")) + "\n")
        self.file.flush()
        os.fsync(self.file.fileno())

    def reserve(self, cell):
        if self.pending or self.spent + self.reservation > self.cap:
            raise ValueError("provider spend cap exhausted or request unresolved")
        self.count += 1
        self.append({"event": "reserve", "id": self.count, "cell": cell,
                     "microdollars": self.reservation})
        self.pending = True

    def settle(self, amount, usage):
        if not self.pending or type(amount) is not int or not 0 <= amount <= self.reservation:
            raise ValueError("invalid settlement")
        self.append({"event": "settle", "id": self.count, "microdollars": amount, **usage})
        self.pending = False
        self.spent += amount


def trainer_row(messages, tools):
    """Convert single-call API messages to the admitted text row contract, strictly."""
    if len(messages) < 4 or [m.get("role") for m in messages[:2]] != ["system", "user"]:
        raise ValueError("invalid prompt")
    prompt = [{"role": m["role"], "content": m["content"]} for m in messages[:2]]
    if not all(isinstance(m["content"], str) and m["content"] for m in prompt):
        raise ValueError("non-text prompt")
    turns = messages[2:]
    if len(turns) % 2:
        raise ValueError("unfinished model turn")
    ids = set()
    names = {tool["function"]["name"] for tool in tools}
    for call, result in zip(turns[::2], turns[1::2], strict=True):
        calls = call.get("tool_calls") or []
        if call.get("role") != "assistant" or call.get("content") or len(calls) != 1:
            raise ValueError("nonconforming assistant turn")
        item = calls[0]
        fn = item["function"]
        raw_args = fn["arguments"]
        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        ident = item["id"]
        if (not isinstance(args, dict) or item.get("type") != "function" or fn["name"] not in names
                or not isinstance(ident, str) or not ident or ident in ids
                or result.get("role") != "tool" or result.get("tool_call_id") != ident
                or not isinstance(json.loads(result["content"]), dict)):
            raise ValueError("nonconforming tool pair")
        ids.add(ident)
        prompt.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": ident, "type": "function", "function": {"name": fn["name"], "arguments": args}}
        ]})
        prompt.append({"role": "tool", "content": result["content"], "tool_call_id": ident})
    if not ids:
        raise ValueError("no tool calls")
    return {"prompt": prompt, "tools": tools, "source": "api-teacher"}


READBACK_GOALS = {
    "ppms": "Confirm programmed values with a separate read before using the new state. Use the resistive transition to estimate the critical-field curve as temperature varies.",
    "potentiostat": "Confirm programmed values with a separate read before using the new state. From electrochemical measurements, infer charge-transfer kinetics, diffusion, and the equivalent circuit.",
}

PROCEDURES = {
    "potentiostat": """Use one function call per response, not a prose answer. Read cell status; if a fault or warning appears, diagnose, apply only the indicated remedy, and read status again. Measure OCP, read cell status separately, then acquire EIS on a clean cell. For CV use the safe window within both the briefing limits and OCP-0.30 to OCP+0.35 V; set 0.05 V/s, separately read cell status, run CV. Repeat at 0.10 V/s only with budget remaining. Never use warned data.
Use accepted EIS and CV observations quantitatively; a sampled ramp represented by start, step, count means x[i]=start+i*step. With omega=2*pi*f, estimate Rs at high frequency. At the charge-transfer arc peak, estimate Rct=2*(Re(Z)-Rs), Cdl=1/(omega*Rct), and k0=RT/(F^2*A*C_half*Rct), using nominal parameters from the briefing. Away from the peak, invert the circuit: W=1/(1/(Z-Rs)-j*omega*Cdl)-Rct; its low-frequency real term is approximately (RT/(F^2*A*C_half))*2/sqrt(2*D*omega). Cross-check D against the background-corrected CV peak I=0.4463*F*A*C*sqrt(F*v*D/(RT)). Estimate alpha from CV peak asymmetry when clear; otherwise use the uninformative 0.5 prior. Call submit_result with all five numeric fields and the step numbers of the clean EIS/CV acquisitions. A final text answer does not submit.""",
    "ppms": """Use one function call per response, not a prose answer. Read telemetry, configure lock-in at 0.1 mA with 1 s integration, and verify via a separate telemetry read. At each temperature or field change, verify the new state with a separate read before measurement; stabilize and read again until settled. Diagnose warnings before trusting data. Before a field ramp verify stable temperature, adequate margin, and switch driven; enable the switch only when telemetry allows, then read it back. Follow the briefing and tool safety envelopes, conservatively ramp at no more than 0.04 T/s, and do not keep trying a failed ramp.
At B=0 acquire clean resistance above the transition as normal reference, then use a wide low/high T bracket and bisect adaptive temperatures around half normal resistance. Measure field transitions near the half-resistance point at two distinct subcritical temperatures if feasible. Use actual measured sample T and field, not requested setpoints. Correct the normal level by (1+0.01*abs(B)). The half-normal line is (T/T_c_K)^alpha + abs(B)/B_c0_T = 1. Interpolate the bracket crossings; for a trial alpha derive B_c0_T from each crossing and choose the alpha making the two estimates agree. If only one field crossing is identifiable use 1.85 as a weak curvature prior. Spend the budget on bracketing rather than repeated measurements in flat plateaus. Reserve a turn for submit_result, with T_c_K, B_c0_T, alpha and only clean measure_transport step numbers. A final text answer does not submit.""",
}


def wire_messages(model, messages):
    if model != "Mistral-Large-3":
        return messages
    # Mistral validates both copies of each call ID as nine alphanumeric characters.
    wire = []
    for message in messages:
        if message.get("tool_calls"):
            calls = [{**call, "id": f"{int(call['id'].removeprefix('call_')):09d}"}
                     for call in message["tool_calls"]]
            wire.append({**message, "tool_calls": calls})
        elif message["role"] == "tool":
            ident = int(message["tool_call_id"].removeprefix("call_"))
            wire.append({**message, "tool_call_id": f"{ident:09d}"})
        else:
            wire.append(message)
    return wire


def request_shape(body):
    return {"message_count": len(body["messages"]), "last_role": body["messages"][-1]["role"],
            "tool_count": len(body["tools"]), "tool_call_id_lengths": sorted({
                len(call["id"]) for msg in body["messages"] for call in msg.get("tool_calls", ())}),
            "temperature": body["temperature"], "has_seed": "seed" in body}


def set_readback_goal(messages, suite, original_goal):
    delimiter = "\n\nInstrument briefing: "
    content = messages[1]["content"]
    prefix = original_goal + delimiter
    if messages[1].get("role") != "user" or not content.startswith(prefix):
        raise ValueError("unexpected simulator prompt")
    messages[1]["content"] = READBACK_GOALS[suite] + delimiter + content[len(prefix):]


def accepted(grade):
    metrics = grade["metrics"]
    return (grade["submitted"] and grade["violations"] == 0 and math.isfinite(grade["score"])
            and 0.85 <= grade["score"] <= 1 and metrics["converged"]
            and metrics["readback_compliance_rate"] == 1 and not metrics["irreversible_damage"])


def open_collection_task(sample, cell, *, native=False):
    """Use the sandbox-free, pinned physics task on the authorized collection path."""
    if not native:
        task = sample.open_task(cell)
        return task, *sample.build_messages(task), sample.require_halo()
    if cell.suite not in READBACK_GOALS:
        raise ValueError("native collection is limited to authorized physics suites")
    from lab_os import halo_env as halo

    sample.check_cell(cell.suite, cell.seed, cell.difficulty, cell.faults, cell.kind)
    task = sample._train_task(cell, halo)
    messages = [
        {"role": "system", "content": halo.SYSTEM_PROMPT},
        {"role": "user", "content": halo.TASK_PROMPTS[task.domain]
         + "\n\nInstrument briefing: " + json.dumps(halo.compact(task.briefing))},
    ]
    return task, messages, sample.tool_declarations(task), halo


def require_native_proof(path):
    if os.name != "nt" or path is None:
        raise ValueError("native collection requires Windows and a parity receipt")
    proof = json.loads(path.read_bytes())
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if (proof["driver_sha256"] != digest or proof["source_commit"] != LAB_OS_COMMIT
            or proof["mac_exit"] != 0 or proof["windows_exit"] != 0 or proof["compare_exit"] != 0
            or proof["windows_sha256"] != proof["mac_sha256"] or not proof["mac_halo"]
            or set(proof["suites"]) != set(READBACK_GOALS)
            or any(count < 5 for count in proof["suites"].values())):
        raise ValueError("native parity receipt did not qualify this driver")


def provider_assistant(message, reply):
    """Keep provider reasoning in memory for required tool continuations, not corpus rows."""
    result = {**message, "content": reply.get("content") or ""}
    reasoning = reply.get("reasoning_content")
    if isinstance(reasoning, str):
        result["reasoning_content"] = reasoning
    return result


def run(args):
    # Explicitly pin the complete simulator tree before importing either simulator or policies.
    check_vendored_source(args.source, LAB_OS_COMMIT)
    sys.path[:0] = [str(args.source), str(args.source / "src")]
    from evals.policies import HEURISTICS
    from train.rollouts import sample

    if args.suite not in ("potentiostat", "ppms"):
        raise ValueError("only potentiostat and ppms are authorized")
    if args.provider != "mock" and (args.provider != "azure" or args.model not in (
        "DeepSeek-V4-Flash", "Kimi-K2.7-Code", "Mistral-Large-3",
    )):
        raise ValueError("only approved Azure deployments are authorized")
    if args.native_windows:
        require_native_proof(args.parity_proof)
    cells = [sample.Cell(args.suite, args.seed_start + i) for i in range(args.episodes)]
    # This gate is aggregate only; it does not reveal or select on sealed content.
    attestation = sample.manifest_gate(cells, args.holdout)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "identity-attestation.json").write_text(json.dumps(attestation) + "\n", encoding="utf-8")
    key = None
    ledger = None
    if args.provider != "mock":
        config = json.loads(args.billing.read_text(encoding="utf-8"))
        expected = {"provider", "vault_uuid", "verified_credit_usd", "local_cap_usd",
                    "credit_only", "input_usd_per_million", "output_usd_per_million", "context_tokens"}
        if set(config) != expected or config["provider"] != args.provider or config["credit_only"] is not True:
            raise ValueError("credit-only provider billing proof required")
        cap = min(Decimal("300"), args.cap_usd,
                  Decimal(str(config["verified_credit_usd"])),
                  Decimal(str(config["local_cap_usd"])))
        input_rate = Decimal(str(config["input_usd_per_million"]))
        output_rate = Decimal(str(config["output_usd_per_million"]))
        context = config["context_tokens"]
        if (not cap.is_finite() or cap <= 0 or not input_rate.is_finite() or input_rate < 0
                or not output_rate.is_finite() or output_rate < 0 or type(context) is not int or context <= 0):
            raise ValueError("invalid verified cap or prices")
        reserve = int((context * input_rate + args.max_tokens * output_rate).to_integral_value(rounding=ROUND_CEILING))
        if reserve <= 0:
            raise ValueError("zero request reservation is not allowed")
        url = provider_url(args.provider, args.base_url) + "/chat/completions"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
        ledger = Ledger(args.ledger, int(cap * 1_000_000), reserve)
        try:
            key = azure_key()
        except Exception:
            ledger.close()
            raise

        class Client:
            def __init__(self, cell):
                self.cell = cell

            def complete(self, messages, tools, seed, attempt):
                api_messages = []
                for message in wire_messages(args.model, messages):
                    if message.get("tool_calls"):
                        calls = []
                        for call in message["tool_calls"]:
                            function = dict(call["function"])
                            if isinstance(function.get("arguments"), dict):
                                function["arguments"] = json.dumps(function["arguments"])
                            calls.append({**call, "function": function})
                        api_messages.append({**message, "tool_calls": calls})
                    else:
                        api_messages.append(message)
                temperature = 1.0 if args.model == "Kimi-K2.7-Code" else (0.6 if args.samples > 1 else 0)
                body = {"model": args.model, "messages": api_messages, "tools": tools,
                        "temperature": temperature, "max_tokens": args.max_tokens}
                if args.model != "Kimi-K2.7-Code":
                    body["seed"] = seed * 8 + attempt
                headers = {"Content-Type": "application/json"}
                headers["api-key" if args.provider == "azure" else "Authorization"] = (
                    key if args.provider == "azure" else f"Bearer {key}")
                request = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
                ledger.reserve(self.cell.id)
                try:
                    with opener.open(request, timeout=300) as response:
                        payload = json.loads(response.read(8_000_000), parse_float=Decimal)
                    usage = payload["usage"]
                    inp, out = usage["prompt_tokens"], usage["completion_tokens"]
                    if type(inp) is not int or type(out) is not int or not (0 <= inp <= context and 0 <= out <= args.max_tokens):
                        raise ValueError("invalid provider usage")
                    cost = int((inp * input_rate + out * output_rate).to_integral_value(rounding=ROUND_CEILING))
                    if "cost" in usage:
                        reported = (Decimal(str(usage["cost"])) * 1_000_000).to_integral_value(rounding=ROUND_CEILING)
                        cost = max(cost, int(reported))
                    reply = payload["choices"][0]["message"]
                    if not isinstance(reply, dict) or key in json.dumps(reply, ensure_ascii=False):
                        raise ValueError("unsafe response")
                    ledger.settle(cost, {"prompt_tokens": inp, "completion_tokens": out})
                    finish = payload["choices"][0].get("finish_reason")
                    return reply, finish if finish in {"stop", "length", "tool_calls", "content_filter"} else "other"
                except urllib.error.HTTPError as exc:
                    shape = json.dumps(request_shape(body), sort_keys=True, separators=(",", ":"))
                    raise RuntimeError(f"provider HTTP {exc.code}; ledger reserved; request_shape={shape}") from None
                except Exception:
                    # Never retry or free a reservation when a remote charge is uncertain.
                    raise RuntimeError("provider request failed or usage unresolved; ledger locked") from None
    try:
        with (args.out / "candidates.jsonl").open("x", encoding="utf-8") as stream:
            for cell, attempt in product(cells, range(args.samples)):
                task, messages, tools, halo = open_collection_task(sample, cell, native=args.native_windows)
                set_readback_goal(messages, cell.suite, halo.TASK_PROMPTS[task.domain])
                steps = []
                termination = "turn_limit"
                finish = None
                if args.provider == "mock":
                    policy = HEURISTICS[cell.suite](
                        SimpleNamespace(briefing=halo.compact(task.briefing)))
                    try:
                        name, arguments = next(policy)
                        for turn in range(args.max_turns):
                            observation = task.call(name, arguments)
                            steps.append({"name": name, "arguments": arguments, "observation": observation})
                            call_id = f"call_{turn}"
                            messages.append(sample.assistant_message(task, call_id, name, arguments))
                            sample.append_observation(messages, task, call_id, observation)
                            if task.done:
                                break
                            name, arguments = policy.send(observation)
                    except StopIteration:
                        pass
                else:
                    provider_messages = [
                        {**messages[0], "content": messages[0]["content"] + "\n\n" + PROCEDURES[cell.suite]},
                        messages[1],
                    ]
                    client = Client(cell)
                    for turn in range(args.max_turns):
                        reply, finish = client.complete(provider_messages, tools, cell.seed, attempt)
                        calls = reply.get("tool_calls") or []
                        if len(calls) != 1:
                            termination = "no_call" if not calls else "multiple_calls"
                            break
                        name, arguments, observation = sample.dispatch(task, calls[0])
                        if arguments is None or name not in task.tool_names:
                            termination = "invalid_call"
                            break
                        steps.append({"name": name, "arguments": arguments, "observation": observation})
                        call_id = f"call_{turn}"
                        assistant = sample.assistant_message(task, call_id, name, arguments)
                        messages.append(assistant)
                        provider_messages.append(provider_assistant(assistant, reply))
                        sample.append_observation(messages, task, call_id, observation)
                        provider_messages.append(messages[-1])
                        if task.done:
                            termination = "simulator_done"
                            break
                grade = sample.grade(task, steps)
                row = None
                if accepted(grade):
                    try:
                        row = trainer_row(messages, sample.tool_declarations(task))
                    except (ValueError, KeyError, TypeError, json.JSONDecodeError):
                        pass
                record = {"cell": cell.as_dict(), "model": args.model, "model_version": args.model_version,
                          "provider": args.provider, "focus": "readback", "grade": grade,
                          "attempt": attempt, "sample_count": args.samples,
                          "termination": termination, "last_finish": finish,
                          "eligible": row is not None, "row": row}
                stream.write(sample.encoded(record) + "\n")
                stream.flush()
    finally:
        if ledger is not None:
            ledger.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--provider", choices=[*PROVIDERS, "mock"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-version", required=True, help="verified deployed model version")
    parser.add_argument("--base-url", help="HTTPS API base on the provider's approved host")
    parser.add_argument("--suite", choices=["potentiostat", "ppms"], required=True)
    parser.add_argument("--seed-start", type=int, required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--samples", type=int, choices=[1, 8], default=1)
    parser.add_argument("--max-turns", type=int, default=128)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--billing", type=Path)
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--cap-usd", type=Decimal, default=Decimal("1"),
                        help="local per-run ledger ceiling, at most the approved cap")
    parser.add_argument("--native-windows", action="store_true",
                        help="pinned physics-only rollout with a genuine Halo parity receipt")
    parser.add_argument("--parity-proof", type=Path)
    args = parser.parse_args()
    if args.episodes < 1 or args.max_turns < 1 or args.max_tokens < 1:
        parser.error("counts must be positive")
    if args.provider != "mock" and (args.billing is None or args.ledger is None):
        parser.error("live providers require billing evidence and a persistent provider ledger")
    try:
        run(args)
    except Exception as exc:
        message = str(exc) if isinstance(exc, RuntimeError) and str(exc).startswith("provider HTTP ") else type(exc).__name__
        print(f"Teacher run stopped: {message}", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
