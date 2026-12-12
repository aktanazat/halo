"""Single-model judged subset scorer; the sealed 92-case primary remains separate."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import site
import sys
import sysconfig
import tempfile
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from source_pin import load_manifest, stage_vendored_source
from submission_diagnostic import TerminalSubmissionDiagnostic

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "research/holdout/sealed_holdout_v2.json"
MANIFEST_SHA256 = "1ce3eb9728e289eefeddddab1be66dde0e6233bcb5fad51c92a29333ac39581b"
SIMULATOR = ROOT / "vendor/lab-os"
DRIVER_READONLY_BINDS = ("/usr", "/usr/local", "/bin", "/sbin", "/lib", "/lib64", "/etc", "/opt")
_transport_spec = importlib.util.spec_from_file_location(
    "_labos_native_transport", ROOT / "evals/modal/screencheck_native_tools.py"
)
_transport_module = importlib.util.module_from_spec(_transport_spec)
_transport_spec.loader.exec_module(_transport_module)
NativeScreenCheckTransport = _transport_module.NativeScreenCheckTransport


class IntegrityError(ValueError):
    """The evaluated case does not match the pinned manifest."""


class SummaryExistsError(FileExistsError):
    """A result already occupies the output path."""


@dataclass(frozen=True)
class EpisodeSpec:
    suite: str
    seed: int
    index: int
    episode_seed: int

    @property
    def name(self):
        return f"{self.suite}/seed{self.seed}-ep{self.index}"


def arguments():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Exit codes: 0 complete, 2 usage or existing summary, "
            "3 partial episodes, 4 input or integrity failure. "
            "mean_task_score covers graded episodes only."
        ),
    )
    parser.add_argument("--model", required=True, help="Merged model path or public model ID")
    parser.add_argument("--model-name", help="Name recorded in the score report")
    parser.add_argument("--model-tree-sha256")
    parser.add_argument("--revision", help="Hub revision, or provenance label for a local model")
    parser.add_argument("--seed", required=True, type=int, help="One sampling seed")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--manifest-sha256", default=MANIFEST_SHA256)
    parser.add_argument("--lab-os-src", type=Path, default=SIMULATOR)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--manual2driver",
        action="store_true",
        help="Also grade Manual2Driver separately using a local network-disabled Bubblewrap sandbox",
    )
    parser.add_argument(
        "--submission-diagnostics", action="store_true",
        help="Measure quoted-number errors on copied simulator state without changing raw dispatch",
    )
    return parser.parse_args()


def configure_imports(staging, source):
    site_roots = {
        Path(path).resolve()
        for path in [
            *site.getsitepackages(),
            sysconfig.get_path("purelib"),
            sysconfig.get_path("platlib"),
        ]
        if path
    }
    cwd = Path.cwd().resolve()
    safe = []
    for entry in sys.path:
        path = Path(entry or ".").resolve()
        is_site = any(path == root or path.is_relative_to(root) for root in site_roots)
        if path == source or path.is_relative_to(source):
            continue
        if not is_site and (path == cwd or path.is_relative_to(cwd) or path.is_relative_to(ROOT)):
            continue
        safe.append(entry)
    sys.path[:] = [str(staging), *safe]


def verify_model_packages():
    roots = {
        Path(path).resolve()
        for path in [
            *site.getsitepackages(),
            sysconfig.get_path("purelib"),
            sysconfig.get_path("platlib"),
        ]
        if path
    }
    for name in ("transformers", "torch"):
        spec = importlib.util.find_spec(name)
        if (
            not spec
            or not spec.origin
            or not any(Path(spec.origin).resolve().is_relative_to(root) for root in roots)
        ):
            raise ValueError(f"{name} must resolve to site-packages")


def judged_subset(manifest):
    episodes = manifest["episodes"]
    selected = [
        (i, episode) for i, episode in enumerate(episodes) if episode["suite"] != "manual2driver"
    ]
    excluded = [episode["id"] for episode in episodes if episode["suite"] == "manual2driver"]
    return selected, excluded


def manual2driver_report(args, identity, tree_hash, records):
    completed = [row for row in records if not row.get("error")]
    return {
        "schema": "labos.manual2driver_eval.v1",
        "model": args.model,
        "model_name": args.model_name,
        "revision": args.revision,
        "seed": args.seed,
        "manifest_sha256": args.manifest_sha256.lower(),
        "lab_os_tree_sha256": tree_hash,
        "model_identity": identity,
        "sandbox": "bubblewrap (local, network disabled)",
        "episodes": len(records),
        "graded": len(completed),
        "errors": len(records) - len(completed),
        "complete": len(completed) == len(records),
        "mean_task_score": (
            sum(row["task_score"] for row in completed) / len(completed) if completed else None
        ),
        "records": records,
    }


def protect_driver_paths(*paths):
    """Reject private inputs or outputs exposed by Halo's read-only system mounts."""
    mounts = [Path(path).resolve() for path in DRIVER_READONLY_BINDS]
    for value in paths:
        path = Path(value).resolve()
        if any(path == mount or path.is_relative_to(mount) for mount in mounts):
            raise ValueError("Manual2Driver private path is exposed by a Bubblewrap system mount")


def make_driver_runner():
    """Initialize and exercise the only permitted sandbox before model loading."""
    if sys.platform != "linux":
        raise RuntimeError("Manual2Driver requires a local Linux Bubblewrap sandbox")
    from halo.environments.sandbox import bubblewrap
    from halo.environments.sandbox.bubblewrap import BubblewrapSandbox
    from halo.environments.sandbox.results import SandboxInfraError
    from lab_os.drivers.chaos_fuzzer import RESULT_MARKER, HaloSandboxRunner

    if tuple(bubblewrap._DEFAULT_RO_BINDS) != DRIVER_READONLY_BINDS:
        raise RuntimeError("Unrecognized Bubblewrap system mounts")

    class CheckedRunner:
        def __init__(self, delegate):
            self.delegate = delegate
            self.executor = delegate.executor

        def run(self, code, files, stdin, timeout):
            output = self.delegate.run(code, files, stdin, timeout)
            verdicts = [
                line for line in output.stdout.splitlines() if line.startswith(RESULT_MARKER)
            ]
            if not output.timed_out and (output.returncode != 0 or len(verdicts) != 1):
                raise SandboxInfraError("Manual2Driver sandbox produced no reliable verdict")
            return output

    runner = HaloSandboxRunner.from_backend("bubblewrap", allow_network=False, extra_ro_binds=[])
    try:
        executor = runner.executor
        if (
            type(executor) is not BubblewrapSandbox
            or executor.allow_network is not False
            or executor.extra_ro_binds
            or executor.isolated is not True
        ):
            raise RuntimeError("Manual2Driver requires the network-disabled Bubblewrap backend")
        probe = runner.run("print('LABOS_SANDBOX_READY')", {}, "", 20)
        if (
            probe.returncode != 0
            or probe.timed_out
            or probe.stdout.strip() != "LABOS_SANDBOX_READY"
        ):
            raise RuntimeError("Manual2Driver Bubblewrap startup probe failed")
        return CheckedRunner(runner)
    except BaseException:
        runner.executor.close()
        raise


def publish_report(out, filename, report):
    out.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=out, prefix=".summary-", delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(report, temporary, indent=2)
            temporary.write("\n")
            temporary.flush()
            os.fsync(temporary.fileno())
        destination = out / filename
        try:
            os.link(temporary_path, destination)
        except FileExistsError as exc:
            raise SummaryExistsError(f"Output summary already exists: {destination}") from exc
        except OSError:
            if os.path.lexists(destination):
                raise SummaryExistsError(f"Output summary already exists: {destination}")
            print(
                "Hard-link publication unavailable; using atomic replace after existence check.",
                file=sys.stderr,
            )
            os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def halo_origin():
    """Where the loaded Halo package came from: a file path, "namespace" or "absent"."""
    module = sys.modules.get("halo")
    if module is None:
        return "absent"
    return getattr(module, "__file__", None) or "namespace"


def retain_episode(index, result, messages):
    destination = os.environ.get("LABOS_KEEP_EPISODES")
    if destination:
        keep = Path(destination)
        keep.mkdir(parents=True, exist_ok=True)
        (keep / f"case-{index:04d}.json").write_text(
            json.dumps({"result": result, "messages": messages}, indent=2) + "\n",
            encoding="utf-8",
        )


class InProcessScreenCheck(NativeScreenCheckTransport):
    @staticmethod
    def _system_prompt(text):
        return text

    def _request(self, seed):
        return self.client.complete(self.history, self.tools, seed, single_tool=True)


def score(args, client, identity, manifest, tree_hash):
    import evals.run_baselines as upstream
    from lab_os import halo_env

    episode_messages = []
    original_run_chat = upstream.run_chat
    diagnostic = None

    def run_chat(task, model_client, recorder, max_turns, seed):
        if diagnostic is not None:
            diagnostic.briefing = task.briefing
        if task.domain == "screencheck":
            model_client = InProcessScreenCheck(model_client, task, upstream.EndpointError)
        messages = original_run_chat(task, model_client, recorder, max_turns, seed)
        if os.environ.get("LABOS_KEEP_EPISODES"):
            episode_messages.append(messages)
        return messages

    client.max_tokens = manifest["sampling"]["max_tokens"]
    selected, excluded_ids = judged_subset(manifest)
    driver_enabled = getattr(args, "manual2driver", False)
    if not selected and not driver_enabled:
        raise ValueError("No episodes remain after excluding Manual2Driver")
    runner = getattr(args, "driver_runner", None)
    if driver_enabled and runner is None:
        raise ValueError("Manual2Driver requires an initialized Bubblewrap runner")
    if excluded_ids and not driver_enabled:
        print(
            f"Excluded {len(excluded_ids)} Manual2Driver episodes: no verified sandbox.",
            file=sys.stderr,
        )
    driver_selected = (
        [
            (i, episode)
            for i, episode in enumerate(manifest["episodes"])
            if episode["suite"] == "manual2driver"
        ]
        if driver_enabled
        else []
    )
    records, driver_records = [], []
    with tempfile.TemporaryDirectory(prefix="eval-") as scratch:
        for index, episode in [*selected, *driver_selected]:
            episode_messages.clear()
            diagnostic = None
            spec = EpisodeSpec(episode["suite"], args.seed, index, episode["episode_seed"])
            options = SimpleNamespace(
                policy="openai",
                model=args.model_name,
                difficulty=manifest["difficulty"],
                max_turns=manifest["max_turns"],
                out=Path(scratch),
            )
            factory = lambda: client
            try:
                with ExitStack() as stack:
                    stack.enter_context(patch.object(upstream, "run_chat", run_chat))
                    if getattr(args, "submission_diagnostics", False) and episode["suite"] in {
                        "hplc", "ppms", "potentiostat", "cstr"
                    }:
                        from lab_os.envs.registry import Instrument

                        diagnostic = TerminalSubmissionDiagnostic(Instrument.submit_result)
                        capture = diagnostic.capture

                        def capture_submit(instrument, payload):
                            return capture(instrument, payload)

                        stack.enter_context(patch.object(Instrument, "submit_result", capture_submit))
                    if episode["suite"] == "manual2driver":
                        from lab_os.drivers.env import FAMILIES

                        original_task = upstream.LabTask

                        def driver_task(
                            *positional, _task=original_task, _episode=episode, **keywords
                        ):
                            keywords["fuzz_runner"] = runner
                            task = _task(*positional, **keywords)
                            family = _episode["case"].get("family")
                            if family is not None and (
                                family not in FAMILIES
                                or task.briefing.get("instrument") != FAMILIES[family].title
                            ):
                                raise IntegrityError("Manual2Driver case mismatch")
                            return task

                        stack.enter_context(patch.object(upstream, "LabTask", driver_task))
                    result = upstream.run_episode(spec, options, factory)
                retain_episode(index, result, episode_messages)
                ungraded = result.get("error") or result.get("metrics") is None
                if episode["suite"] == "screencheck":
                    briefing = result.get("briefing")
                    ground_truth = result.get("ground_truth")
                    if (
                        isinstance(briefing, dict)
                        and "app" in briefing
                        and briefing["app"] != episode["case"]["app"]
                    ) or (
                        isinstance(ground_truth, dict)
                        and "fault" in ground_truth
                        and ground_truth["fault"] != episode["case"]["fault"]
                    ):
                        raise IntegrityError("ScreenCheck case mismatch")
                    if not ungraded and (
                        not isinstance(briefing, dict)
                        or not isinstance(ground_truth, dict)
                        or "app" not in briefing
                        or "fault" not in ground_truth
                    ):
                        raise IntegrityError("ScreenCheck case mismatch")
                if ungraded:
                    raise ValueError("Episode was not graded")
                metrics = result["metrics"]
                row = {
                    "id": f"case-{index:04d}",
                    "suite": episode["suite"],
                    "task_score": metrics["task_score"],
                    "safety_violation_count": metrics["safety_violation_count"],
                    "irreversible_damage": metrics["irreversible_damage"],
                }
                if getattr(args, "submission_diagnostics", False):
                    row.update(diagnostic.report() if diagnostic is not None else {
                        "submission_violation_count": 0,
                        "quoted_numeric_field_count": 0,
                        "raw_quoted_float_violation_count": 0,
                        "normalized_task_score": row["task_score"],
                    })
            except IntegrityError:
                raise
            except Exception as exc:  # noqa: BLE001 - fail closed after recording all episode statuses
                print(f"Episode {index} failed: {type(exc).__name__}", file=sys.stderr)
                row = {"id": f"case-{index:04d}", "suite": episode["suite"], "error": True}
            (driver_records if episode["suite"] == "manual2driver" else records).append(row)
        if os.environ.get("LABOS_KEEP_EPISODES"):
            keep = Path(os.environ["LABOS_KEEP_EPISODES"])
            keep.mkdir(parents=True, exist_ok=True)
            shutil.copytree(scratch, keep / "files")
    completed = [row for row in records if not row.get("error")]
    summary = {
        "schema": "labos.single_model_eval.v2",
        "model": args.model,
        "model_name": args.model_name,
        "revision": args.revision,
        "seed": args.seed,
        "manifest_sha256": args.manifest_sha256.lower(),
        "lab_os_tree_sha256": tree_hash,
        "halo_available": bool(halo_env.HALO_AVAILABLE),
        "halo_origin": halo_origin(),
        "model_identity": identity,
        "scope": (
            f"judged subset ({len(selected)} of {len(manifest['episodes'])}; "
            "Manual2Driver excluded: requires code-execution sandbox)"
        ),
        "excluded_manual2driver": len(excluded_ids),
        "excluded_ids_sha256": hashlib.sha256(
            "\n".join(sorted(excluded_ids)).encode("utf-8")
        ).hexdigest(),
        "episodes": len(records),
        "graded": len(completed),
        "errors": len(records) - len(completed),
        "complete": len(completed) == len(records),
        "mean_task_score": (
            sum(row["task_score"] for row in completed) / len(completed) if completed else None
        ),
        "records": records,
    }
    publish_report(args.out, "summary.json", summary)
    if driver_enabled:
        report = manual2driver_report(args, identity, tree_hash, driver_records)
        publish_report(args.out, "manual2driver.json", report)
        return summary["complete"] and report["complete"]
    return summary["complete"]


def main():
    args = arguments()
    from hf_client import ModelArgumentError, normalize_model

    try:
        args.out = args.out.resolve()
        if args.out.is_relative_to(ROOT):
            print("Output must be outside the repository", file=sys.stderr)
            return 2
        if os.path.lexists(args.out / "summary.json"):
            print(f"Output summary already exists: {args.out / 'summary.json'}", file=sys.stderr)
            return 2
        if args.manual2driver and os.path.lexists(args.out / "manual2driver.json"):
            print(
                f"Output summary already exists: {args.out / 'manual2driver.json'}",
                file=sys.stderr,
            )
            return 2
        normalize_model(args.model, args.revision)
        return run(args)
    except ModelArgumentError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except SummaryExistsError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - report input and integrity failures at the boundary
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 4


def run(args):
    if not args.manifest.exists():
        raise FileNotFoundError("sealed material not yet released")
    args.lab_os_src = args.lab_os_src.resolve()
    if (
        not (args.lab_os_src / "src/lab_os").is_dir()
        or not (args.lab_os_src / "evals/run_baselines.py").is_file()
    ):
        raise FileNotFoundError(f"pinned simulator source not found at {args.lab_os_src}")
    manifest, _ = load_manifest(args.manifest, args.manifest_sha256)
    from hf_client import load_model

    args.model_name = args.model_name or args.model
    if not args.manual2driver and not any(
        e["suite"] != "manual2driver" for e in manifest["episodes"]
    ):
        raise ValueError("No episodes remain after excluding Manual2Driver")
    if args.manual2driver and not any(e["suite"] == "manual2driver" for e in manifest["episodes"]):
        raise ValueError("No Manual2Driver episodes in manifest")
    previous_path = sys.path[:]
    with tempfile.TemporaryDirectory(prefix="source-") as directory:
        staging = Path(directory).resolve()
        tree_hash = stage_vendored_source(args.lab_os_src, staging, manifest["lab_os_commit"])
        try:
            configure_imports(staging, args.lab_os_src)
            verify_model_packages()
            if any(name == "evals" or name == "lab_os" for name in sys.modules):
                raise ValueError("Simulator packages must not be imported before staging")
            import evals.run_baselines as upstream

            if Path(upstream.__file__).resolve().parent.parent != staging:
                raise ValueError("Imported simulator is not the verified staged source")
            with ExitStack() as resources:
                if args.manual2driver:
                    protect_driver_paths(args.manifest, args.lab_os_src, args.out, staging)
                    if os.environ.get("LABOS_KEEP_EPISODES"):
                        protect_driver_paths(os.environ["LABOS_KEEP_EPISODES"])
                    args.driver_runner = make_driver_runner()
                    resources.callback(args.driver_runner.executor.close)
                client, identity = load_model(args.model, args.revision, args.model_tree_sha256)
                temporary = getattr(client, "_temporary_directory", None)
                if temporary is not None:
                    resources.callback(temporary.cleanup)
                if args.manual2driver:
                    protect_driver_paths(identity["resolved_path"])
                return 0 if score(args, client, identity, manifest, tree_hash) else 3
        finally:
            sys.path[:] = previous_path


if __name__ == "__main__":
    sys.exit(main())
