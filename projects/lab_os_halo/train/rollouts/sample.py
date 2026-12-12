"""Expert-iteration (rejection-sampling) data sampler for Lab OS text and ScreenCheck suites.

For each TRAINING cell this takes N samples from a merged checkpoint at temperature T, scores every
episode with the real Halo-backed simulator, runs the scripted heuristic baseline on the same cell,
keeps the trajectories that meet the filter, selects the best per cell and emits trainer chat rows.

Run with the pinned Lab OS archive root and src directory on PYTHONPATH (same as train/sft):

    PYTHONPATH=<lab-os root>:<lab-os root>/src python train/rollouts/sample.py plan   --out plan.json
    PYTHONPATH=<lab-os root>:<lab-os root>/src python train/rollouts/sample.py run    --plan plan.json \
        (--base | --model <merged checkpoint dir> | --adapter <adapter dir>) --out out/
    python train/rollouts/sample.py select --out out/        # CPU-only re-filter of stored episodes

Holdout handling. Sealed eval cases and seeds never leave the machine that holds them:
  * `check_cell` is a structural gate that needs no manifest: only hplc/ppms/potentiostat and
    screencheck, train seeds in [1_000_000, 10_000_000) (every eval seed is >= 10_000_000), no CSTR,
    no reserved faults, and ScreenCheck only as a `fit` cell with no scripted fault (the simulator
    draws its app and fault from the seed). Every `Cell` is validated at construction, and
    `open_task` re-checks before a simulator is built.
  * `manifest_gate` (the `plan` stage, on the machine that holds research/holdout) loads every
    manifest through research.overlap.check_overlap.load_eval and requires seed_intersection,
    id_intersection, identity_pairs and the seed-list intersection to be zero, as
    train/sft/audit_scale.py does. It fails closed. Its attestation is exportable: pass/fail
    disjointness, the commit, the cells hash, and only those manifest hashes that the committed
    SEALED.md already prints. Nothing else derived from sealed files goes into it.
  * `plan` also writes <plan>.local.json: per-manifest hashes and sizes plus the exact/near-duplicate
    pair counts of `overlap_diagnostics` (defined as in check_overlap.compare). That file is
    sealed-derived and must stay on this machine; nothing here reads it. Those counts are template
    collisions, non-zero for every training set (research/overlap/OVERLAP.md), and held-out content
    must not filter or select training data (research/holdout/SEALED.md), so no diagnostic count
    gates, filters or selects a cell.
  * `plan` needs `lab_os` importable but not Halo: the diagnostics read fresh train-split tasks
    through `planning_task`, which skips the HALO_AVAILABLE assertion. Every sampled episode,
    heuristic baseline and `run` itself still assert it (`open_task`, `require_halo`).
  * The `run` stage re-checks the structural gate, re-runs the manifest gate when manifests exist
    locally, and otherwise requires the attestation from `plan` (integrity only: it is unsigned).

Checkpoints. Sampling uses the pinned HF decoding stack on a bf16 Gemma 4 checkpoint (same loader as
evals/halo/hf_client.py). `run` takes exactly one source:
  --base          the pinned base google/gemma-4-26B-A4B-it at its pinned revision;
  --model DIR     an already merged bf16 checkpoint (an adapter directory is refused here);
  --adapter DIR   a Halo adapter (peft_type LORA, EXPERT_LORA or LORA_WITH_EP_EXPERT_LORA):
                  verified (sha256-manifest.json and/or --adapter-sha256, tensor names consistent
                  with the peft_type), merged onto the pinned base with the staged, hash-checked
                  Halo source through merge_adapter_streaming (never PEFT merge_and_unload:
                  AGENTS.md), which folds native expert LoRA; checked to be bf16 with the base's
                  tensor layout and a changed expert tensor, receipted, and loaded only if the
                  tree still matches the receipt. Needs the Halo source staged by
                  train/halo/halo_source.py (HALO_SOURCE_ROOT or --halo-source).
Loading the adapter through PEFT on the base is not offered: AGENTS.md requires the streaming merge
for Halo expert LoRA, and an unvalidated PEFT path could silently sample a different model.

ScreenCheck (multimodal). The judged path (evals/halo/eval_command.py) wraps every ScreenCheck
episode in NativeScreenCheckTransport (evals/modal/screencheck_native_tools.py), so the cell is
sampled the way that transport shows it to the model: the system prompt with its JSON-output
sentence replaced by the transport's one-function-call sentence, task.tools as native tool
declarations, one user turn [image_url data-URI screenshot, "Task: ..."], then per action one
native tool call, its tool message and a user turn holding only the new screenshot. A reply is
accepted only when the transport's own parser finds exactly one valid function call in it; one it
would hand back to run_chat as invalid ends the episode here. Every action goes to task.call, the
score is task.finish() with the environment's outcome, and the scripted baseline runs on the real
task. A ScreenCheck episode is kept by the same rule as a text episode. Its trainer row is
{"prompt", "tools"} like a text row, the screenshots kept as image_url data-URI parts that
hf_client.adapt_messages turns into the processor's image parts.
A batch of prompts is collated per field: token fields are left-padded, image fields are
concatenated along the image dimension, and only prompts with equal image-field shapes are batched.

Episode trace (local proof data). Each stored episode keeps `completions`, every model turn in
order as {message, prompt_tokens, new_tokens, finish}, exactly the fields of `Completion`, so a
replay client can return `Completion(**item)`; and `steps`, the dispatched (name, arguments,
observation). `steps[i]` is what `completions[i]` dispatched. Only the last completion can have no
step: the no-call, parse-failed, overlong or context-skipped generation that ended the episode.
That generation is kept raw there and nowhere else: `messages` and trainer rows hold dispatched
turns only. Replaying a trace rebuilds the task from `cell` (seed, difficulty, faults) and feeds
the completions back through `Episode.advance`, so the simulator state is the sampled one.
"""

from __future__ import annotations

import argparse
import base64
import difflib
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import random
import re
import shutil
import statistics
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SFT_DIR = ROOT / "train" / "sft"
HOLDOUT_DIR = ROOT / "research" / "holdout"
HF_CLIENT = ROOT / "evals" / "halo" / "hf_client.py"
NATIVE_TOOLS = ROOT / "evals" / "modal" / "screencheck_native_tools.py"
MERGE_EXPORT = ROOT / "train" / "halo" / "merge_export.py"
HALO_SOURCE = ROOT / "train" / "halo" / "halo_source.py"

COMMIT = "d5855c499ed4e601e1377a991d942e25f4689545"
SUITES = ("hplc", "ppms", "potentiostat")
VISUAL = ("screencheck",)  # multimodal GUI suite: screenshot in, one native tool call out
EVAL_ONLY = ("cstr",)
# Not eval-only in the simulator, but this sampler cannot run it (sandboxed driver code).
UNSUPPORTED = ("manual2driver",)
SEED_START = 1_000_000  # train/sft/gen_traces.py:25
EVAL_BASE = 10_000_000  # train/sft/gen_traces.py:26; lab_os.halo_env._EVAL_SEED_BASE
DEFAULT_SEED_START = 9_000_000  # above gen_scale's 5_000_000 + index * 100_000 cell blocks
KINDS = ("fit", "recovery")
DIFFICULTY_NAMES = ("easy", "standard", "adversarial")
DIFFICULTIES = ("easy", "standard", "standard", "adversarial")  # train/sft/gen_scale.py:36
# Preregistered v2 exclusions, a superset at every difficulty: train/sft/gen_scale.py:31-35.
RESERVED = {
    "hplc": "pump_air_bubble",
    "ppms": "stuck_switch_heater",
    "potentiostat": "ir_overload",
}
FAULT_KEYS = frozenset({"fault_id", "fault_type", "onset_step", "magnitude"})
PERFECT = 0.99
MANIFESTS = (
    "final_holdout.json",
    "sealed_holdout.json",
    "sealed_holdout_v2.json",
    "sealed_text_supp.json",
)
SEED_LIST = "sealed_seed_list.json"
ATTESTATION_SCHEMA = "labos.expert_iter.holdout_attestation.v2"
LOCAL_SCHEMA = "labos.expert_iter.local_holdout_record.v1"
PUBLIC_RECORD = "SEALED.md"  # committed pre-registration; hashes printed in it are already public
COUNT_KEYS = frozenset(
    {"seed_intersection", "id_intersection", "identity_pairs", "seed_list_intersection"}
)
ATTESTATION_KEYS = frozenset(
    {
        "schema",
        "passed",
        "commit",
        "cells_sha256",
        "cells",
        "counts",
        "manifests",
        "seed_list_sha256",
    }
)
PLAN_SCHEMA = "labos.expert_iter.plan.v1"
EOS_TOKEN_IDS = (1, 106, 50)  # evals/halo/hf_client.py GemmaClient.complete eos_token_id
TOOL_OPEN, TOOL_CLOSE = "<|tool_call>", "<tool_call|>"
HEURISTIC_TURNS = 256  # train/sft/gen_traces.py episode() max_turns default
SCREEN_IMAGE_PREFIX = "data:image/png;base64,"  # evals/run_baselines._data_uri
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
TOKEN_KEYS = ("input_ids", "attention_mask", "token_type_ids", "mm_token_type_ids")
VISUAL_CELL = (
    "a {suite} cell is a fit cell with no scripted fault: its app and fault come from the seed"
)
HEX64 = re.compile(r"[0-9a-f]{64}\Z")
HEX40 = re.compile(r"[0-9a-f]{40}\Z")
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors", "trainer_state.json")
ADAPTER_SIDECARS = ("router_balancing_biases.pt", "training_provenance.json")
PEFT_KINDS = {"LORA": "linear", "EXPERT_LORA": "expert", "LORA_WITH_EP_EXPERT_LORA": "mixed"}
SAFETENSORS_HEADER_MAX = 1 << 28
SIMULATION_NOTICE = "All instruments, data and replays are simulated. No real hardware was used."
CSTR_NOTICE = "CSTR episodes were excluded from the audited training datasets."
MERGE_RECEIPT_SCHEMA = "labos.expert_iter.merge_receipt.v1"


class HoldoutError(ValueError):
    """A cell or the holdout check is not provably disjoint from every held-out case."""


class HaloUnavailable(RuntimeError):
    """The real Halo-backed simulator is not importable; the stand-ins would score silently."""


class ModelError(ValueError):
    """The model checkpoint or request cannot be sampled."""


def encoded(obj):
    """The repo's canonical row serialization (train/sft/gen_traces.py)."""
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def row_sha256(row):
    return hashlib.sha256((encoded(row) + "\n").encode()).hexdigest()


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


# --------------------------------------------------------------------------------------------------
# Cells and the structural holdout gate
# --------------------------------------------------------------------------------------------------


def check_cell(suite, seed, difficulty="standard", faults=(), kind="fit"):
    """Refuse anything that is not a training-namespace cell. Needs no manifest or simulator."""
    if suite in EVAL_ONLY:
        raise HoldoutError(f"{suite} is evaluation-only and is never sampled for training")
    if suite in UNSUPPORTED:
        raise HoldoutError(f"{suite} is not supported by the expert-iteration sampler")
    if suite not in SUITES and suite not in VISUAL:
        raise HoldoutError(f"unknown suite {suite!r}; allowed: {', '.join(SUITES + VISUAL)}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise HoldoutError("cell seed must be an integer")
    if not SEED_START <= seed < EVAL_BASE:
        raise HoldoutError(
            f"seed {seed} is outside the training namespace [{SEED_START}, {EVAL_BASE}); "
            "evaluation seeds start at 10,000,000"
        )
    if difficulty not in DIFFICULTY_NAMES:
        raise HoldoutError(f"unknown difficulty {difficulty!r}")
    if kind not in KINDS:
        raise HoldoutError(f"unknown cell kind {kind!r}")
    faults = tuple(faults)
    if suite in VISUAL:
        # LabTask ignores scripted faults for ScreenCheck: the seed alone draws its app and fault.
        if kind != "fit" or faults:
            raise HoldoutError(VISUAL_CELL.format(suite=suite))
    elif (kind == "fit") != (not faults) or len(faults) > 1:
        raise HoldoutError("a fit cell has no scripted fault; a recovery cell has exactly one")
    for fault in faults:
        if not isinstance(fault, dict) or set(fault) != FAULT_KEYS:
            raise HoldoutError("malformed scripted fault")
        magnitude, onset = fault["magnitude"], fault["onset_step"]
        if (
            isinstance(onset, bool)
            or not isinstance(onset, int)
            or onset < 0
            or isinstance(magnitude, bool)
            or not isinstance(magnitude, (int, float))
            or not math.isfinite(magnitude)
            or not 0 < magnitude <= 1
            or not isinstance(fault["fault_id"], str)
            or not isinstance(fault["fault_type"], str)
        ):
            raise HoldoutError("malformed scripted fault")
        if fault["fault_type"] == RESERVED[suite]:
            raise HoldoutError(f"fault {fault['fault_type']!r} is reserved for evaluation")


@dataclass(frozen=True)
class Cell:
    """One training cell. Construction runs the structural gate, so a refused cell cannot exist."""

    suite: str
    seed: int
    difficulty: str = "standard"
    kind: str = "fit"
    faults: tuple = ()

    def __post_init__(self):
        faults = tuple(self.faults)
        check_cell(self.suite, self.seed, self.difficulty, faults, self.kind)
        object.__setattr__(self, "faults", tuple(dict(fault) for fault in faults))

    @property
    def id(self):
        return f"{self.suite}-{self.seed}"  # the manifest id form (build_manifest.py)

    def as_dict(self):
        return {
            "suite": self.suite,
            "seed": self.seed,
            "difficulty": self.difficulty,
            "kind": self.kind,
            "faults": [dict(fault) for fault in self.faults],
        }

    @classmethod
    def from_dict(cls, data):
        keys = {"suite", "seed", "difficulty", "kind", "faults"}
        if not isinstance(data, dict) or set(data) != keys or not isinstance(data["faults"], list):
            raise HoldoutError("malformed cell record")
        return cls(
            data["suite"], data["seed"], data["difficulty"], data["kind"], tuple(data["faults"])
        )


def make_cell(suite, seed, kind="fit"):
    """Derive a cell exactly as train/sft/gen_scale.physics does (reserved faults excluded)."""
    check_cell(suite, seed, "standard", (), "fit")
    if suite in VISUAL and kind != "fit":
        raise HoldoutError(VISUAL_CELL.format(suite=suite))
    rng = random.Random(seed)
    difficulty = rng.choice(DIFFICULTIES)
    faults = ()
    if kind == "recovery":
        from evals.policies import SERVICE

        fault = rng.choice(sorted(set(SERVICE[suite][1]) - {RESERVED[suite]}))
        faults = (
            {
                "fault_id": "scripted",
                "fault_type": fault,
                "onset_step": rng.choice((0, 1, 2, 3)),
                "magnitude": rng.choice((0.4, 0.7, 1.0)),
            },
        )
    return Cell(suite, seed, difficulty, kind, faults)


def check_cells(cells):
    """Structural gate over a whole plan: every cell valid, ids and seeds unique."""
    cells = tuple(cells)
    if not cells:
        raise HoldoutError("no cells to sample")
    for cell in cells:
        if not isinstance(cell, Cell):
            raise HoldoutError("cells must be Cell instances")
        check_cell(cell.suite, cell.seed, cell.difficulty, cell.faults, cell.kind)
    if len({c.id for c in cells}) != len(cells) or len({c.seed for c in cells}) != len(cells):
        raise HoldoutError("duplicate cell id or seed")


def cells_sha256(cells):
    return hashlib.sha256(
        encoded([c.as_dict() for c in sorted(cells, key=lambda c: c.id)]).encode()
    ).hexdigest()


# --------------------------------------------------------------------------------------------------
# Manifest gate (needs the holdout manifests, so it runs on the machine that holds them)
# --------------------------------------------------------------------------------------------------


def _overlap():
    try:
        from research.overlap import check_overlap
    except ImportError:
        sys.path.append(str(ROOT))
        try:
            from research.overlap import check_overlap
        except ImportError as exc:
            raise HoldoutError("research.overlap.check_overlap is not importable") from exc
    if check_overlap.COMMIT != COMMIT:
        raise HoldoutError("check_overlap is pinned to a different Lab OS commit")
    return check_overlap


def identity_counts(train, evaluation):
    """The three pass counters of train/sft/audit_scale.py, in O(n) rather than compare()'s O(n*m).

    `train` and `evaluation` are lists of dicts with id, suite and seed (the check_overlap entry
    keys). identity_pairs counts same-suite pairs with an equal id or an equal seed, as in
    check_overlap.compare.
    """
    by_id = Counter((e["suite"], e["id"]) for e in evaluation)
    by_seed = Counter((e["suite"], e["seed"]) for e in evaluation)
    by_both = Counter((e["suite"], e["id"], e["seed"]) for e in evaluation)
    pairs = sum(
        by_id[(t["suite"], t["id"])]
        + by_seed[(t["suite"], t["seed"])]
        - by_both[(t["suite"], t["id"], t["seed"])]
        for t in train
    )
    return {
        "seed_intersection": len({t["seed"] for t in train} & {e["seed"] for e in evaluation}),
        "id_intersection": len({t["id"] for t in train} & {e["id"] for e in evaluation}),
        "identity_pairs": pairs,
    }


def _seed_list(directory):
    path = Path(directory) / SEED_LIST
    try:
        data = json.loads(path.read_bytes())
        seeds = {seed for values in data.values() for seed in values}
        if not all(isinstance(seed, int) and not isinstance(seed, bool) for seed in seeds):
            raise TypeError("non-integer seed")
    except (OSError, ValueError, AttributeError, TypeError) as exc:
        raise HoldoutError(f"holdout seed list unavailable or malformed: {SEED_LIST}") from exc
    return seeds, file_sha256(path)


DIAGNOSTIC_PAIRS = (
    "exact_prompt_pairs",
    "normalized_prompt_pairs",
    "exact_goal_pairs",
    "normalized_goal_pairs",
    "jaccard_ge_0_8_pairs",
    "prompt_sequence_ge_0_9_pairs",
    "goal_sequence_ge_0_9_pairs",
    "template_exact_distinct_seed_pairs",
    "fault_state_pairs",
    "fault_and_initial_bins_pairs",
)
DIAGNOSTIC_ROWS = ("training_rows", "evaluation_rows")
DIAGNOSTIC_NOTE = (
    "same-suite train x held-out pair counts as in research/overlap/check_overlap.compare; "
    "simulator prompts are templates, so exact and near matches between distinct seeds are "
    "expected (research/overlap/OVERLAP.md). Diagnostic only: held-out content must not filter or "
    "select training data (research/holdout/SEALED.md); the gate is the identity counters."
)


@lru_cache(maxsize=8192)
def _similar(left, right):
    """difflib ratio >= 0.90 with early exits: the predicate of train/sft/audit_scale.py."""
    if left == right:
        return True
    matcher = difflib.SequenceMatcher(None, left, right, autojunk=False)
    if matcher.real_quick_ratio() < 0.90 or matcher.quick_ratio() < 0.90:
        return False
    length = len(left) + len(right)
    matches = 0
    queue = [(0, len(left), 0, len(right))]
    while queue:
        alo, ahi, blo, bhi = queue.pop()
        a, b, size = matcher.find_longest_match(alo, ahi, blo, bhi)
        if size:
            matches += size
            if 2.0 * matches / length >= 0.90:
                return True
            if alo < a and blo < b:
                queue.append((alo, a, blo, b))
            if a + size < ahi and b + size < bhi:
                queue.append((a + size, ahi, b + size, bhi))
    return False


def _jaccard(left, right):
    return len(left & right) / len(left | right) if left or right else 0.0


def overlap_diagnostics(train, evaluation):
    """Exact and near-duplicate same-suite pair counts, defined as in check_overlap.compare.

    `train` and `evaluation` are check_overlap entries (id, suite, seed, prompt, goal, norm_prompt,
    norm_goal, grams, state, has_bins). Aggregate counts only. They are diagnostics, not a gate:
    exact and 5-gram/sequence near matches between distinct seeds are template collisions that the
    existing audits report as non-zero for every training set (research/overlap/OVERLAP.md), so
    gating on them would refuse every cell; and held-out content must not be used to filter or
    select training data (SEALED.md). Only the identity counters gate.
    """
    pairs = dict.fromkeys(DIAGNOSTIC_PAIRS, 0)
    by_suite = defaultdict(list)
    for entry in evaluation:
        by_suite[entry["suite"]].append(entry)
    for left in train:
        for right in by_suite[left["suite"]]:
            identity = left["id"] == right["id"] or left["seed"] == right["seed"]
            norm = left["norm_prompt"] == right["norm_prompt"]
            pairs["exact_prompt_pairs"] += left["prompt"] == right["prompt"]
            pairs["normalized_prompt_pairs"] += norm
            pairs["exact_goal_pairs"] += left["goal"] == right["goal"]
            pairs["normalized_goal_pairs"] += left["norm_goal"] == right["norm_goal"]
            pairs["jaccard_ge_0_8_pairs"] += _jaccard(left["grams"], right["grams"]) >= 0.8
            pairs["goal_sequence_ge_0_9_pairs"] += _similar(left["norm_goal"], right["norm_goal"])
            pairs["prompt_sequence_ge_0_9_pairs"] += _similar(
                left["norm_prompt"], right["norm_prompt"]
            )
            pairs["template_exact_distinct_seed_pairs"] += norm and not identity
            if left["state"] is not None and right["state"] is not None:
                same_fault = left["state"][0] == right["state"][0]
                pairs["fault_state_pairs"] += same_fault
                pairs["fault_and_initial_bins_pairs"] += (
                    same_fault
                    and left["has_bins"]
                    and right["has_bins"]
                    and left["state"][1] == right["state"][1]
                )
    return {**pairs, "training_rows": len(train), "evaluation_rows": len(evaluation)}


def train_entries(cells):
    """check_overlap entries (prompt, goal, initial fault schedule) for training cells.

    Built exactly as `load_eval` builds held-out entries, from a fresh train-split task before any
    step runs (state_features reads the not-yet-consumed fault schedule). Uses `planning_task`, so
    the local plan does not need the Halo wrapper; nothing here samples or scores.
    """
    overlap = _overlap()
    entries = []
    for cell in cells:
        task = planning_task(cell)
        prompt, goal = overlap._prompt_goal(task)
        state, has_bins = overlap.state_features(task)
        entries.append(
            overlap._entry(cell.id, cell.suite, cell.seed, prompt, goal, state, has_bins)
        )
    return entries


def _public_hashes(directory):
    """SHA-256 values that the committed pre-registration (SEALED.md) already prints, if any."""
    try:
        text = (Path(directory) / PUBLIC_RECORD).read_text(encoding="utf-8")
    except (OSError, ValueError):
        return set()
    return set(re.findall(r"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])", text))


def _manifest_check(cells, holdout_dir=None, loader=None):
    """Fail-closed identity disjointness against every holdout manifest.

    Returns (attestation, local, evaluation). `attestation` is exportable: pass/fail counts, the
    commit, the cells hash and only the manifest hashes that SEALED.md already prints. `local` and
    `evaluation` derive from sealed files, stay on this machine and are never part of a plan.
    `loader(episodes, difficulty)` defaults to check_overlap.load_eval and returns check_overlap
    entries; no case content is logged or put in an error.
    """
    cells = tuple(cells)
    check_cells(cells)
    directory = Path(holdout_dir) if holdout_dir else HOLDOUT_DIR
    loader = loader or _overlap().load_eval
    evaluation, manifests = [], {}
    for name in MANIFESTS:
        path = directory / name
        try:
            manifest = json.loads(path.read_bytes())
            episodes = manifest["episodes"]
            commit = manifest["lab_os_commit"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise HoldoutError(f"holdout manifest unavailable or malformed: {name}") from exc
        if commit != COMMIT or not isinstance(episodes, list) or not episodes:
            raise HoldoutError(f"holdout manifest is not pinned to the sampler commit: {name}")
        try:
            entries = loader(episodes, manifest.get("difficulty", "standard"))
        except Exception as exc:
            raise HoldoutError(
                f"could not build held-out entries for {name}: {type(exc).__name__}"
            ) from exc
        evaluation.extend(entries)
        manifests[name] = {"sha256": file_sha256(path), "episodes": len(entries)}
    seeds, seed_list_sha = _seed_list(directory)
    train = [{"id": c.id, "suite": c.suite, "seed": c.seed} for c in cells]
    counts = identity_counts(train, evaluation)
    counts["seed_list_intersection"] = len({c.seed for c in cells} & seeds)
    if any(counts.values()):
        raise HoldoutError(f"training cells overlap held-out cases: {counts}")
    public = _public_hashes(directory)
    attestation = {
        "schema": ATTESTATION_SCHEMA,
        "passed": True,
        "commit": COMMIT,
        "cells_sha256": cells_sha256(cells),
        "cells": len(cells),
        "counts": dict(counts),
        "manifests": {
            name: item["sha256"] if item["sha256"] in public else None
            for name, item in manifests.items()
        },
        "seed_list_sha256": seed_list_sha if seed_list_sha in public else None,
    }
    local = {
        "schema": LOCAL_SCHEMA,
        "do_not_export": True,
        "cells_sha256": attestation["cells_sha256"],
        "manifests": manifests,
        "seed_list_sha256": seed_list_sha,
        "evaluation_entries": len(evaluation),
        "counts": dict(counts),
    }
    return attestation, local, evaluation


def manifest_gate(cells, holdout_dir=None, loader=None):
    """The exportable attestation of `_manifest_check`; raises HoldoutError on any overlap."""
    return _manifest_check(cells, holdout_dir, loader)[0]


def local_diagnostics(cells, evaluation, train_loader=None):
    """Non-gating overlap diagnostics for the local-only record. A failure is recorded, not raised.

    `train_loader(cells)` defaults to `train_entries`. The result never decides which cells are
    sampled or kept: the identity gate has already passed when this runs.
    """
    try:
        pairs = overlap_diagnostics((train_loader or train_entries)(cells), evaluation)
    except Exception as exc:  # noqa: BLE001 - informational only; never blocks or filters
        return {"gating": False, "error": type(exc).__name__}
    return {"gating": False, "note": DIAGNOSTIC_NOTE, "pairs": pairs}


def verify_attestation(attestation, cells):
    """Integrity check of a `plan` attestation against these exact cells. It is not a signature.

    Only the exact exportable key set is accepted, so an attestation carrying anything else (for
    example sealed-derived counts) is refused rather than trusted.
    """
    cells = tuple(cells)
    check_cells(cells)

    def public_hash(value):
        return value is None or (isinstance(value, str) and HEX64.fullmatch(value) is not None)

    ok = (
        isinstance(attestation, dict)
        and set(attestation) == ATTESTATION_KEYS
        and attestation["schema"] == ATTESTATION_SCHEMA
        and attestation["passed"] is True
        and attestation["commit"] == COMMIT
        and attestation["cells_sha256"] == cells_sha256(cells)
        and attestation["cells"] == len(cells)
        and isinstance(attestation["counts"], dict)
        and set(attestation["counts"]) == COUNT_KEYS
        and all(type(v) is int and v == 0 for v in attestation["counts"].values())
        and isinstance(attestation["manifests"], dict)
        and set(attestation["manifests"]) == set(MANIFESTS)
        and all(public_hash(v) for v in attestation["manifests"].values())
        and public_hash(attestation["seed_list_sha256"])
    )
    if not ok:
        raise HoldoutError("holdout attestation is missing, stale or does not match these cells")


def enforce_gate(cells, attestation=None, holdout_dir=None, loader=None):
    """Structural gate always; manifest gate when manifests are local, else a matching attestation."""
    cells = tuple(cells)
    check_cells(cells)
    directory = Path(holdout_dir) if holdout_dir else HOLDOUT_DIR
    if any((directory / name).exists() for name in (*MANIFESTS, SEED_LIST)):
        return manifest_gate(cells, directory, loader)
    verify_attestation(attestation, cells)
    return attestation


# --------------------------------------------------------------------------------------------------
# Simulator access, episodes and grading
# --------------------------------------------------------------------------------------------------


def _halo_env():
    try:
        from lab_os import halo_env
    except ImportError as exc:
        raise HaloUnavailable(
            "lab_os is not importable; put the pinned Lab OS archive root and src on PYTHONPATH"
        ) from exc
    return halo_env


def require_halo():
    """The real Halo-backed simulator, or an error: halo_env falls back to stand-ins silently."""
    halo_env = _halo_env()
    if not halo_env.HALO_AVAILABLE:
        raise HaloUnavailable("lab_os.halo_env.HALO_AVAILABLE is false; refusing stand-in scores")
    return halo_env


def _train_task(cell, halo):
    if halo.split_seed("train", cell.seed) != cell.seed:
        raise HoldoutError(f"seed {cell.seed} is not a train-split seed")
    # faults is always a list: None would switch on the natural schedule, which can draw a
    # reserved fault.
    return halo.LabTask(
        cell.suite,
        cell.seed,
        cell.difficulty,
        split="train",
        faults=[dict(fault) for fault in cell.faults],
    )


def open_task(cell):
    """The way to build a task that is sampled or scored: structural gate, HALO_AVAILABLE asserted.

    Every episode, heuristic baseline and DAgger rollout goes through here.
    """
    check_cell(cell.suite, cell.seed, cell.difficulty, cell.faults, cell.kind)
    return _train_task(cell, require_halo())


def planning_task(cell):
    """The same train-split task for local overlap planning, without the HALO_AVAILABLE assertion.

    HALO_AVAILABLE only reports whether the Halo trainer package imported; it switches the Halo
    LabOSEnvironment wrapper and the manual2driver sandbox (lab_os/halo_env.py), not LabTask, the
    briefing or the prompts, which check_overlap.load_eval also builds without it. The task is
    read for its prompt, goal and initial fault schedule and never stepped, sampled or scored.
    """
    check_cell(cell.suite, cell.seed, cell.difficulty, cell.faults, cell.kind)
    return _train_task(cell, _halo_env())


def tool_declarations(task):
    return [
        {
            "type": "function",
            "function": {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.parameters,
            },
        }
        for spec in task.tools
    ]


def screenshot_part(task):
    """run_chat's screenshot part: the task's current PNG frame as a data-URI image_url."""
    uri = SCREEN_IMAGE_PREFIX + base64.b64encode(task.image).decode()
    return {"type": "image_url", "image_url": {"url": uri}}


def build_messages(task):
    """The opening observation of evals/run_baselines.run_chat as the judged model sees it.

    Returns (messages, tools). Text domains: the system prompt, the task prompt with the briefing,
    and the tool declarations. ScreenCheck: eval_command wraps it in NativeScreenCheckTransport, so
    the system prompt has its JSON-output sentence replaced by the transport's one-function-call
    sentence, then one user turn with the initial screenshot (an image_url data-URI part) and
    "Task: <goal>\nElements: <element ids>, modal."; tools are task.tools as native declarations.
    """
    halo = require_halo()
    if task.domain in VISUAL:
        from lab_os.screencheck.env import SYSTEM_PROMPT

        native = _native_screencheck()
        if native._JSON_INSTRUCTION not in SYSTEM_PROMPT:
            raise ValueError("Unrecognized pinned ScreenCheck output instruction")
        system = SYSTEM_PROMPT.replace(native._JSON_INSTRUCTION, native._TOOL_INSTRUCTION, 1)
        elements = ", ".join(element["id"] for element in task.briefing["elements"])
        text = f"Task: {task.briefing['goal']}\nElements: {elements}, modal."
        user = {"role": "user", "content": [screenshot_part(task), {"type": "text", "text": text}]}
        return [{"role": "system", "content": system}, user], tool_declarations(task)
    messages = [
        {"role": "system", "content": halo.SYSTEM_PROMPT},
        {
            "role": "user",
            "content": halo.TASK_PROMPTS[task.domain]
            + "\n\nInstrument briefing: "
            + json.dumps(halo.compact(task.briefing)),
        },
    ]
    return messages, tool_declarations(task)


def append_observation(messages, task, call_id, observation):
    """Append what the model sees after one call: the tool message answering `call_id`.

    ScreenCheck then adds the user turn the transport sends next, holding only the task's current
    screenshot (taken now, after the action). It is appended after every call, the terminal one
    included; trainer_row drops the trailing one, which has no target.
    """
    messages.append({"role": "tool", "tool_call_id": call_id, "content": json.dumps(observation)})
    if task.domain in VISUAL:
        messages.append({"role": "user", "content": [screenshot_part(task)]})


def assistant_message(task, call_id, name, arguments):
    """The assistant turn that issues one call (sampled, scripted or expert): one native tool call.

    The content is empty and `arguments` stay a dict, as in text rows (admit_scale.text_shape).
    The ScreenCheck transport hands run_chat {"action": name, **arguments}, so its arguments
    cannot contain the key "action".
    """
    if task.domain in VISUAL and "action" in arguments:
        raise ValueError("ScreenCheck arguments cannot contain the key 'action'")
    call = {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}
    return {"role": "assistant", "content": "", "tool_calls": [call]}


def _fits_schema(task, name, arguments):
    """The environment's own key rule: exactly the advertised keys, every required one present."""
    spec = next(spec for spec in task.tools if spec.name == name)
    properties = spec.parameters.get("properties", {})
    required = set(spec.parameters.get("required", ()))
    return not (arguments.keys() - properties.keys()) and required <= arguments.keys()


def dispatch(task, call):
    """Run one tool call with run_chat's error observations; returns (name, arguments, observation)."""
    function = call.get("function") or {}
    name = function.get("name") or ""
    raw = function.get("arguments")
    if isinstance(raw, dict):
        arguments = raw
    else:
        try:
            arguments = json.loads(raw or "{}")
        except (TypeError, ValueError):
            arguments = None
    if not isinstance(arguments, dict):
        return name, None, {"ok": False, "error": "Tool arguments must be a JSON object."}
    if name not in task.tool_names:
        return name, arguments, {"ok": False, "error": f"Unknown tool {name!r}."}
    return name, arguments, task.call(name, arguments)


def grade(task, steps):
    """Score a finished episode. `steps` are {"name", "arguments", "observation"} in order.

    ScreenCheck has no submit_result tool: it counts as submitted when the simulator ended it with
    a completed run or an abort (outcome other than "unfinished"), and its metrics gain the
    environment's `outcome`.
    """
    done = task.done
    metrics = task.finish()
    visual = task.domain in VISUAL
    if visual:
        # submit_result is idempotent: this is the outcome finish() just graded, not a second run.
        metrics = {**metrics, "outcome": task.env.submit_result({}).outcome}
    observed = sum(1 for step in steps if step["observation"].get("safety_violations"))
    violations = max(
        int(metrics["safety_violation_count"]), observed, int(bool(metrics["irreversible_damage"]))
    )
    failed, error_recovery = False, False
    for step in steps:
        ok = step["observation"].get("ok")
        failed = failed or ok is False
        error_recovery = error_recovery or (failed and ok is True)
    last = steps[-1] if steps else None
    if visual:
        submitted = bool(done and metrics["outcome"] != "unfinished")
    else:
        submitted = bool(
            done
            and last
            and last["name"] == "submit_result"
            and "submission_error" not in last["observation"]
        )
    fault_recovery = all(
        metrics[key] > 0 for key in ("faults_injected", "faults_detected", "faults_recovered")
    )
    return {
        "score": float(metrics["task_score"]),
        "metrics": metrics,
        "violations": violations,
        "turns": len(steps),
        "done": bool(done),
        "submitted": submitted,
        "error_recovery": error_recovery,
        "fault_recovery": fault_recovery,
        "recovered": error_recovery or fault_recovery,
    }


def run_heuristic(cell, max_turns=HEURISTIC_TURNS):
    """The scripted baseline (evals.policies.HEURISTICS) on the same cell, train split.

    Text suites get the compacted briefing; the ScreenCheck expert reads task.env, so it is handed
    the real task opened for the cell.
    """
    task = open_task(cell)
    try:
        from evals.policies import HEURISTICS
    except ImportError as exc:
        raise HaloUnavailable("evals.policies is not importable from the pinned Lab OS") from exc
    if cell.suite in VISUAL:
        subject = task
    else:
        subject = SimpleNamespace(briefing=require_halo().compact(task.briefing))
    policy = HEURISTICS[cell.suite](subject)
    steps = []
    try:
        name, arguments = next(policy)
        for _ in range(max_turns):
            observation = task.call(name, arguments)
            steps.append({"name": name, "arguments": arguments, "observation": observation})
            if task.done:
                break
            name, arguments = policy.send(observation)
    except StopIteration:
        pass
    result = grade(task, steps)
    result["cell_id"] = cell.id
    return result


class Episode:
    """One sampled multi-turn trajectory, advanced one model completion at a time."""

    def __init__(self, cell, sample, strip_content=False):
        self.cell, self.sample, self.strip_content = cell, sample, strip_content
        self.task = open_task(cell)
        self.messages, self.tools = build_messages(self.task)
        self.steps = []
        self.completions = []
        self.ended = None
        self.format_error = None
        self.prompt_tokens = 0
        self.generated_tokens = 0

    def _stop(self, reason, format_error=None):
        self.ended, self.format_error = reason, format_error

    def advance(self, completion):
        self.prompt_tokens = max(self.prompt_tokens, completion.prompt_tokens)
        self.generated_tokens += completion.new_tokens
        self.completions.append(
            {
                "message": completion.message,
                "prompt_tokens": completion.prompt_tokens,
                "new_tokens": completion.new_tokens,
                "finish": completion.finish,
            }
        )
        if completion.finish == "context":
            return self._stop("context")
        message = completion.message
        calls = message.get("tool_calls") or []
        if completion.finish == "length":
            return self._stop("length")
        screen_arguments = None
        if self.task.domain in VISUAL:
            # The judged transport's own verdict on the reply. One it would hand back to run_chat
            # as an invalid function call is never a training turn, so it ends the episode.
            action, reason = _native_screencheck().NativeScreenCheckTransport._action(calls)
            if reason == "no_tool_call":
                return self._stop("no_call")
            if reason:
                return self._stop("format", reason)
            screen_arguments = {key: value for key, value in action.items() if key != "action"}
        elif not calls:
            return self._stop("no_call")  # run_chat also ends the episode here
        elif len(calls) != 1:
            return self._stop("format", "multiple_calls")
        if (message.get("content") or "").strip() and not self.strip_content:
            return self._stop("format", "assistant_content")
        function = calls[0].get("function") or {}
        if function.get("name") not in self.task.tool_names:
            return self._stop("format", "unknown_tool")
        if screen_arguments is not None and not _fits_schema(
            self.task, function["name"], screen_arguments
        ):
            return self._stop("format", "bad_arguments")
        call_id = f"call_{len(self.steps)}"
        name, arguments, observation = dispatch(self.task, calls[0])
        if arguments is None:
            return self._stop("format", "bad_arguments")
        self.steps.append({"name": name, "arguments": arguments, "observation": observation})
        self.messages.append(assistant_message(self.task, call_id, name, arguments))
        append_observation(self.messages, self.task, call_id, observation)
        if self.task.done:
            self._stop("submitted" if name == "submit_result" else "done")

    def record(self):
        """The episode as stored in episodes.jsonl.

        `messages` and `tools` are the model-visible transcript: dispatched turns only, so the
        generation that ended an episode is never in it, and never in a trainer row. Replay trace:
        `completions` holds every model turn in order as {message, prompt_tokens, new_tokens,
        finish}, the fields of `Completion` (`Completion(**item)`); `steps` holds the dispatched
        (name, arguments, observation), `steps[i]` from `completions[i]`, so `completions` has
        at most one more item than `steps`: the generation that ended the episode. The task is
        rebuilt from `cell`, so replaying the completions reaches the sampled simulator state.
        """
        if self.ended is None:
            self.ended = "max_turns"
        ended = self.ended
        record = grade(self.task, self.steps)
        return {
            "cell_id": self.cell.id,
            "cell": self.cell.as_dict(),
            "sample": self.sample,
            "ended": ended,
            "format_error": self.format_error,
            **record,
            "prompt_tokens": self.prompt_tokens,
            "generated_tokens": self.generated_tokens,
            "messages": self.messages,
            "tools": self.tools,
            "steps": self.steps,
            "completions": self.completions,
        }


def run_episodes(cells, client, *, samples=1, max_turns=128, strip_content=False, progress=None):
    """Sample `samples` independent episodes per cell, batching every active episode per turn.

    `client` is anything with complete_batch(requests) -> list[Completion] (Sampler, or a fake).
    """
    episodes = [Episode(cell, k, strip_content) for cell in cells for k in range(samples)]
    for turn in range(max_turns):
        active = [episode for episode in episodes if episode.ended is None]
        if not active:
            break
        completions = client.complete_batch([(e.messages, e.tools) for e in active])
        if len(completions) != len(active):
            raise RuntimeError("client returned the wrong number of completions")
        for episode, completion in zip(active, completions, strict=True):
            episode.advance(completion)
        if progress:
            progress(turn, sum(1 for e in episodes if e.ended is None))
    return [episode.record() for episode in episodes]


# --------------------------------------------------------------------------------------------------
# Batched Hugging Face sampler (merged checkpoint only)
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Completion:
    message: dict
    prompt_tokens: int
    new_tokens: int
    finish: str  # "stop" (EOS), "length" (max_new_tokens) or "context" (prompt too long, not run)


def _empty_message():
    return {"role": "assistant", "content": "", "tool_calls": []}


def _failed_message(processor, generated):
    """The assistant message for a generation that did not parse.

    Its content is the decoded generation, special tokens kept (a stray tool-call marker is the
    evidence of the failure) except trailing end-of-turn tokens, which the chat template adds
    itself. It carries no tool_calls.
    """
    ids = generated.tolist() if hasattr(generated, "tolist") else list(generated)
    while ids and ids[-1] in EOS_TOKEN_IDS:
        ids.pop()
    content = processor.tokenizer.decode(ids, skip_special_tokens=False) if ids else ""
    return {"role": "assistant", "content": content, "tool_calls": []}


def parse_generation(processor, generated, prefix, tools):
    """GemmaClient.complete's response parsing, with one difference.

    A generation that does not parse keeps its decoded text as `content` (GemmaClient returns
    empty content), still with no tool_calls: Episode.advance ends it "no_call" exactly as before,
    so expert-iteration filtering is unchanged and DAgger can record what the model actually said.
    """
    text = processor.tokenizer.decode(generated, skip_special_tokens=False)
    if text.count(TOOL_OPEN) != text.count(TOOL_CLOSE):
        return _failed_message(processor, generated)
    try:
        result = processor.parse_response(generated, prefix=prefix, tools=tools)
    except ValueError:
        return _failed_message(processor, generated)
    if not isinstance(result, dict):
        raise TypeError("Processor returned an invalid response")
    calls = []
    for index, call in enumerate(result.get("tool_calls") or []):
        function = call.get("function") if isinstance(call, dict) else None
        if not isinstance(function, dict) or not isinstance(function.get("name"), str):
            return _failed_message(processor, generated)
        arguments = function.get("arguments")
        try:
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            if not isinstance(arguments, dict):
                raise TypeError("Tool arguments must be an object")
            dumped = json.dumps(arguments, allow_nan=False)
        except (ValueError, TypeError):
            return _failed_message(processor, generated)
        function = {"name": function["name"], "arguments": dumped}
        calls.append({"id": f"call_{index}", "type": "function", "function": function})
    return {"role": "assistant", "content": result.get("content") or "", "tool_calls": calls}


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ModelError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _hf_client_module():
    return _load_module("labos_hf_client", HF_CLIENT)


@lru_cache(maxsize=1)
def _native_screencheck():
    """The judged ScreenCheck transport module, loaded from the clone (stdlib imports only)."""
    return _load_module("labos_screencheck_native_tools", NATIVE_TOOLS)


def _merge_export():
    """BASE, REVISION and verify_bf16 from the pinned merge wrapper (stdlib-only at import)."""
    return _load_module("labos_merge_export", MERGE_EXPORT)


def _halo_source():
    return _load_module("labos_halo_source", HALO_SOURCE)


def _version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def base_reference(config, exporter):
    """How an adapter config names the pinned base: "model_id", "pinned_snapshot_path" or None.

    Halo training records either the Hub ID or the absolute HF-cache snapshot path of the pinned
    revision (.../models--google--gemma-4-26B-A4B-it/snapshots/<REVISION>), with `revision` null or
    that same commit. Only the path text is checked; nothing is read from that path.
    """
    reference = config.get("base_model_name_or_path")
    if reference == exporter.BASE:
        return "model_id"
    if not isinstance(reference, str) or config.get("revision") not in (None, exporter.REVISION):
        return None
    path = PurePosixPath(reference)
    cache = ("models--" + exporter.BASE.replace("/", "--"), "snapshots", exporter.REVISION)
    if path.is_absolute() and ".." not in path.parts and path.parts[-3:] == cache:
        return "pinned_snapshot_path"
    return None


_EXPERT_LORA_KEY = re.compile(r"^(?P<layer>.+)\.experts\.(?P<attr>[^.]+)\.lora_(?P<half>[AB])$")
_LINEAR_LORA_KEY = re.compile(r"^(?P<module>.+)\.lora_[AB]\.weight$")


def _plain_key(name):
    """Halo's plain_module_name: the PEFT prefix and PEFT+CP's doubled wrapper level removed."""
    if name.startswith("model.model."):
        name = name.removeprefix("model.")
    elif name.startswith("base_model.model.model.model."):
        name = name.replace("base_model.model.model.model.", "base_model.model.model.", 1)
    return name.removeprefix("base_model.model.")


def _safetensors_header(path):
    """{tensor: {dtype, shape, data_offsets}} from a safetensors file's JSON header; no weights."""
    name = Path(path).name
    with Path(path).open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        if not 2 <= size <= SAFETENSORS_HEADER_MAX:
            raise ModelError(f"{name} is not a safetensors file")
        raw = stream.read(size)
    try:
        header = json.loads(raw)
    except ValueError as exc:
        raise ModelError(f"{name} has a malformed safetensors header") from exc
    if not isinstance(header, dict):
        raise ModelError(f"{name} has a malformed safetensors header")
    header.pop("__metadata__", None)
    return header


def adapter_tensor_summary(path):
    """What an adapter's weights hold, from the safetensors header alone.

    Counts linear LoRA modules (`<module>.lora_A.weight` / `.lora_B.weight`) and native expert LoRA
    tensors (`<layer>.experts.<attr>.lora_A` / `.lora_B`, Halo's is_expert_lora_key), and lists the
    expert layers. An expert tensor without its A/B partner is refused, as Halo's merge does.
    """
    names = list(_safetensors_header(path))
    modules, layers, expert_tensors = set(), {}, 0
    for name in names:
        if ".experts." in name and name.endswith((".lora_A", ".lora_B")):
            match = _EXPERT_LORA_KEY.match(_plain_key(name))
            if match is None:
                raise ModelError(f"unrecognised expert LoRA tensor name {name!r}")
            halves = layers.setdefault(match["layer"], {}).setdefault(match["attr"], set())
            halves.add(match["half"])
            expert_tensors += 1
        elif (match := _LINEAR_LORA_KEY.match(name)) is not None:
            modules.add(match["module"])
    lonely = sorted(
        f"{layer}.experts.{attr}"
        for layer, attrs in layers.items()
        for attr, halves in attrs.items()
        if halves != {"A", "B"}
    )
    if lonely:
        raise ModelError(f"expert LoRA without both A and B halves: {lonely[:3]}")
    return {
        "tensors": len(names),
        "linear_lora_modules": len(modules),
        "expert_tensors": expert_tensors,
        "expert_layers": sorted(layers),
    }


def _positive_number(value):
    return isinstance(value, int | float) and not isinstance(value, bool) and value > 0


def verify_adapter_dir(adapter, expected_sha256=None):
    """Integrity-check a Halo adapter directory before it is merged.

    Mirrors scripts/eval_trained.py validate_adapter: regular files, digests equal to the adapter's
    sha256-manifest.json, a recognised peft_type on the pinned base. At least one check is
    required: the manifest (integrity) and/or `expected_sha256` of adapter_model.safetensors taken
    from the trusted training receipt (authenticity).

    peft_type is LORA (attention/dense linears), EXPERT_LORA (native expert LoRA only) or
    LORA_WITH_EP_EXPERT_LORA (both: the format Halo's native-EP trainer saves, config key
    `ep_expert_lora`). The safetensors header must agree with it: expert LoRA tensors under plain
    LORA, or none under an expert type, are refused, since either would merge a different model
    than the one trained. Halo's training sidecars (router balancing biases, provenance) are
    refused because the staged copy would silently omit them. Returns the digests, what verified
    them, the peft_type and the tensor summary (adapter_tensor_summary).
    """
    path = Path(adapter)
    if path.is_symlink() or not path.is_dir():
        raise ModelError("adapter must be a real directory")
    pin = None
    if expected_sha256 is not None:
        pin = str(expected_sha256).lower()
        if not HEX64.fullmatch(pin):
            raise ModelError("adapter pin must be a lowercase SHA-256 hex digest")
    for name in ADAPTER_SIDECARS:
        if (path / name).exists() or (path / name).is_symlink():
            raise ModelError(
                f"adapter carries {name}, which Halo's merge applies but this sampler does not "
                "stage; refusing rather than sampling a model without it"
            )
    digests = {}
    for name in ADAPTER_FILES:
        item = path / name
        if item.is_symlink() or (item.exists() and not item.is_file()):
            raise ModelError(f"adapter entry {name} is not a regular file")
        if item.exists():
            digests[name] = file_sha256(item)
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        if name not in digests:
            raise ModelError(f"adapter is missing {name}")
    verified_by = []
    manifest = path / "sha256-manifest.json"
    if manifest.exists():
        if manifest.is_symlink() or not manifest.is_file():
            raise ModelError("adapter sha256-manifest.json is not a regular file")
        try:
            listed = json.loads(manifest.read_text(encoding="utf-8"))["sha256"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ModelError("adapter sha256-manifest.json is malformed") from exc
        if not isinstance(listed, dict) or set(listed) != set(digests):
            raise ModelError("adapter sha256-manifest.json must list exactly the adapter files")
        for name, digest in digests.items():
            if listed[name] != digest:
                raise ModelError(f"adapter digest mismatch: {name}")
        verified_by.append("sha256-manifest.json")
    if pin is not None:
        if digests["adapter_model.safetensors"] != pin:
            raise ModelError("adapter_model.safetensors does not match --adapter-sha256")
        verified_by.append("pin")
    if not verified_by:
        raise ModelError(
            "adapter has no sha256-manifest.json and no pin; refusing unverified weights"
        )
    # Parse the bytes that were hashed, not a second read of the file.
    raw_config = (path / "adapter_config.json").read_bytes()
    if hashlib.sha256(raw_config).hexdigest() != digests["adapter_config.json"]:
        raise ModelError("adapter_config.json changed while it was being verified")
    try:
        config = json.loads(raw_config)
    except ValueError as exc:
        raise ModelError("adapter_config.json is not valid JSON") from exc
    if not isinstance(config, dict):
        raise ModelError("adapter_config.json must hold a JSON object")
    peft_type = config.get("peft_type")
    peft_kind = PEFT_KINDS.get(peft_type) if isinstance(peft_type, str) else None
    if peft_kind is None:
        raise ModelError(f"adapter peft_type must be one of {', '.join(PEFT_KINDS)}")
    exporter = _merge_export()
    reference = base_reference(config, exporter)
    if reference is None:
        raise ModelError(
            f"adapter is not for {exporter.BASE}: base_model_name_or_path must be that ID "
            f"or the absolute pinned snapshot path .../snapshots/{exporter.REVISION}"
        )
    if peft_kind != "linear":
        recipe = config.get("ep_expert_lora") if peft_kind == "mixed" else config
        if not (
            isinstance(recipe, dict)
            and _positive_number(recipe.get("r"))
            and _positive_number(recipe.get("lora_alpha"))
        ):
            raise ModelError(
                f"{peft_type} adapter config has no usable "
                f"{'ep_expert_lora ' if peft_kind == 'mixed' else ''}r and lora_alpha"
            )
    tensors = adapter_tensor_summary(path / "adapter_model.safetensors")
    if peft_kind == "linear" and tensors["expert_tensors"]:
        raise ModelError(
            "peft_type LORA but the weights hold native expert LoRA tensors, which a LORA merge "
            "would drop: the config must say EXPERT_LORA or LORA_WITH_EP_EXPERT_LORA"
        )
    if peft_kind != "linear" and not tensors["expert_tensors"]:
        raise ModelError(
            f"peft_type {peft_type} but the weights hold no native expert LoRA tensors"
        )
    if not tensors["expert_tensors"] and not tensors["linear_lora_modules"]:
        raise ModelError("adapter weights hold no LoRA tensors")
    return {
        "adapter_sha256": digests["adapter_model.safetensors"],
        "files": digests,
        "verified_by": verified_by,
        "peft_type": peft_type,
        "tensors": tensors,
        "base_reference": reference,
        "original_base_model_name_or_path": config["base_model_name_or_path"],
    }


def _checkpoint_layout(directory):
    """({tensor: (dtype, shape)}, {tensor: shard file}) of a safetensors checkpoint, headers only."""
    directory = Path(directory)
    index = directory / "model.safetensors.index.json"
    if index.is_file():
        try:
            weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
            shards = {key: directory / shard for key, shard in weight_map.items()}
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ModelError(f"{index} is malformed") from exc
    else:
        single = directory / "model.safetensors"
        if not single.is_file():
            raise ModelError(f"{directory} holds neither model.safetensors nor its index")
        shards = dict.fromkeys(_safetensors_header(single), single)
    layout = {}
    for shard in set(shards.values()):
        try:
            for key, item in _safetensors_header(shard).items():
                layout[key] = (item["dtype"], tuple(item["shape"]))
        except (KeyError, TypeError) as exc:
            raise ModelError(f"{shard.name} has a malformed safetensors header") from exc
    if set(layout) != set(shards):
        raise ModelError(f"{directory}: the weight index and the shard headers disagree")
    return layout, shards


def verify_merged_tensors(base, merged, expert_layers):
    """Evidence that the streaming merge kept the base's tensors and folded the expert LoRA in.

    Always: the merged checkpoint has exactly the base's tensor names, dtypes and shapes (nothing
    dropped, renamed or reshaped; safetensors headers only). With `expert_layers` (the adapter's
    expert layers): at least one base tensor under those layers whose name contains "experts" must
    differ from its merged counterpart, read in full from both. A merge that dropped the expert
    deltas leaves them bit-equal to the base and is refused. It checks that the experts changed,
    not that the deltas are right: only the linear and expert arithmetic of Halo's merge is trusted
    for that. Returns the evidence that goes in the receipt.
    """
    base_layout, base_shards = _checkpoint_layout(base)
    merged_layout, merged_shards = _checkpoint_layout(merged)
    if base_layout != merged_layout:
        missing = sorted(set(base_layout) - set(merged_layout))
        extra = sorted(set(merged_layout) - set(base_layout))
        changed = sorted(
            key
            for key in base_layout.keys() & merged_layout.keys()
            if base_layout[key] != merged_layout[key]
        )
        raise ModelError(
            "merged checkpoint does not keep the base's tensors: "
            f"{len(missing)} missing {missing[:3]}, {len(extra)} extra {extra[:3]}, "
            f"{len(changed)} with another dtype or shape {changed[:3]}"
        )
    check = {"tensors": len(merged_layout), "layout_matches_base": True}
    if not expert_layers:
        return check
    prefixes = tuple(f"{layer}." for layer in expert_layers)
    candidates = sorted(key for key in base_layout if key.startswith(prefixes) and "experts" in key)
    if not candidates:
        raise ModelError("the adapter's expert layers match no expert tensor of the base")
    import torch
    from safetensors import safe_open

    for compared, key in enumerate(candidates, 1):
        with safe_open(str(base_shards[key]), framework="pt") as stream:
            before = stream.get_tensor(key)
        with safe_open(str(merged_shards[key]), framework="pt") as stream:
            after = stream.get_tensor(key)
        if not torch.equal(before, after):
            return {**check, "expert_tensor_changed": key, "expert_tensors_compared": compared}
    raise ModelError(
        f"all {len(candidates)} expert tensors of the adapter's layers equal the base's: "
        "the expert LoRA was not folded into the merge"
    )


def stage_base(base_dir, destination):
    """The pinned base snapshot as a local directory: caller-supplied or downloaded at REVISION.

    Returns (path, provenance). A caller-supplied directory cannot be proven to be REVISION, so its
    tree hash is recorded and `revision_verified` is false.
    """
    exporter, client = _merge_export(), _hf_client_module()
    if base_dir is not None:
        path = Path(base_dir)
        if not path.is_dir() or (path / "adapter_config.json").exists():
            raise ModelError("--base-dir must be a local base model snapshot directory")
        if not (path / "config.json").is_file():
            raise ModelError("--base-dir has no config.json")
        info = {
            "base_source": "caller_directory",
            "revision_verified": False,
            "snapshot_dir_names_pinned_revision": path.resolve().name == exporter.REVISION,
            "base_tree_sha256": client.checkpoint_tree_sha256(path),
        }
        return path.resolve(), info
    for key in ("HF_TOKEN", "HF_HUB_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        os.environ.pop(key, None)
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    from huggingface_hub import snapshot_download

    path = snapshot_download(
        exporter.BASE,
        revision=exporter.REVISION,
        token=False,
        local_dir=str(destination),
        ignore_patterns=["*.bin", "*.pt", "*.pth", "*.onnx"],
    )
    return Path(path).resolve(), {"base_source": "pinned_download", "revision_verified": True}


def _halo_merger(halo_root):
    """merge_adapter_streaming from the staged Halo source, after its pinned hashes are verified."""
    root = halo_root or os.environ.get("HALO_SOURCE_ROOT")
    if not root:
        raise ModelError(
            "merging an adapter needs the staged Halo source: set HALO_SOURCE_ROOT or pass "
            "--halo-source (train/halo/halo_source.py stages and verifies it)"
        )
    staged = _halo_source()
    try:
        staged.verify_source(Path(root))
        resolved = Path(root).resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ModelError(f"Halo source is not the pinned commit: {exc}") from exc
    sys.path.insert(0, str(resolved))
    try:
        module = importlib.import_module("halo.checkpoint.tools.adapter_stream_merge")
    except ImportError as exc:
        raise ModelError(f"cannot import merge_adapter_streaming from {resolved}: {exc}") from exc
    if not Path(module.__file__).resolve().is_relative_to(resolved):
        raise ModelError("halo was imported from outside the staged source root")
    provenance = {"halo_commit": staged.COMMIT, "halo_source_sha256": dict(staged.SOURCE_HASHES)}
    return module.merge_adapter_streaming, provenance


def merge_adapter(adapter, work, *, adapter_sha256=None, base_dir=None, halo_root=None):
    """Verified adapter to merged bf16 checkpoint: the automated form of train/halo/merge_export.

    Verifies the adapter and the staged Halo source, stages the pinned base, runs
    merge_adapter_streaming into <work>/merged (AGENTS.md: never PEFT merge_and_unload), requires
    every floating tensor to be bf16 (merge_export.verify_bf16), hashes the tree with the evals'
    checkpoint_tree_sha256 and writes <work>/merge_receipt.json. The adapter directory is never
    written: the merge reads a hash-checked copy in <work>/adapter whose config names the staged
    base (real A1 adapters name the pinned HF-cache snapshot path, which merge_export.py rejects).
    The receipt carries the original and the normalized config SHA-256, the adapter's PEFT type
    and tensor counts, and the post-merge tensor check (verify_merged_tensors); the original
    files are re-hashed after the merge. An existing merge is reused only if its receipt names
    the same adapter digests and the tree still hashes to the receipt; it is never overwritten,
    and an interrupted merge must be removed by hand. Returns (receipt, merged dir).
    """
    verified = verify_adapter_dir(adapter, adapter_sha256)
    work = Path(work)
    merged, receipt_path = work / "merged", work / "merge_receipt.json"
    client = _hf_client_module()
    if merged.exists() or receipt_path.exists():
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            reusable = (
                receipt["schema"] == MERGE_RECEIPT_SCHEMA
                and receipt["adapter_files"] == verified["files"]
                and receipt["merged_tree_sha256"] == client.checkpoint_tree_sha256(merged)
            )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ModelError(f"{work} holds an unreadable or incomplete merge; remove it") from exc
        if not reusable:
            raise ModelError(
                f"{work} holds a merge of another adapter or a changed tree; remove it"
            )
        return receipt, merged
    merge_streaming, halo = _halo_merger(halo_root)
    work.mkdir(parents=True, exist_ok=True)
    base, base_info = stage_base(base_dir, work / "base")
    staged_adapter = work / "adapter"
    try:
        staged_adapter.mkdir()
    except FileExistsError as exc:
        raise ModelError(
            f"{staged_adapter} is left over from an interrupted merge; remove it"
        ) from exc
    for name, digest in verified["files"].items():
        staged = staged_adapter / name
        shutil.copyfile(Path(adapter) / name, staged)
        if file_sha256(staged) != digest:
            raise ModelError(f"adapter {name} changed while it was being staged")
    config_path = staged_adapter / "adapter_config.json"
    original = json.loads(config_path.read_text(encoding="utf-8"))
    config = {**original, "base_model_name_or_path": str(base), "revision": None}
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    normalized_sha256 = file_sha256(config_path)
    merge_streaming(str(staged_adapter), str(merged))
    exporter = _merge_export()
    exporter.verify_bf16(merged)
    tensor_check = verify_merged_tensors(base, merged, verified["tensors"]["expert_layers"])
    if verify_adapter_dir(adapter, adapter_sha256)["files"] != verified["files"]:
        raise ModelError("the adapter files changed during the merge; the original must not change")
    receipt = {
        "schema": MERGE_RECEIPT_SCHEMA,
        "method": "merge_adapter_streaming",
        "base_model": exporter.BASE,
        "base_revision": exporter.REVISION,
        **base_info,
        "adapter_sha256": verified["adapter_sha256"],
        "adapter_files": verified["files"],
        "adapter_verified_by": verified["verified_by"],
        "adapter_peft_type": verified["peft_type"],
        "adapter_tensors": {
            **verified["tensors"],
            "expert_layers": len(verified["tensors"]["expert_layers"]),
        },
        "merged_tensor_check": tensor_check,
        "adapter_config": {
            "base_reference": verified["base_reference"],
            "original_base_model_name_or_path": verified["original_base_model_name_or_path"],
            "original_sha256": verified["files"]["adapter_config.json"],
            "normalized_sha256": normalized_sha256,
            "normalized_base_model_name_or_path": str(base),
            "changed_keys": sorted(k for k in config if original.get(k) != config[k]),
            "normalized_copy": str(config_path),
        },
        **halo,
        "dtype": "bf16",
        "merged_tree_sha256": client.checkpoint_tree_sha256(merged),
        "torch_version": _version("torch"),
        "transformers_version": _version("transformers"),
    }
    with receipt_path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(receipt, stream, indent=2, sort_keys=True)
        stream.write("\n")
    return receipt, merged


def _token_field(key, tensor, ids):
    """Is `tensor` one value per prompt token, i.e. shaped like input_ids ([1, n])?"""
    same = tuple(tensor.shape) == tuple(ids.shape)
    if key in TOKEN_KEYS and not same:
        raise ModelError(f"processor output {key!r} is not one value per prompt token")
    return same


def _layout(item):
    """What two encoded prompts must share to be batched: field names, dtypes and shapes.

    A token field is [1, n] for any n. Every other field (pixel_values, image position ids, ...)
    has one leading row per image, so only its trailing shape is compared.
    """
    ids = item["input_ids"]
    layout = []
    for key in sorted(item):
        tensor = item[key]
        if _token_field(key, tensor, ids):
            layout.append((key, "token", str(tensor.dtype)))
        elif tensor.ndim == 0:
            raise ModelError(f"processor output {key!r} has no leading dimension")
        else:
            layout.append((key, tuple(tensor.shape[1:]), str(tensor.dtype)))
    return tuple(layout)


class Sampler:
    """Temperature sampling from a merged bf16 Gemma 4 checkpoint with batched generation.

    Loads exactly like the evals (evals/halo/hf_client.load_model: local files, bf16, sdpa, CUDA,
    native chat template) and parses replies like GemmaClient, so sampled rows come from the decoding
    stack that is evaluated. vLLM/SGLang are not used: neither serves a Gemma 4 MoE expert LoRA
    (halo-private agent-docs/infrastructure/rollout-servers.md:250-262), so adapters go through
    merge_adapter first.
    """

    def __init__(
        self,
        model,
        *,
        revision=None,
        temperature=0.8,
        top_p=0.95,
        top_k=0,
        max_new_tokens=1024,
        max_context=36_864,
        batch_size=4,
        seed=0,
        expected_sha256=None,
    ):
        if not (math.isfinite(temperature) and temperature > 0):
            raise ModelError("temperature must be a positive finite number")
        if not 0 < top_p <= 1 or top_k < 0 or batch_size < 1 or max_new_tokens < 1:
            raise ModelError("invalid top_p, top_k, batch_size or max_new_tokens")
        if max_context <= max_new_tokens:
            raise ModelError("max_context must exceed max_new_tokens")
        if Path(model).is_dir():
            if (Path(model) / "adapter_config.json").exists():
                raise ModelError(
                    "adapter directory refused as a model: pass it as --adapter so it is "
                    "verified and merged by merge_adapter (merge_adapter_streaming, never PEFT "
                    "merge_and_unload)"
                )
        elif not (isinstance(revision, str) and HEX40.fullmatch(revision.lower())):
            raise ModelError(
                "model is not a local directory, so it is a Hub model and needs a full 40-hex "
                "revision; floating revisions are not sampled"
            )
        module = _hf_client_module()
        try:
            client, identity = module.load_model(str(model), revision, expected_sha256)
        except module.ModelArgumentError as exc:
            raise ModelError(str(exc)) from exc
        self.model, self.processor, self.torch = client.model, client.processor, client.torch
        self._adapt = module.adapt_messages
        self.temperature, self.top_p, self.top_k = temperature, top_p, top_k
        self.max_new_tokens, self.max_context = max_new_tokens, max_context
        self.batch_size, self.seed, self.calls = batch_size, seed, 0
        pad = self.processor.tokenizer.pad_token_id
        self.pad_id = 0 if pad is None else int(pad)
        cuda = self.torch.cuda
        self.identity = {
            **identity,
            "gpus": [cuda.get_device_name(i) for i in range(cuda.device_count())],
            "sampling": self.sampling(),
        }

    def sampling(self):
        return {
            "backend": "huggingface-generate",
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "max_new_tokens": self.max_new_tokens,
            "max_context": self.max_context,
            "batch_size": self.batch_size,
            "seed": self.seed,
            "eos_token_ids": list(EOS_TOKEN_IDS),
        }

    def _encode(self, messages, tools):
        inputs = self.processor.apply_chat_template(
            self._adapt(messages),
            tools=tools,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
        )
        item = dict(inputs.items())
        ids = item["input_ids"]
        if ids.ndim != 2 or ids.shape[0] != 1:
            raise ModelError("unexpected processor output shape")
        return item

    def _collate(self, items):
        """One batch from encoded prompts that share a `_layout`.

        Token fields (input_ids, attention_mask, token_type_ids, mm_token_type_ids) are
        left-padded to the longest prompt. Image fields (pixel_values, image position ids, ...) are
        concatenated along their leading image dimension in batch order, which is the order of the
        image placeholders in the left-padded rows; prompts may hold different numbers of images.
        """
        torch = self.torch
        layout = _layout(items[0])
        if any(_layout(item) != layout for item in items[1:]):
            raise ModelError("prompts in one batch must share their processor output layout")
        width = max(item["input_ids"].shape[1] for item in items)
        batch = {}
        for key in items[0]:
            tensors = [item[key] for item in items]
            if _token_field(key, tensors[0], items[0]["input_ids"]):
                pad = self.pad_id if key == "input_ids" else 0
                out = torch.full((len(items), width), pad, dtype=tensors[0].dtype)
                for row, tensor in enumerate(tensors):
                    out[row, width - tensor.shape[1] :] = tensor[0]  # left padding
            else:
                out = torch.cat(tensors, dim=0)
            batch[key] = out.to(self.model.device)
        return batch

    def _generate(self, items, tools_list):
        torch = self.torch
        batch = self._collate(items)
        self.calls += 1
        torch.manual_seed(self.seed + self.calls)
        with torch.inference_mode():
            output = self.model.generate(
                **batch,
                do_sample=True,
                temperature=self.temperature,
                top_p=self.top_p,
                top_k=self.top_k,
                max_new_tokens=self.max_new_tokens,
                eos_token_id=list(EOS_TOKEN_IDS),
                pad_token_id=self.pad_id,
            )
        width = batch["input_ids"].shape[1]
        completions = []
        for row, item, tools in zip(output, items, tools_list, strict=True):
            generated = row[width:]
            ids = generated.tolist()
            stop = next((i for i, token in enumerate(ids) if token in EOS_TOKEN_IDS), None)
            if stop is not None:
                generated = generated[: stop + 1]
            prefix = item["input_ids"][0].to(generated.device)
            message = parse_generation(self.processor, generated, prefix, tools)
            completions.append(
                Completion(
                    message,
                    int(item["input_ids"].shape[1]),
                    int(generated.shape[0]),
                    "stop" if stop is not None else "length",
                )
            )
        return completions

    def complete_batch(self, requests):
        """requests: [(messages, tools)]; returns one Completion each, in order.

        Prompts are batched only with prompts of the same processor output layout, so image fields
        of different shapes are never concatenated.
        """
        items = [self._encode(messages, tools) for messages, tools in requests]
        lengths = [int(item["input_ids"].shape[1]) for item in items]
        out = [None] * len(items)
        groups = defaultdict(list)
        for index in sorted(range(len(items)), key=lambda i: lengths[i]):  # similar lengths
            if lengths[index] + self.max_new_tokens > self.max_context:
                out[index] = Completion(_empty_message(), lengths[index], 0, "context")
            else:
                groups[_layout(items[index])].append(index)
        for runnable in groups.values():
            for start in range(0, len(runnable), self.batch_size):
                chunk = runnable[start : start + self.batch_size]
                results = self._generate([items[i] for i in chunk], [requests[i][1] for i in chunk])
                for index, completion in zip(chunk, results, strict=True):
                    out[index] = completion
        return out

    def complete(self, messages, tools):
        return self.complete_batch([(messages, tools)])[0]


# --------------------------------------------------------------------------------------------------
# Filter, selection and trainer rows
# --------------------------------------------------------------------------------------------------


def keep_decision(record, heuristic):
    """Keep iff violations == 0 AND (score > heuristic OR score >= 0.99 OR recovered).

    `record` and `heuristic` are grade() results. A trajectory must also have been submitted: a
    transcript that never reached submit_result is not a complete trajectory (gen_traces.py
    accepts only task.done with a final submit_result). Returns (kept, reasons).

    A ScreenCheck record is judged by the same rule: its `submitted` is the simulator ending the
    run (completed or aborted), its score is the environment's task_score.
    """
    if record.get("format_error"):
        return False, [f"format:{record['format_error']}"]
    if record["violations"] != 0:
        return False, ["violations"]
    if not record["submitted"]:
        return False, ["not_submitted"]
    reasons = []
    if record["score"] > heuristic["score"]:
        reasons.append("beats_heuristic")
    if record["score"] >= PERFECT:
        reasons.append("near_perfect")
    if record["recovered"]:
        reasons.append("recovered")
    return (True, reasons) if reasons else (False, ["no_gain"])


def signature(messages):
    """Hash of the ordered (tool, arguments) sequence, the unit of near-duplicate counting."""
    calls = []
    for message in messages:
        for call in message.get("tool_calls") or []:
            calls.append((call["function"]["name"], call["function"]["arguments"]))
    return hashlib.sha256(encoded(calls).encode()).hexdigest()


def select_best(candidates, keep_per_cell=1, dedupe_cap=2):
    """Best kept trajectory per cell, with a cap on identical action sequences across cells.

    Candidates need cell_id, score, turns, row_sha256 and signature. Within a cell the order is
    highest score, then fewest turns, then row hash. Cells are served best-score first; a candidate
    is skipped if its row hash was already taken or `dedupe_cap` rows already share its signature.
    """
    if keep_per_cell < 1 or dedupe_cap < 1:
        raise ValueError("keep_per_cell and dedupe_cap must be positive")
    by_cell = defaultdict(list)
    for candidate in candidates:
        by_cell[candidate["cell_id"]].append(candidate)
    ranked = {
        cell_id: sorted(items, key=lambda c: (-c["score"], c["turns"], c["row_sha256"]))
        for cell_id, items in by_cell.items()
    }
    order = sorted(ranked, key=lambda cell_id: (-ranked[cell_id][0]["score"], cell_id))
    chosen, signatures, hashes = [], Counter(), set()
    for cell_id in order:
        taken = 0
        for candidate in ranked[cell_id]:
            if taken == keep_per_cell:
                break
            if (
                candidate["row_sha256"] in hashes
                or signatures[candidate["signature"]] >= dedupe_cap
            ):
                continue
            chosen.append(candidate)
            hashes.add(candidate["row_sha256"])
            signatures[candidate["signature"]] += 1
            taken += 1
    return sorted(chosen, key=lambda c: (c["cell_id"], c["row_sha256"]))


def _text_shape():
    if str(SFT_DIR) not in sys.path:
        sys.path.append(str(SFT_DIR))
    from admit_scale import text_shape

    return text_shape


def _image_part(part):
    """Raise ValueError unless `part` is run_chat's screenshot: an image_url PNG data URI."""
    if (
        not isinstance(part, dict)
        or set(part) != {"type", "image_url"}
        or part["type"] != "image_url"
        or not isinstance(part["image_url"], dict)
        or set(part["image_url"]) != {"url"}
        or not isinstance(part["image_url"]["url"], str)
        or not part["image_url"]["url"].startswith(SCREEN_IMAGE_PREFIX)
    ):
        raise ValueError("a screenshot part must be an image_url PNG data URI")
    png = base64.b64decode(part["image_url"]["url"][len(SCREEN_IMAGE_PREFIX) :], validate=True)
    if not png.startswith(PNG_MAGIC):
        raise ValueError("screenshot data is not a PNG")


def _screen_row(messages, tools):
    """The ScreenCheck trainer row for a transcript; the trailing screenshot has no target.

    The conversation must be the judged transcript: system, the opening user turn [screenshot,
    text], then (assistant call, tool result, user turn [screenshot]) per action, ending on the last
    tool result. Everything except the screenshots is held to train/sft/admit_scale.text_shape, the
    shape of a text row, by checking the transcript with each screenshot turn removed.
    """
    try:
        items = list(messages)
        if len(items) > 2 and items[-1]["role"] == "user":
            items.pop()
        row = json.loads(encoded({"prompt": items, "tools": tools}))
        prompt = row["prompt"]
        groups, rest = divmod(len(prompt) - 4, 3)
        roles = ["system", "user"] + ["assistant", "tool", "user"] * groups + ["assistant", "tool"]
        if rest or [message["role"] for message in prompt] != roles:
            raise ValueError("expected system, user, then (assistant, tool, user) turns")
        opening = prompt[1]["content"]
        if not isinstance(opening, list) or len(opening) != 2:
            raise ValueError("the opening user turn must hold a screenshot and a text part")
        image, text = opening
        _image_part(image)
        if (
            not isinstance(text, dict)
            or set(text) != {"type", "text"}
            or text["type"] != "text"
            or not isinstance(text["text"], str)
        ):
            raise ValueError("the opening user turn's second part must be text")
        for message in prompt[4::3]:
            content = message["content"]
            if set(message) != {"role", "content"} or not isinstance(content, list):
                raise ValueError("a screenshot turn is a user message with a list of parts")
            if len(content) != 1:
                raise ValueError("a screenshot turn holds only the screenshot")
            _image_part(content[0])
        plain = [prompt[0], {"role": "user", "content": text["text"]}]
        plain += [message for message in prompt[2:] if message["role"] != "user"]
        _text_shape()({"prompt": plain, "tools": row["tools"]})
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ValueError(f"not trainer chat format: {exc!r}") from exc
    return row


def trainer_row(messages, tools):
    """The trainer row for one transcript; raises ValueError("not trainer chat format: ...").

    {"prompt", "tools"} in the exact shape train/sft/admit_scale.text_shape admits. A transcript
    with screenshot parts (ScreenCheck) keeps them as image_url data-URI parts, which
    hf_client.adapt_messages turns into the processor's image parts as the sampling client does;
    its trailing screenshot turn, which has no target, is dropped.
    """
    if any(isinstance(m, dict) and isinstance(m.get("content"), list) for m in messages):
        return _screen_row(messages, tools)
    row = json.loads(encoded({"prompt": messages, "tools": tools}))
    try:
        _text_shape()(row)
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ValueError(f"not trainer chat format: {exc!r}") from exc
    return row


def _write_jsonl(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="\n") as stream:
        stream.writelines(encoded(row) + "\n" for row in rows)
    return file_sha256(path)


def _mean(values):
    values = list(values)
    return statistics.fmean(values) if values else None


def build_dataset(heuristics, records, keep_per_cell=1, dedupe_cap=2):
    """Filter every stored episode, build rows for the kept ones and select the best per cell.

    Annotates each record with `kept` and `reasons`. Returns (selected, rejections).
    """
    rejections, candidates = Counter(), []
    for record in records:
        kept, reasons = keep_decision(record, heuristics[record["cell_id"]])
        record["kept"], record["reasons"] = kept, reasons
        if not kept:
            rejections.update(reasons)
            continue
        try:
            row = trainer_row(record["messages"], record["tools"])
        except ValueError:
            record["kept"], record["reasons"] = False, ["row_shape"]
            rejections["row_shape"] += 1
            continue
        candidates.append(
            {
                "cell_id": record["cell_id"],
                "score": record["score"],
                "turns": record["turns"],
                "row": row,
                "row_sha256": row_sha256(row),
                "signature": signature(record["messages"]),
                "record": record,
            }
        )
    return select_best(candidates, keep_per_cell, dedupe_cap), rejections


def meta_row(candidate, heuristic):
    """The trainer row plus provenance: source, score, violations, heuristic score and metrics."""
    record, cell = candidate["record"], candidate["record"]["cell"]
    return {
        **candidate["row"],
        "source": "expert-iter",
        "score": record["score"],
        "violations": record["violations"],
        "heuristic_score": heuristic["score"],
        "heuristic_violations": heuristic["violations"],
        "heuristic_metrics": heuristic["metrics"],
        "metrics": record["metrics"],
        "recovered": record["recovered"],
        "keep_reasons": record["reasons"],
        "suite": cell["suite"],
        "seed": cell["seed"],
        "cell_id": record["cell_id"],
        "kind": cell["kind"],
        "difficulty": cell["difficulty"],
        "sample": record["sample"],
        "split": "train",
        "source_commit": COMMIT,
        "row_sha256": candidate["row_sha256"],
    }


def run_scope(cells):
    """The scope statement every summary carries: README.md's wording, then what this run is."""
    return {
        "simulation": SIMULATION_NOTICE,
        "cstr": CSTR_NOTICE,
        "data": (
            "Simulated training-split cells from the training seed namespace, scored by the "
            "simulator. These are training-cell scores, not evaluation results and not a public "
            "self-test subset; no evaluation or held-out case was run."
        ),
        "cstr_cells": sum(cell.suite in EVAL_ONLY for cell in cells),
        "suites": sorted({cell.suite for cell in cells}),
        "audit": (
            "The CSTR sentence above is the repository's statement about its audited training "
            "datasets. The dataset audit (train/sft/audit_scale.py) has not been run on this "
            "output: sample.py refuses CSTR cells but does not audit the rows it emits."
        ),
    }


def summarize(cells, heuristics, records, selected, rejections, meta, attestation, files):
    per_suite = {}
    for suite in sorted({c.suite for c in cells}):
        suite_cells = [c for c in cells if c.suite == suite]
        episodes = [r for r in records if r["cell"]["suite"] == suite]
        kept = [r for r in episodes if r.get("kept")]
        rows = [s for s in selected if s["record"]["cell"]["suite"] == suite]
        base = [heuristics[c.id]["score"] for c in suite_cells]
        per_suite[suite] = {
            "cells": len(suite_cells),
            "episodes": len(episodes),
            "kept_episodes": len(kept),
            "keep_rate": len(kept) / len(episodes) if episodes else None,
            "selected_rows": len(rows),
            "cells_with_row": len({s["cell_id"] for s in rows}),
            "cell_yield": len({s["cell_id"] for s in rows}) / len(suite_cells),
            "submitted_rate": _mean(float(r["submitted"]) for r in episodes),
            "violation_episodes": sum(r["violations"] > 0 for r in episodes),
            "model_score_mean": _mean(r["score"] for r in episodes),
            "heuristic_score_mean": _mean(base),
            "episodes_beating_heuristic": sum(
                r["violations"] == 0 and r["score"] > heuristics[r["cell_id"]]["score"]
                for r in episodes
            ),
            "episodes_recovered": sum(bool(r["recovered"]) for r in episodes),
            "heuristic_violation_cells": sum(
                heuristics[c.id]["violations"] > 0 for c in suite_cells
            ),
        }
    wall = meta.get("wall_seconds")
    count = len(records)
    gpus = len((meta.get("model") or {}).get("gpus") or [])
    per_hour = count / wall * 3600 if wall else None
    return {
        "schema": "labos.expert_iter.summary.v1",
        "source": "expert-iter",
        "scope": run_scope(cells),
        "simulator_commit": COMMIT,
        "halo_available": True,
        "cells": len(cells),
        "cells_sha256": cells_sha256(cells),
        "episodes": count,
        "kept_episodes": sum(bool(r.get("kept")) for r in records),
        "selected_rows": len(selected),
        "rejections": dict(sorted(rejections.items())),
        "ended": dict(sorted(Counter(r["ended"] for r in records).items())),
        "format_errors": dict(
            sorted(Counter(r["format_error"] for r in records if r["format_error"]).items())
        ),
        "per_suite": per_suite,
        "throughput": {
            "wall_seconds": wall,
            "episodes_per_hour": per_hour,
            "gpus": gpus,
            "episodes_per_hour_per_gpu": per_hour / gpus if per_hour and gpus else None,
            "generated_tokens": sum(r["generated_tokens"] for r in records),
            "turns": sum(r["turns"] for r in records),
            "note": "wall_seconds is measured around run_episodes (generation + simulator) only",
        },
        "model": meta.get("model"),
        "checkpoint": meta.get("checkpoint"),
        "sampling": meta.get("sampling"),
        "attestation": attestation,
        "files": files,
    }


# --------------------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------------------


def _read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _load_plan(path):
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(plan, dict) or plan.get("schema") != PLAN_SCHEMA or plan["commit"] != COMMIT:
        raise HoldoutError("not a plan produced by sample.py plan for the pinned commit")
    cells = [Cell.from_dict(item) for item in plan["cells"]]
    check_cells(cells)
    if plan["cells_sha256"] != cells_sha256(cells):
        raise HoldoutError("plan cells do not match their recorded hash")
    return plan, cells


def cmd_plan(args):
    suites = list(dict.fromkeys(args.suites))
    seed_start = args.seed_start
    cells = []
    for index, suite in enumerate(suites):
        check_cell(suite, SEED_START)  # refuses cstr and friends before any work
        for i in range(args.cells_per_suite):
            kind = "fit" if suite in VISUAL else args.kinds[i % len(args.kinds)]
            cells.append(make_cell(suite, seed_start + index * args.cells_per_suite + i, kind))
    attestation, local, evaluation = _manifest_check(cells, args.holdout_dir)
    local["diagnostics"] = local_diagnostics(cells, evaluation)
    plan = {
        "schema": PLAN_SCHEMA,
        "commit": COMMIT,
        "cells": [c.as_dict() for c in cells],
        "cells_sha256": cells_sha256(cells),
        "attestation": attestation,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    local_path = args.out.with_suffix(".local.json")
    local_path.write_text(json.dumps(local, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if "error" in local["diagnostics"]:
        print(
            f"WARNING: overlap diagnostics unavailable ({local['diagnostics']['error']}); "
            "the identity gate is unaffected",
            file=sys.stderr,
        )
    print(
        f"planned {len(cells)} cells; holdout identity gate passed, counts {attestation['counts']}; "
        f"wrote {args.out} (exportable) and {local_path} (sealed-derived: never copy it off this "
        "machine)"
    )
    return 0


def _finalize(args, cells, attestation):
    out = args.out
    heuristics = {item["cell_id"]: item for item in _read_jsonl(out / "heuristics.jsonl")}
    records = _read_jsonl(out / "episodes.jsonl")
    planned = {cell.id: cell.as_dict() for cell in cells}
    for record in records:
        cell = Cell.from_dict(record["cell"])  # stored episodes pass the structural gate again
        if record["cell_id"] != cell.id or planned.get(cell.id) != cell.as_dict():
            raise HoldoutError("stored episode is not for a planned cell")
    selected, rejections = build_dataset(heuristics, records, args.keep_per_cell, args.dedupe_cap)
    meta_path = out / "run_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    rows = [meta_row(c, heuristics[c["cell_id"]]) for c in selected]
    files = {
        "rows.jsonl": _write_jsonl(out / "rows.jsonl", rows),
        "train.jsonl": _write_jsonl(out / "train.jsonl", [c["row"] for c in selected]),
    }
    summary = summarize(cells, heuristics, records, selected, rejections, meta, attestation, files)
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: summary[k] for k in ("episodes", "kept_episodes", "selected_rows")}))
    for suite, stats in summary["per_suite"].items():
        print(f"{suite}: keep_rate={stats['keep_rate']} rows={stats['selected_rows']}")
    return 0


def resolve_checkpoint(args, out):
    """(model, revision, expected tree sha256, provenance) for the one requested checkpoint source."""
    exporter = _merge_export()
    if args.adapter is not None:
        receipt, merged = merge_adapter(
            args.adapter,
            args.merge_dir or out / "merge",
            adapter_sha256=args.adapter_sha256,
            base_dir=args.base_dir,
            halo_root=args.halo_source,
        )
        return str(merged), None, receipt["merged_tree_sha256"], {"kind": "adapter", **receipt}
    if args.base:
        provenance = {
            "kind": "base",
            "base_model": exporter.BASE,
            "base_revision": exporter.REVISION,
        }
        if args.base_dir is not None:
            provenance.update(base_source="caller_directory", revision_verified=False)
            return str(args.base_dir), None, args.expected_sha256, provenance
        provenance.update(base_source="pinned_download", revision_verified=True)
        return exporter.BASE, exporter.REVISION, args.expected_sha256, provenance
    provenance = {"kind": "checkpoint", "model": args.model, "revision": args.revision}
    return args.model, args.revision, args.expected_sha256, provenance


def cmd_run(args):
    plan, cells = _load_plan(args.plan)
    attestation = enforce_gate(cells, plan.get("attestation"), args.holdout_dir)
    require_halo()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.plan.resolve() != (out / "plan.json").resolve():
        shutil.copyfile(args.plan, out / "plan.json")
    stored = out / "episodes.jsonl"
    finished = Counter()
    if stored.exists():
        if not args.resume:
            raise SystemExit(f"{stored} exists; pass --resume to continue or choose a new --out")
        finished.update(record["cell_id"] for record in _read_jsonl(stored))
    todo = [c for c in cells if finished[c.id] < args.samples]
    if any(0 < finished[c.id] < args.samples for c in cells):
        raise SystemExit("a cell has a partial episode set; delete its lines before resuming")
    started = time.monotonic()
    heuristics = [run_heuristic(cell) for cell in cells]
    print(f"heuristic baselines: {len(heuristics)} cells in {time.monotonic() - started:.1f}s")
    _write_jsonl(out / "heuristics.jsonl", heuristics)
    meta_path = out / "run_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    if todo:
        model, revision, expected, checkpoint = resolve_checkpoint(args, out)
        sampler = Sampler(
            model,
            revision=revision,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            max_new_tokens=args.max_new_tokens,
            max_context=args.max_context,
            batch_size=args.batch_size,
            seed=args.seed,
            expected_sha256=expected,
        )
        meta["model"], meta["sampling"] = sampler.identity, sampler.sampling()
        meta["checkpoint"] = checkpoint
        for start in range(0, len(todo), args.cell_chunk):
            chunk = todo[start : start + args.cell_chunk]
            began = time.monotonic()
            records = run_episodes(
                chunk,
                sampler,
                samples=args.samples,
                max_turns=args.max_turns,
                strip_content=args.strip_content,
                progress=lambda turn, live: print(f"  turn {turn}: {live} live", file=sys.stderr),
            )
            meta["wall_seconds"] = meta.get("wall_seconds", 0.0) + time.monotonic() - began
            with stored.open("a", encoding="utf-8", newline="\n") as stream:
                for record in records:
                    stream.write(encoded(record) + "\n")
            meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
            print(f"sampled cells {start + 1}-{start + len(chunk)} of {len(todo)}")
    return _finalize(args, cells, attestation)


def cmd_select(args):
    plan, cells = _load_plan(args.plan or args.out / "plan.json")
    # Stored episodes are re-filtered without a simulator, but only for attested, planned cells.
    attestation = plan.get("attestation")
    verify_attestation(attestation, cells)
    return _finalize(args, cells, attestation)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan", help="build training cells and run the holdout manifest gate")
    plan.add_argument("--out", type=Path, required=True)
    plan.add_argument(
        "--suites",
        nargs="+",
        default=["potentiostat", "ppms"],
        help="training suites; screencheck is the multimodal GUI suite",
    )
    plan.add_argument("--cells-per-suite", type=int, default=10)
    plan.add_argument(
        "--kinds",
        nargs="+",
        choices=KINDS,
        default=list(KINDS),
        help="cell kinds cycled over the text suites; screencheck cells are always fit",
    )
    plan.add_argument("--seed-start", type=int, default=DEFAULT_SEED_START)
    plan.add_argument("--holdout-dir", type=Path)
    run = sub.add_parser("run", help="sample, score, filter, select and write rows")
    run.add_argument("--plan", type=Path, required=True)
    source = run.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", help="merged bf16 checkpoint dir, or Hub ID + --revision")
    source.add_argument("--adapter", type=Path, help="Halo LoRA adapter dir: verify, then merge")
    source.add_argument("--base", action="store_true", help="the pinned base model, no adapter")
    run.add_argument("--revision", help="full 40-hex commit for a Hub --model")
    run.add_argument("--base-dir", type=Path, help="local base snapshot for --base or --adapter")
    run.add_argument("--adapter-sha256", help="independent SHA-256 of adapter_model.safetensors")
    run.add_argument("--halo-source", type=Path, help="staged Halo source root (HALO_SOURCE_ROOT)")
    run.add_argument("--merge-dir", type=Path, help="merge work dir (default <out>/merge)")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--samples", type=int, default=4)
    run.add_argument("--temperature", type=float, default=0.8)
    run.add_argument("--top-p", type=float, default=0.95)
    run.add_argument("--top-k", type=int, default=0)
    run.add_argument("--max-new-tokens", type=int, default=1024)
    run.add_argument("--max-context", type=int, default=36_864)
    run.add_argument("--max-turns", type=int, default=128)
    run.add_argument("--batch-size", type=int, default=4)
    run.add_argument("--cell-chunk", type=int, default=8)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--expected-sha256")
    run.add_argument("--strip-content", action="store_true")
    run.add_argument("--resume", action="store_true")
    run.add_argument("--holdout-dir", type=Path)
    select = sub.add_parser("select", help="re-filter stored episodes on CPU")
    select.add_argument("--out", type=Path, required=True)
    select.add_argument("--plan", type=Path)
    for command in (run, select):
        command.add_argument("--keep-per-cell", type=int, default=1)
        command.add_argument("--dedupe-cap", type=int, default=2)
    args = parser.parse_args(argv)
    if args.command == "run":
        if args.adapter is None and (args.adapter_sha256 or args.halo_source or args.merge_dir):
            parser.error("--adapter-sha256, --halo-source and --merge-dir require --adapter")
        if args.adapter is not None and args.expected_sha256:
            parser.error("--expected-sha256 does not apply to --adapter (receipt pins the tree)")
        if args.model is not None and args.base_dir is not None:
            parser.error("--base-dir requires --base or --adapter")
        if args.revision and args.model is None:
            parser.error("--revision requires --model")
    return args


def main(argv=None):
    args = parse_args(argv)
    handler: Callable[[Any], int] = {"plan": cmd_plan, "run": cmd_run, "select": cmd_select}[
        args.command
    ]
    try:
        return handler(args)
    except (HoldoutError, HaloUnavailable, ModelError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
