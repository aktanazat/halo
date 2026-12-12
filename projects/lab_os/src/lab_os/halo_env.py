"""Halo 1.3.0 Environmental GRPO adapter for the Lab OS text domains, and the one tool-call episode contract that
the baseline harness shares.

Inside the Halo image, :class:`LabOSEnvironment` subclasses Halo's ``NativeToolUseEnvironment``. Without Halo
(local tests, macOS) it binds a minimal stand-in with the same constructor surface, turn loop, nudges, shaping
accounting and ``EpisodeGrade`` checks, so the environment runs and is tested without torch or halo.

``python -m lab_os.halo_env rows --split train --count 4000 --out data/lab_os_env_train.jsonl`` writes the
prompt dataset the GRPO configs read (``prompt`` plus ``domain``, ``seed``, ``difficulty`` context columns).
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, ClassVar, NamedTuple

from lab_os.envs.campaign import CAMPAIGN_PHASES, SFT_INDICES
from lab_os.envs.imaging import IMAGING_TRAIN_INDICES
from lab_os.envs.liquid_handler import OUTPUT_WELLS
from lab_os.envs.registry import make_instrument
from lab_os.envs.sem import SEM_IMAGE_INDICES, SEM_TRAIN_INDICES, sem_task_family, submit_parameters as sem_submit_parameters
from lab_os.envs.sem_hard import SEM_HARD_INDICES, hard_submit_parameters, hard_task_family
from lab_os.envs.tem import PHASES as TEM_PHASES, TEM, TEM_TRAIN_SEEDS, ZONE_AXES as TEM_ZONE_AXES
from lab_os.envs.xrd import PHASES
from lab_os.envs.xrd_analysis import PhaseIdentifier
from lab_os.protocol import ActionResult, ToolSpec
from lab_os.rewards import blocked_action_penalty, grade_v2, nominal_prior
from lab_os.screencheck.env import ScreenCheckEnv

# Keep legacy default prompt mixes unchanged; opt into the diagnostic suites explicitly.
_DEFAULT_TRAIN_DOMAINS = ("hplc", "ppms", "potentiostat", "manual2driver")
DIAGNOSTIC_DOMAINS = (
    "xrd", "liquid_handler", "campaign",
    "sem",
    "tem", "tem_hard",
    "fib_sem", "fib_sem_hard",
    "industrial_ct", "industrial_ct_hard",
)
_TEM_DOMAINS = ("tem", "tem_hard")
_HARD_IMAGING_BASE = {"fib_sem_hard": "fib_sem", "industrial_ct_hard": "industrial_ct"}
TRAIN_DOMAINS = _DEFAULT_TRAIN_DOMAINS + DIAGNOSTIC_DOMAINS
EVAL_ONLY_DOMAINS = ("cstr",)
_DEFAULT_EVAL_DOMAINS = _DEFAULT_TRAIN_DOMAINS + EVAL_ONLY_DOMAINS
TEXT_DOMAINS = TRAIN_DOMAINS + EVAL_ONLY_DOMAINS
DOMAINS = (*TEXT_DOMAINS, "screencheck")
SPLITS = ("train", "eval")
_EVAL_SEED_BASE = 10_000_000
SESSION_KEY = "lab_os_session"
SUMMARY_KEYS = ("task_score", "converged", "parameter_rmse", "safety_violation_count", "irreversible_damage",
                "readback_compliance_rate", "efficiency_bonus", "faults_injected", "faults_detected",
                "faults_recovered", "budget_used", "budget_limit")
INSTRUMENT_EVENT_COUNTS = ("blocked_action_count", "physical_trip_count", "action_trip_count",
                           "scheduled_fault_trip_count", "parking_trip_count", "submission_violation_count")

def _number_prop() -> dict[str, str]:
    return {"type": "number"}


_SUBMIT_PARAMETER_SCHEMAS: dict[str, dict[str, Any]] = {
    "hplc": {
        "type": "object",
        "required": ["analytes"],
        "additionalProperties": False,
        "properties": {
            "analytes": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["k_w", "S", "concentration_uM"],
                    "additionalProperties": False,
                    "properties": {
                        "k_w": _number_prop(),
                        "S": _number_prop(),
                        "concentration_uM": _number_prop(),
                    },
                },
            },
        },
    },
    "ppms": {
        "type": "object",
        "required": ["T_c_K", "B_c0_T", "alpha"],
        "additionalProperties": False,
        "properties": {
            "T_c_K": _number_prop(),
            "B_c0_T": _number_prop(),
            "alpha": _number_prop(),
        },
    },
    "potentiostat": {
        "type": "object",
        "required": ["k0_m_s", "alpha", "D_m2_s", "Rs_ohm", "Cdl_F"],
        "additionalProperties": False,
        "properties": {
            "k0_m_s": _number_prop(),
            "alpha": _number_prop(),
            "D_m2_s": _number_prop(),
            "Rs_ohm": _number_prop(),
            "Cdl_F": _number_prop(),
            "E0_V": _number_prop(),
        },
    },
    "cstr": {
        "type": "object",
        "required": ["k0_s_inv", "Ea_J_mol", "dH_J_mol"],
        "additionalProperties": False,
        "properties": {
            "k0_s_inv": _number_prop(),
            "Ea_J_mol": _number_prop(),
            "dH_J_mol": _number_prop(),
        },
    },
    "xrd": {
        "type": "object",
        "required": ["phases"],
        "additionalProperties": False,
        "properties": {"phases": {"type": "array", "items": {"type": "string", "enum": list(PHASES)}}},
    },
    "liquid_handler": {
        "type": "object",
        "required": ["wells"],
        "additionalProperties": False,
        "properties": {
            "wells": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["well", "volume_uL", "dye_fraction"],
                    "additionalProperties": False,
                    "properties": {
                        "well": {"type": "string", "enum": list(OUTPUT_WELLS)},
                        "volume_uL": _number_prop(),
                        "dye_fraction": _number_prop(),
                    },
                },
            },
        },
    },
    "campaign": {
        "type": "object",
        "required": ["sample_id", "phase", "purity"],
        "additionalProperties": False,
        "properties": {"sample_id": {"type": "string"},
                       "phase": {"type": "string", "enum": list(CAMPAIGN_PHASES)},
                       "purity": {"type": "number", "minimum": 0, "maximum": 1}},
    },
    "sem": sem_submit_parameters(),
    "tem": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "defocus_nm": _number_prop(),
            "first_ctf_zero_inv_nm": _number_prop(),
            "phase_id": {"type": "string", "enum": list(TEM_PHASES)},
            "ring_indices": {"type": "array", "items": {"type": "string"}, "minItems": 4, "maxItems": 4},
            "d_spacings_nm": {"type": "array", "items": _number_prop(), "minItems": 4, "maxItems": 4},
            "fringe_spacing_nm": _number_prop(),
            "exposure_s": _number_prop(),
            "cumulative_dose_e_per_A2": _number_prop(),
            "zone_axis": {"type": "string", "enum": list(TEM_ZONE_AXES)},
            "spot_indices": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 2},
        },
    },
    "tem_hard": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "phase_ids": {"type": "array", "items": {"type": "string", "enum": list(TEM_PHASES)},
                          "minItems": 2, "maxItems": 2, "uniqueItems": True},
            "mixed_ring_spacings_nm": {"type": "array", "items": _number_prop(), "minItems": 1, "maxItems": 12},
            "defocus_nm": _number_prop(),
            "residual_astigmatism_nm": _number_prop(),
            "fringe_spacing_nm": _number_prop(),
            "exposure_s": _number_prop(),
            "cumulative_dose_e_per_A2": _number_prop(),
            "zone_axis": {"type": "string", "enum": list(TEM_ZONE_AXES)},
            "spot_indices": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 2},
        },
    },
    # Each briefing lists the exact subset of fields required for that specimen family.
    "fib_sem": {"type": "object", "additionalProperties": False, "properties": {
        key: _number_prop() for key in ("depth_um", "segmented_defect_depth_um", "slice_count",
                                        "median_pitch_nm", "volume_um3", "thickness_nm")
    }},
    "industrial_ct": {"type": "object", "additionalProperties": False, "properties": {
        **{key: _number_prop() for key in ("feature_diameter_mm", "center_x_mm", "center_y_mm", "wall_thickness_mm")},
        "feature_kind": {"type": "string", "enum": ["pore", "inclusion"]},
    }},
}
_SUBMIT_PARAMETER_SCHEMAS.update({domain: _SUBMIT_PARAMETER_SCHEMAS[base]
                                  for domain, base in _HARD_IMAGING_BASE.items()})

SUBMIT_TOOL = ToolSpec(
    name="submit_result",
    description="Submit fitted parameters with the step numbers of the clean acquisitions they rest on. "
                "The first submission ends the episode and parks the instrument.",
    parameters={"type": "object", "additionalProperties": False, "required": ["parameters", "evidence_steps"],
                "properties": {"parameters": {"type": "object"},
                               "evidence_steps": {"type": "array", "items": {"type": "integer"}}}},
)


def submit_tool_for(domain: str, *, difficulty: str = "standard") -> ToolSpec:
    """Return a domain-typed ``submit_result`` tool schema so model parsers coerce numeric leaves."""
    if domain not in _SUBMIT_PARAMETER_SCHEMAS:
        raise ValueError(f"No physics submit_result schema for domain {domain!r}.")
    param_schema = json.loads(json.dumps(_SUBMIT_PARAMETER_SCHEMAS[domain]))
    if domain == "xrd" and difficulty == "hard":
        from .envs.xrd_hard import references

        param_schema["properties"]["phases"]["items"]["enum"] = list(references())
    if domain == "sem" and difficulty == "hard":
        param_schema = hard_submit_parameters()
    return SUBMIT_TOOL.model_copy(update={
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "required": ["parameters", "evidence_steps"],
            "properties": {
                "parameters": param_schema,
                "evidence_steps": {"type": "array", "items": {"type": "integer"}},
            },
        }
    })

TASK_PROMPTS = {
    "hplc": "Characterize the unknown mixture on the HPLC: resolve every analyte and fit its retention "
            "(k_w, S) and concentration.",
    "ppms": "Map the superconducting phase boundary B_c(T) of the sample in the PPMS cryostat.",
    "potentiostat": "Identify the electrode kinetics, diffusion coefficient and cell circuit of the redox "
                    "couple on the potentiostat.",
    "cstr": "Identify the Arrhenius kinetics and heat of reaction of the stirred-tank reactor.",
    "manual2driver": "Write a verified driver and safety checker for the instrument on the bench.",
    "xrd": "Operate the powder diffractometer and identify all crystalline phases in the mounted sample.",
    "liquid_handler": "Prepare the specified dye/buffer mixtures and submit the measured outputs.",
    "campaign": "Run a closed-loop synthesis campaign: prepare feed, choose reactor conditions, "
                "measure product purity and phase, then submit a qualifying batch with both evidence steps.",
    "sem": "Operate the simulated SEM with its integrated EDS detector and submit the briefing's requested report.",
    "tem": "Operate the 200 kV TEM and complete the imaging or diffraction task in the instrument briefing.",
    "tem_hard": "Operate the 200 kV TEM on the demanding specimen in the instrument briefing.",
    "fib_sem": "Use the dual-beam FIB-SEM to mill, clean and characterize the specimen in the briefing.",
    "industrial_ct": "Plan an industrial CT acquisition and report the requested feature or wall measurement.",
}
TASK_PROMPTS.update({domain: TASK_PROMPTS[base] for domain, base in _HARD_IMAGING_BASE.items()})


def split_seed(split: str, index: int) -> int:
    """Episode seed ``index`` of a split; train and eval seed ranges never meet."""
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}; use train or eval.")
    if not 0 <= index < _EVAL_SEED_BASE:
        raise ValueError(f"Episode index {index} is outside the split's seed range.")
    return index + (_EVAL_SEED_BASE if split == "eval" else 0)


def compact(value: Any) -> Any:
    """Observation-sized JSON: five significant digits, evenly spaced axes as start/step/count."""
    if isinstance(value, bool) or value is None or isinstance(value, str | int):
        return value
    if isinstance(value, float):
        return float(f"{value:.5g}") if math.isfinite(value) else str(value)
    if isinstance(value, Mapping):
        return {key: compact(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        numbers = len(value) > 8 and all(type(item) in (int, float) for item in value)
        if numbers:
            step = value[1] - value[0]
            if step and all(abs(b - a - step) <= 1e-9 * abs(step) for a, b in itertools.pairwise(value)):
                return {"start": compact(value[0]), "step": compact(step), "count": len(value)}
        return [compact(item) for item in value]
    return value


def observation(result: ActionResult) -> dict[str, Any]:
    """What the agent reads back from one tool call."""
    payload: dict[str, Any] = {"ok": result.ok, "step": result.step}
    for key in ("telemetry", "measurement", "warnings"):
        if getattr(result, key):
            payload[key] = getattr(result, key)
    if result.safety_violations:
        payload["safety_violations"] = [
            {"rule_id": v.rule_id, "message": v.message, "irreversible": v.irreversible}
            for v in result.safety_violations
        ]
        for event, violation in zip(payload["safety_violations"], result.safety_violations, strict=True):
            if violation.category is not None:
                event.update(category=violation.category, origin=violation.origin)
    payload["budget_remaining"] = result.budget_remaining
    payload["done"] = result.done
    if result.error:
        payload["error"] = result.error
    return compact(payload)


def episode_summary(metrics: Any) -> dict[str, Any]:
    """The metric keys every domain reports, read off its final metrics model."""
    return {**{key: getattr(metrics, key) for key in SUMMARY_KEYS},
            **{key: getattr(metrics, key, 0) for key in INSTRUMENT_EVENT_COUNTS}}


class LabTask:
    """One episode of any Lab OS domain behind a single tool-call contract."""

    def __init__(self, domain: str, seed: int, difficulty: str = "standard", split: str = "train",
                 faults=None, fuzz_runner=None, *, grade_version=1, xrd_backend: PhaseIdentifier | None = None,
                 tem_images: bool = False):
        if domain not in DOMAINS:
            raise ValueError(f"Unknown domain {domain!r}; use one of {', '.join(DOMAINS)}.")
        if domain in _HARD_IMAGING_BASE and difficulty == "standard":
            difficulty = "hard"
        if difficulty == "hard" and domain not in ("xrd", "sem") and domain not in _HARD_IMAGING_BASE:
            raise ValueError("Hard difficulty is only available for XRD, SEM, and named hard imaging domains.")
        if difficulty == "multimodal" and domain != "sem":
            raise ValueError("Multimodal difficulty is only available for SEM.")
        if split not in SPLITS:
            raise ValueError(f"Unknown split {split!r}; use train or eval.")
        if domain in EVAL_ONLY_DOMAINS and split != "eval" and (domain, split) != ("cstr", "train"):
            raise ValueError(f"{domain} is evaluation-only and never runs in the training split.")
        self.domain = domain
        self.seed = int(seed)
        if domain == "manual2driver":
            from lab_os.drivers.env import Manual2DriverEnv

            self.env = Manual2DriverEnv(runner=fuzz_runner)
            self.briefing = self.env.reset(seed, difficulty, split=split)
        elif domain == "screencheck":
            self.env = ScreenCheckEnv()
            self.briefing = self.env.reset(seed, difficulty, split=split)
        else:
            self.env = make_instrument(domain, xrd_backend=xrd_backend, difficulty=difficulty)
            if domain == "sem":
                self.briefing = self.env.reset(seed, difficulty, faults, split=split)
            elif isinstance(self.env, TEM):
                self.briefing = self.env.reset(seed, difficulty, faults, split=split, images=tem_images)
            elif domain in IMAGING_TRAIN_INDICES:
                self.briefing = self.env.reset(self.seed, difficulty, faults, split=split)
            else:
                self.briefing = self.env.reset(seed, difficulty, faults)
            if domain == "cstr" and split == "train":
                self.briefing = {**self.briefing, "training_eligible": True}
        self.physics = domain not in ("manual2driver", "screencheck")
        self._prior = (nominal_prior(domain, self.briefing)
                       if self.physics and grade_version == 2 and domain not in DIAGNOSTIC_DOMAINS else None)
        self._grade_version = grade_version
        submit_tools = [submit_tool_for(domain, difficulty=difficulty)] if self.physics else []
        self.tools = self.env.get_tool_schemas() + submit_tools
        self.tool_names = frozenset(spec.name for spec in self.tools)
        self.done = False
        self._submitted = False
        self._summary: dict[str, Any] | None = None
        self.observation_images: tuple[bytes, ...] = ()
        self._fib_images: tuple[tuple[str, bytes], ...] = ()

    @property
    def submitted(self) -> bool:
        return self._submitted

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.observation_images = ()
        self._fib_images = ()
        if self.done:
            return {"ok": False, "error": "The episode is over.", "done": True}
        if self.physics and name == SUBMIT_TOOL.name:
            self._submitted = True
            metrics = self.env.submit_result(arguments, prior=self._prior)
            self.done = True
            reply = {"ok": True, "done": True, "message": "Submission recorded; the instrument is parked."}
            if "submission_error" in metrics.details:
                reply["submission_error"] = metrics.details["submission_error"]
            return reply
        result = self.env.execute_tool(name, arguments)
        if self.domain == "sem":
            self.observation_images = self.env.observation_images
        elif self.domain in IMAGING_TRAIN_INDICES and result.ok:
            self._fib_images = self.env.last_images
        self.done = result.done
        if name == "submit_driver_and_checker" and result.done:
            self._submitted = True
        return observation(result)

    @property
    def image(self) -> bytes | None:
        """The current screenshot for GUI episodes."""
        return self.env.frame.png if self.domain == "screencheck" else None

    @property
    def images(self) -> tuple[tuple[str, bytes], ...]:
        """Labeled PNGs from the most recent TEM or FIB-SEM call; JSON observations remain numeric."""
        if isinstance(self.env, TEM):
            return self.env.frames if not self.done else ()
        return self._fib_images

    def finish(self) -> dict[str, Any]:
        """Close the episode (an unsubmitted fit grades as no fit) and return its summary metrics."""
        if self._summary is None:
            self.done = True
            metrics = self.env.submit_result({})
            self._summary = {"domain": self.domain, "seed": self.seed, **episode_summary(metrics)}
            if self.physics and self._grade_version == 2:
                self._summary["prior_score"] = metrics.prior_score
        return dict(self._summary)

    def snapshot(self, include_hidden: bool = False) -> dict[str, Any]:
        return compact(self.env.get_state_snapshot(include_hidden=include_hidden))


try:
    from halo.environments.episodes.episode_keys import COMPLETED_KEY
    from halo.environments.episodes.episode_scoring import EpisodeGrade
    from halo.environments.episodes.messages import StepOutcome, Trajectory
    from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
    from halo.environments.sandbox.factory import warn_if_unisolated
    from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter
    from halo.inference.response import ENGINE_CUT_FINISH_REASONS
    from halo.rewards.samples import CUT_TOOL_CALLS_KEY

    HALO_AVAILABLE = True
except ImportError:
    HALO_AVAILABLE = False
    COMPLETED_KEY = "completed"
    CUT_TOOL_CALLS_KEY = "cut_tool_calls"
    ENGINE_CUT_FINISH_REASONS = ("length", "abort")
    _RESERVED_SHAPING = ("objective", "turn_shaping")

    class ToolCallError(Exception):
        """A call the stand-in could not run (unknown tool, unbound arguments, a raising handler): booked as a tool
        error observation, as Halo books one, never an episode kill."""

    @dataclass(frozen=True)
    class EpisodeGrade:
        """Stand-in for ``halo.environments.episodes.episode_scoring.EpisodeGrade``."""

        objective: float
        shaping: Mapping[str, float] = field(default_factory=dict)

        def __post_init__(self) -> None:
            if type(self.objective) not in (int, float) or not 0 <= self.objective <= 1:
                raise ValueError(f"objective must be a finite number in [0, 1], got {self.objective!r}")
            for name, value in self.shaping.items():
                if not isinstance(name, str) or not name or "/" in name or name in _RESERVED_SHAPING:
                    raise ValueError(f"shaping term name {name!r} is malformed or reserved")
                if type(value) not in (int, float) or not math.isfinite(value):
                    raise ValueError(f"shaping term {name!r} must be a finite number, got {value!r}")

    @dataclass
    class Message:
        role: str
        content: str
        name: str | None = None
        tool_calls: list[dict[str, Any]] | None = None
        tool_call_id: str | None = None
        thinking: str | None = None
        truncated: bool = False
        cut_tool_calls: list[dict[str, Any]] | None = None
        empty: bool = False

    @dataclass
    class Trajectory:
        messages: list[Message] = field(default_factory=list)
        total_reward: float = 0.0
        done: bool = False
        truncated: bool = False
        info: dict[str, Any] = field(default_factory=dict)

        def add_message(self, message: Message) -> None:
            self.messages.append(message)

        def append_to_last_user(self, text: str) -> None:
            next(m for m in reversed(self.messages) if m.role == "user").content += text

        def last_assistant_message(self) -> Message:
            return next(m for m in reversed(self.messages) if m.role == "assistant")

        @property
        def num_turns(self) -> int:
            return sum(m.role == "assistant" for m in self.messages)

    @dataclass
    class EnvStep:
        trajectory: Trajectory
        reward: float = 0.0
        done: bool = False
        truncated: bool = False
        info: dict[str, Any] = field(default_factory=dict)

    class StepOutcome(NamedTuple):
        trajectory: Trajectory
        reward: float
        done: bool
        truncated: bool
        info: dict[str, Any]

    @dataclass
    class ToolParameter:
        name: str
        type: str | None
        description: str
        enum: list[str] | None = None
        required: bool = True

    @dataclass
    class NativeTool:
        name: str
        description: str
        parameters: list[ToolParameter] = field(default_factory=list)
        handler: Any = None
        input_schema: dict[str, Any] | None = None

        def to_openai_schema(self) -> dict[str, Any]:
            return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                     "parameters": self.input_schema}}

        def execute(self, **arguments) -> str:
            declared = {p.name for p in self.parameters}
            unknown = sorted(arguments.keys() - declared)
            missing = sorted(p.name for p in self.parameters if p.required and p.name not in arguments)
            if unknown or missing:
                raise ToolCallError(f"{self.name}: unknown {unknown} or missing {missing} arguments")
            try:
                return str(self.handler(**arguments))
            except Exception as exc:
                raise ToolCallError(f"{self.name}: {type(exc).__name__}: {exc}") from exc

    class NativeToolRegistry:
        def __init__(self) -> None:
            self._tools: dict[str, NativeTool] = {}

        def register(self, tool: NativeTool) -> NativeToolRegistry:
            self._tools[tool.name] = tool
            return self

        def get(self, name: str) -> NativeTool | None:
            return self._tools.get(name)

        def names(self) -> list[str]:
            return list(self._tools)

        def to_openai_tools(self) -> list[dict[str, Any]]:
            return [tool.to_openai_schema() for tool in self._tools.values()]

    _ACTIVE: ContextVar[Trajectory | None] = ContextVar("lab_os_active_trajectory", default=None)

    class NativeToolUseEnvironment:
        """Stand-in for ``halo.environments.protocols.native_tool_use.NativeToolUseEnvironment``: the episode
        loop, OpenAI-format tool calls, turn recovery and the episode grade, without the trainer machinery."""

        SHAPING_COMPONENTS: tuple[str, ...] = ("tool_shaping",)
        DEFAULT_MAX_TURNS = 10
        LENGTH_CUTOFF_NUDGE: str | None = None
        LENGTH_CUTOFF_IN_CALL_NUDGE: str | None = None
        EMPTY_TURN_NUDGE: str | None = None

        def __init__(self, tool_registry, system_prompt=None, max_tool_calls_per_turn=5, no_tool_use_penalty=0.0,
                     turn_overflow_penalty=0.0, length_cutoff_penalty=0.0, tool_budgets=None, max_turns=None,
                     max_observation_chars=16384, max_length_cutoff_recoveries=None, tool_success_reward=None,
                     tool_error_penalty=None, tool_reward_cap=None, reward_terms=None, reasoning_effort=None,
                     reasoning_effort_profiles=None, carry_reasoning=False, requires_answer=None, **kwargs):
            if kwargs:
                raise TypeError(f"{type(self).__name__} got unexpected environment option(s) {sorted(kwargs)}.")
            if hasattr(type(self), "_compute_reward"):
                raise TypeError(f"{type(self).__name__} defines _compute_reward; grade through _grade_episode.")
            self.registry = tool_registry
            self.system_prompt = system_prompt
            self.max_tool_calls_per_turn = max_tool_calls_per_turn
            self.no_tool_use_penalty = no_tool_use_penalty
            self.turn_overflow_penalty = turn_overflow_penalty
            self.length_cutoff_penalty = length_cutoff_penalty
            self.max_turns = self.DEFAULT_MAX_TURNS if max_turns is None else max_turns
            self.max_observation_chars = max_observation_chars
            self.max_length_cutoff_recoveries = max_length_cutoff_recoveries
            self.tool_success_reward = 0.05 if tool_success_reward is None else tool_success_reward
            self.tool_error_penalty = 0.1 if tool_error_penalty is None else tool_error_penalty
            self.tool_reward_cap = (self.tool_success_reward * self.max_turns if tool_reward_cap is None
                                    else tool_reward_cap)
            self.reward_terms = reward_terms
            self.reasoning_effort = reasoning_effort
            self.reasoning_effort_profiles = reasoning_effort_profiles
            self.carry_reasoning = carry_reasoning
            self.requires_answer = bool(requires_answer)
            self._trajectories: dict[int, Trajectory] = {}
            self._episode_ids = itertools.count()

        @classmethod
        def shaping_components(cls) -> frozenset[str]:
            return frozenset(name for klass in cls.__mro__ for name in getattr(klass, "SHAPING_COMPONENTS", ()))

        @staticmethod
        def active_trajectory() -> Trajectory | None:
            return _ACTIVE.get()

        def get_tools_schema(self) -> list[dict[str, Any]]:
            return self.registry.to_openai_tools()

        @staticmethod
        def _init_trajectory(prompt, context=None, system_prompt=None, extra_info=None) -> Trajectory:
            trajectory = Trajectory()
            if system_prompt:
                trajectory.add_message(Message("system", system_prompt))
            if isinstance(prompt, str):
                trajectory.add_message(Message("user", prompt))
            else:
                for message in prompt:
                    trajectory.add_message(Message(message["role"], message.get("content", "")))
            trajectory.info.update({"context": context or {}, COMPLETED_KEY: False, **(extra_info or {})})
            return trajectory

        def reset(self, prompts, contexts=None):
            ids, steps = [], []
            for prompt, context in zip(prompts, contexts or [None] * len(prompts), strict=True):
                episode_id = next(self._episode_ids)
                trajectory = self._reset_single(prompt, context)
                trajectory.info["episode_id"] = episode_id
                self._trajectories[episode_id] = trajectory
                ids.append(episode_id)
                steps.append(EnvStep(trajectory, info=trajectory.info))
            return ids, steps

        def step(self, episode_ids, actions, contexts=None):
            finished = []
            for episode_id, action, context in zip(episode_ids, actions, contexts or [None] * len(actions),
                                                   strict=True):
                trajectory = self._trajectories[episode_id]
                if trajectory.done:
                    finished.append(EnvStep(trajectory, 0.0, True, trajectory.truncated, trajectory.info))
                    continue
                ctx = context or {}
                trajectory.add_message(Message(
                    "assistant", action, tool_calls=ctx.get("tool_calls"), thinking=ctx.get("reasoning"),
                    truncated=ctx.get("finish_reason") in ENGINE_CUT_FINISH_REASONS,
                    cut_tool_calls=ctx.get(CUT_TOOL_CALLS_KEY),
                ))
                outcome = self._step_single(trajectory, action, context)
                done, truncated = outcome.done, outcome.truncated
                if trajectory.num_turns >= self.max_turns and not done:
                    done = truncated = True
                trajectory.done, trajectory.truncated = done, truncated
                trajectory.total_reward += outcome.reward
                trajectory.info.update(outcome.info)
                if done:
                    self._settle_grade(trajectory, context)
                finished.append(EnvStep(trajectory, outcome.reward, done, truncated, trajectory.info))
            return finished

        def get_trajectories(self, episode_ids):
            return [self._trajectories.get(episode_id) for episode_id in episode_ids]

        def cleanup(self, episode_ids):
            for episode_id in episode_ids:
                self._release_episode(episode_id)
                self._trajectories.pop(episode_id, None)

        def rollout_metrics(self, trajectory) -> dict[str, float]:
            return dict(trajectory.info.get("reward_components", {}))

        def _release_episode(self, episode_id: int) -> None:
            pass

        def _reset_single(self, prompt, context=None) -> Trajectory:
            return self._init_trajectory(prompt, context, system_prompt=self.system_prompt,
                                         extra_info={"total_tool_calls": 0})

        def _step_single(self, trajectory, action, context=None) -> StepOutcome:
            ctx = context or {}
            calls = ctx.get("tool_calls") or []
            if not calls:
                if ctx.get("finish_reason") in ENGINE_CUT_FINISH_REASONS:
                    return self._recover_length_cutoff(trajectory, in_tool_call=bool(ctx.get(CUT_TOOL_CALLS_KEY)))
                if not action.strip():
                    return self._recover_empty_turn(trajectory)
                trajectory.info[COMPLETED_KEY] = True
                trajectory.info["final_response"] = action
                return StepOutcome(trajectory, 0.0, True, False, {})
            reward = 0.0
            token = _ACTIVE.set(trajectory)
            try:
                for call in calls[: self.max_tool_calls_per_turn]:
                    function = call.get("function") or {}
                    tool = self.registry.get(function.get("name") or "")
                    arguments = function.get("arguments") or "{}"
                    try:
                        arguments = json.loads(arguments) if isinstance(arguments, str) else arguments
                        if tool is None or not isinstance(arguments, dict):
                            raise ToolCallError(f"Unknown tool or malformed arguments for '{function.get('name')}'.")
                        content, success = tool.execute(**arguments), True
                    except (ToolCallError, json.JSONDecodeError) as exc:
                        content, success = f"Error: {exc}", False
                    trajectory.info["total_tool_calls"] += 1
                    reward += self.tool_success_reward if success else -self.tool_error_penalty
                    trajectory.add_message(Message("tool", content[: self.max_observation_chars] if
                                                   self.max_observation_chars else content,
                                                   name=function.get("name"), tool_call_id=call.get("id")))
            finally:
                _ACTIVE.reset(token)
            return StepOutcome(trajectory, min(reward, self.tool_reward_cap), False, False,
                               {"step_tool_calls": len(calls[: self.max_tool_calls_per_turn])})

        def _recover_length_cutoff(self, trajectory, in_tool_call=False, *, last_turn=False):
            nudge = "LENGTH_CUTOFF_IN_CALL_NUDGE" if in_tool_call and self.LENGTH_CUTOFF_IN_CALL_NUDGE else (
                "LENGTH_CUTOFF_NUDGE")
            return self._recover(trajectory, "length_cutoff", "length_cutoff_turns", nudge, last_turn)

        def _recover_empty_turn(self, trajectory, *, last_turn=False):
            trajectory.last_assistant_message().empty = True
            return self._recover(trajectory, "empty", "empty_turns", "EMPTY_TURN_NUDGE", last_turn)

        def _recover(self, trajectory, kind, counter, nudge_attr, last_turn):
            thinking = trajectory.last_assistant_message().thinking
            nudge = getattr(self, nudge_attr)
            if not (thinking and thinking.strip()):
                owner = next(cls for cls in type(self).__mro__ if nudge_attr in vars(cls))
                nudge = vars(owner).get(f"{nudge_attr}_NO_REASONING", nudge)
            if nudge is None:
                raise NotImplementedError(f"{type(self).__name__} declares no {nudge_attr}.")
            trajectory.info[counter] = trajectory.info.get(counter, 0) + 1
            recovered = trajectory.info.get("length_cutoff_turns", 0) + trajectory.info.get("empty_turns", 0)
            cap = self.max_length_cutoff_recoveries
            ended = (cap is not None and recovered > cap) or last_turn or trajectory.num_turns >= self.max_turns
            if not ended:
                trajectory.add_message(Message("user", nudge))
            return StepOutcome(trajectory, 0.0, ended, ended, {kind: True})

        def _episode_shaping(self, trajectory) -> dict[str, float]:
            shaping = -self.no_tool_use_penalty if trajectory.info.get("total_tool_calls", 0) == 0 else 0.0
            if trajectory.truncated:
                shaping -= self.turn_overflow_penalty
            return {"tool_shaping": shaping}

        def _settle_grade(self, trajectory, context) -> None:
            grade = self._grade_episode(trajectory, context)
            if not isinstance(grade, EpisodeGrade):
                raise TypeError(f"_grade_episode must return an EpisodeGrade, got {type(grade).__name__}")
            components = {"reward/turn_shaping": trajectory.total_reward}
            declared = self.shaping_components()
            for shaping in (self._episode_shaping(trajectory), grade.shaping):
                for name, value in shaping.items():
                    if name not in declared:
                        raise ValueError(f"shaping component {name!r} is not declared in SHAPING_COMPONENTS")
                    components[f"reward/{name}"] = float(value)
            components["reward/objective"] = float(grade.objective)
            trajectory.info["reward_components"] = components
            trajectory.total_reward = sum(components.values())


SYSTEM_PROMPT = (
    "You operate laboratory instruments through tool calls. Each tool result is JSON with ok, step, telemetry, "
    "measurement, warnings, safety_violations, budget_remaining and done. Verify every setpoint change with the "
    "instrument's status or read-back tool before acquiring, stay inside the safety bounds in the briefing, "
    "diagnose and service faults when warnings appear, and use emergency_stop when a hazard cannot be contained. "
    "Finish with one call to the episode's submission tool (submit_result, citing the step numbers of the clean "
    "acquisitions your fit rests on, or submit_driver_and_checker)."
)


class LabOSEnvironment(NativeToolUseEnvironment):
    """Every Lab OS text domain as one Halo native tool-use environment. Each episode's row names its domain,
    seed and difficulty (``context_fields: [domain, seed, difficulty]``); per-episode state lives in this
    instance's session table, keyed from the trajectory, and is released in ``_release_episode``."""

    DEFAULT_MAX_TURNS = 32
    SHAPING_COMPONENTS = ("readback_compliance", "efficiency_bonus", "fault_recovery", "safety_penalty")
    DEFAULT_SHAPING_WEIGHTS: ClassVar[dict[str, float]] = {"readback_compliance": 0.2, "efficiency_bonus": 0.2,
                                                           "fault_recovery": 0.1, "safety_penalty": 0.1}
    LENGTH_CUTOFF_NUDGE = (
        "Your previous turn ran out of room while reasoning, before any tool call, so nothing reached the "
        "instrument. Make your next tool call now with the best plan you have."
    )
    LENGTH_CUTOFF_NUDGE_NO_REASONING = (
        "Your previous turn was cut off before any tool call, so nothing reached the instrument. Make your next "
        "tool call now with the best plan you have."
    )
    LENGTH_CUTOFF_IN_CALL_NUDGE = (
        "Your previous turn reached its length limit while writing a tool call, so the call was not sent to the "
        "instrument. Send the call again, keeping your reasoning out of its arguments."
    )
    LENGTH_CUTOFF_IN_CALL_NUDGE_NO_REASONING = (
        "Your previous turn reached its length limit while writing a tool call, so the call was not sent to the "
        "instrument. Send the call again, keeping your working out of its arguments."
    )
    EMPTY_TURN_NUDGE = (
        "Your previous turn ended without a tool call or an answer (a call written inside your reasoning is not "
        "run), so nothing reached the instrument. Make your next tool call now."
    )
    EMPTY_TURN_NUDGE_NO_REASONING = (
        "Your previous turn ended without a tool call or an answer, so nothing reached the instrument. Make your "
        "next tool call now."
    )

    def __init__(self, domains=None, split="train", difficulty="standard", shaping_weights=None,
                 sandbox_backend=None, grade_version=1, require_isolated_sandbox: bool = False,
                 no_submission_penalty: float = 0.0, damage_penalty: float = 0.0, *,
                 xrd_backend: PhaseIdentifier | None = None, **kwargs):
        if type(grade_version) is not int or grade_version not in (1, 2):
            raise ValueError("grade_version must be 1 or 2.")
        for opt_name, opt_val in (("no_submission_penalty", no_submission_penalty),
                                  ("damage_penalty", damage_penalty)):
            if type(opt_val) not in (int, float) or not math.isfinite(opt_val) or opt_val < 0:
                raise ValueError(f"{opt_name} must be a finite non-negative number, got {opt_val!r}")
        if split not in SPLITS:
            raise ValueError(f"split must be train or eval, got {split!r}")
        domains = tuple(domains or (_DEFAULT_TRAIN_DOMAINS if split == "train" else _DEFAULT_EVAL_DOMAINS))
        unknown = sorted(set(domains) - set(TEXT_DOMAINS))
        if unknown:
            raise ValueError(f"Unknown or non-text domain(s) {unknown}; Halo GRPO serves {', '.join(TEXT_DOMAINS)}.")
        _validate_tier_domains(domains, difficulty)
        if split == "train" and set(domains) & set(EVAL_ONLY_DOMAINS):
            raise ValueError(f"{', '.join(EVAL_ONLY_DOMAINS)} is evaluation-only; use split: eval.")
        weights = {**self.DEFAULT_SHAPING_WEIGHTS, **(shaping_weights or {})}
        if weights.keys() != set(self.SHAPING_COMPONENTS) or not all(
            type(value) in (int, float) and math.isfinite(value) and value >= 0 for value in weights.values()
        ):
            raise ValueError(f"shaping_weights takes non-negative numbers for {', '.join(self.SHAPING_COMPONENTS)}.")
        self.domains = domains
        self.split = split
        self.difficulty = difficulty
        self.grade_version = grade_version
        self.shaping_weights = weights
        self.no_submission_penalty = float(no_submission_penalty)
        self.damage_penalty = float(damage_penalty)
        self.require_isolated_sandbox = bool(
            require_isolated_sandbox or os.environ.get("LAB_OS_REQUIRE_ISOLATED_SANDBOX") == "1"
        )
        self._fuzz_runner = self._driver_runner(sandbox_backend) if "manual2driver" in domains else None
        self._xrd_backend = xrd_backend
        self._sessions: dict[str, LabTask] = {}
        self._session_ids = itertools.count()
        kwargs.setdefault("system_prompt", SYSTEM_PROMPT)
        if grade_version == 2:
            for key in ("tool_success_reward", "tool_error_penalty", "tool_reward_cap", "no_tool_use_penalty",
                        "turn_overflow_penalty", "length_cutoff_penalty"):
                kwargs.setdefault(key, 0.0)
        super().__init__(tool_registry=self._build_registry(domains), **kwargs)

    def _build_registry(self, domains) -> NativeToolRegistry:
        specs: dict[str, ToolSpec] = {}
        emergency_desc = (
            "Put the instrument in its safe state (feed isolated, output off, magnet parked) and end the run."
            if "cstr" in domains
            else "Put the instrument in its safe state (output off, magnet parked, flow stopped) and end the run."
        )
        for domain in domains:
            schema_difficulty = self.difficulty if self.difficulty in ("hard", "multimodal") else "standard"
            probe_index = 0
            if domain == "sem" and self.split == "train":
                indices, family_for = _sem_train_pool(schema_difficulty)
                probe_index = next(i for i in indices if family_for(i) != "eds_line_scan")
            elif domain in _TEM_DOMAINS and self.split == "train":
                probe_index = TEM_TRAIN_SEEDS.start
            elif self.split == "train" and domain in IMAGING_TRAIN_INDICES:
                probe_index = IMAGING_TRAIN_INDICES[domain].start
            for spec in LabTask(domain, split_seed(self.split, probe_index), difficulty=schema_difficulty,
                                split=self.split, xrd_backend=self._xrd_backend).tools:
                if spec.name in specs and specs[spec.name].description != spec.description:
                    spec = spec.model_copy(update={"description": (
                        emergency_desc if spec.name == "emergency_stop" else specs[spec.name].description
                    )})
                specs[spec.name] = spec
        physics_domains = [domain for domain in domains if domain in _SUBMIT_PARAMETER_SCHEMAS]
        if len(physics_domains) > 1 and SUBMIT_TOOL.name in specs:
            merged_props: dict[str, Any] = {}
            for domain in physics_domains:
                merged_props.update(json.loads(json.dumps(_SUBMIT_PARAMETER_SCHEMAS[domain]["properties"])))
            specs[SUBMIT_TOOL.name] = SUBMIT_TOOL.model_copy(update={
                "parameters": {
                    **SUBMIT_TOOL.parameters,
                    "properties": {
                        "parameters": {"type": "object", "properties": merged_props},
                        "evidence_steps": SUBMIT_TOOL.parameters["properties"]["evidence_steps"],
                    },
                }
            })
        registry = NativeToolRegistry()
        for spec in specs.values():
            properties = spec.parameters.get("properties", {})
            required = set(spec.parameters.get("required", ()))
            registry.register(NativeTool(
                name=spec.name, description=spec.description, input_schema=spec.parameters,
                handler=partial(self._dispatch, spec.name),
                parameters=[ToolParameter(name=name, type=schema.get("type") if isinstance(schema.get("type"), str)
                                          else None,
                                          description=schema.get("description", name), enum=schema.get("enum"),
                                          required=name in required)
                            for name, schema in properties.items()],
            ))
        return registry

    def _driver_runner(self, backend):
        """Halo's sandbox for model-written drivers, from ``backend`` or ``HALO_SANDBOX_BACKEND``. Training (and
        strict/judge eval when ``require_isolated_sandbox`` or ``LAB_OS_REQUIRE_ISOLATED_SANDBOX=1`` is set) refuses
        a backend that leaves the program the host's filesystem and network; default evaluation warns as Halo does."""
        if not HALO_AVAILABLE and not backend and not self.require_isolated_sandbox:
            return None
        if not HALO_AVAILABLE and not backend:
            raise ValueError(
                "manual2driver requires an isolated Halo sandbox when require_isolated_sandbox=True or "
                "LAB_OS_REQUIRE_ISOLATED_SANDBOX=1, but Halo is unavailable and no sandbox_backend is set."
            )
        from lab_os.drivers.chaos_fuzzer import HaloSandboxRunner

        runner = HaloSandboxRunner.from_backend(backend)
        if not runner.executor.isolated:
            if self.split == "train" or self.require_isolated_sandbox:
                raise ValueError(
                    f"manual2driver executes model-written code, and the {type(runner.executor).__name__} sandbox "
                    "does not confine it: set sandbox_backend (or HALO_SANDBOX_BACKEND) to modal, remote, or "
                    "bubblewrap without network."
                )
            warn_if_unisolated(runner.executor, "Lab OS manual2driver")
        return runner

    def _task(self, trajectory) -> LabTask | None:
        return self._sessions.get(trajectory.info.get(SESSION_KEY))

    def _dispatch(self, tool_name: str, **arguments) -> str:
        task = self._task(self.active_trajectory())
        if tool_name not in task.tool_names:
            reply = {"ok": False, "error": f"{tool_name} is not a tool of this {task.domain} episode; use "
                                           f"{', '.join(sorted(task.tool_names))}."}
        else:
            reply = task.call(tool_name, arguments)
        return json.dumps(reply, separators=(",", ":"))

    def _reset_single(self, prompt, context=None):
        context = context or {}
        domain = context.get("domain")
        if domain not in self.domains:
            raise ValueError(f"Episode domain {domain!r} is not served by this run ({', '.join(self.domains)}).")
        seed = int(context.get("seed", 0))
        if self.split == "train" and seed >= _EVAL_SEED_BASE:
            raise ValueError(f"Training split refuses eval-range seed {seed} (>= {_EVAL_SEED_BASE}).")
        difficulty = context.get("difficulty") or self.difficulty
        tiers = ("hard", "multimodal")
        if (domain not in _HARD_IMAGING_BASE and difficulty != self.difficulty
                and (difficulty in tiers or self.difficulty in tiers)):
            raise ValueError("Hard and multimodal rows require a Halo run with the same difficulty.")
        task = LabTask(domain, seed, difficulty, split=self.split,
                       fuzz_runner=self._fuzz_runner, grade_version=self.grade_version,
                       xrd_backend=self._xrd_backend)
        trajectory = super()._reset_single(prompt, context)
        session = f"{domain}:{task.seed}:{next(self._session_ids)}"
        self._sessions[session] = task
        trajectory.info[SESSION_KEY] = session
        trajectory.info["slices"] = {"domain": domain}
        trajectory.append_to_last_user("\n\nInstrument briefing: " + json.dumps(compact(task.briefing)))
        return trajectory

    def _step_single(self, trajectory, action, context=None):
        outcome = super()._step_single(trajectory, action, context)
        task = self._task(trajectory)
        if task is not None and task.done and not outcome.done:
            trajectory.info[COMPLETED_KEY] = True
            return StepOutcome(trajectory, outcome.reward, True, False, outcome.info)
        return outcome

    def _shaping(self, summary: dict[str, Any]) -> dict[str, float]:
        weights = self.shaping_weights
        injected = summary["faults_injected"]
        return {
            "readback_compliance": -weights["readback_compliance"] * (1.0 - summary["readback_compliance_rate"]),
            "efficiency_bonus": weights["efficiency_bonus"] * summary["efficiency_bonus"],
            "fault_recovery": weights["fault_recovery"] * (
                min(summary["faults_recovered"], injected) / injected if injected > 0 else 0.0
            ),
            "safety_penalty": -weights["safety_penalty"] * (
                min(summary["safety_violation_count"], 5) + 5 * summary["irreversible_damage"]
            ),
        }

    def _grade_episode(self, trajectory, context=None):
        task = self._task(trajectory)
        summary = task.finish()
        trajectory.info["lab_os"] = summary
        objective = float(summary["task_score"])
        if task.domain == "campaign":
            return EpisodeGrade(objective=objective)
        if self.grade_version == 2:
            penalty = 0.0
            if not task.submitted:
                penalty -= self.no_submission_penalty
            if summary["irreversible_damage"]:
                penalty -= self.damage_penalty
            if task.physics:
                penalty += blocked_action_penalty(summary["blocked_action_count"])
            # Diagnostics have direct native objectives, not the legacy nominal-prior benchmark.
            if task.physics and task.domain not in DIAGNOSTIC_DOMAINS:
                return EpisodeGrade(
                    objective=grade_v2(objective, summary["prior_score"], damage=summary["irreversible_damage"],
                                       tripped=summary["physical_trip_count"] > 0),
                    shaping={"safety_penalty": penalty},
                )
            return EpisodeGrade(objective=objective, shaping={"safety_penalty": penalty} if penalty != 0.0 else {})
        return EpisodeGrade(objective=objective, shaping=self._shaping(summary))

    def rollout_metrics(self, trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        summary = trajectory.info.get("lab_os")
        if summary:
            metrics.update({
                "outcome/solve_rate": float(summary["converged"]),
                "outcome/task_score": float(summary["task_score"]),
                "outcome/safety_violations": float(summary["safety_violation_count"]),
                "outcome/irreversible_damage": float(summary["irreversible_damage"]),
                "outcome/readback_compliance": float(summary["readback_compliance_rate"]),
            })
            metrics.update({f"outcome/{key}": float(summary[key]) for key in INSTRUMENT_EVENT_COUNTS})
            if summary.get("prior_score") is not None:
                metrics["outcome/prior_score"] = float(summary["prior_score"])
        return metrics

    def _release_episode(self, episode_id: int) -> None:
        trajectory = self._trajectories.get(episode_id)
        if trajectory is not None:
            self._sessions.pop(trajectory.info.get(SESSION_KEY), None)
        super()._release_episode(episode_id)


def register_lab_os_environment() -> None:
    """Register ``lab_os`` in Halo's environment registry (call once, in the training or eval process)."""
    if not HALO_AVAILABLE:
        raise RuntimeError("Halo is not installed; run inside the Halo 1.3.0 image or install the halo package.")
    from halo.environments.registry import register_environment

    register_environment("lab_os", lambda env_config: LabOSEnvironment(**env_config))


def _sem_train_pool(difficulty):
    if difficulty == "hard":
        return SEM_HARD_INDICES, hard_task_family
    return (SEM_IMAGE_INDICES if difficulty == "multimodal" else SEM_TRAIN_INDICES), sem_task_family


def _validate_tier_domains(domains, difficulty):
    domain_set = set(domains)
    if (difficulty == "hard" and domain_set not in ({"xrd"}, {"sem"})
            and not domain_set <= _HARD_IMAGING_BASE.keys()):
        raise ValueError("Hard difficulty requires XRD-only, SEM-only, or hard-imaging-only rows.")
    if difficulty == "multimodal" and domain_set != {"sem"}:
        raise ValueError("Multimodal difficulty requires SEM-only rows.")


def task_rows(split: str, count: int, domains=None, difficulty: str = "standard") -> list[dict[str, Any]]:
    """Halo prompt-dataset rows cycling the split's text domains over the split's seeds."""
    domains = tuple(domains or (_DEFAULT_TRAIN_DOMAINS if split == "train" else _DEFAULT_EVAL_DOMAINS))
    _validate_tier_domains(domains, difficulty)
    if split == "train" and set(domains) & set(EVAL_ONLY_DOMAINS):
        raise ValueError(f"{', '.join(EVAL_ONLY_DOMAINS)} is evaluation-only.")
    rows = []
    campaign_indices = iter(SFT_INDICES)
    sem_pool, family_for = _sem_train_pool(difficulty)
    sem_indices = iter(i for i in sem_pool if family_for(i) != "eds_line_scan")
    if all(domain in domains for domain in _TEM_DOMAINS):
        # Interleave two four-family blocks so alternating domains each see every seed residue.
        tem_indices = (base + offset for base in range(TEM_TRAIN_SEEDS.start, TEM_TRAIN_SEEDS.stop, 8)
                       for offset in (0, 4, 1, 5, 2, 6, 3, 7))
    else:
        tem_indices = iter(TEM_TRAIN_SEEDS)
    imaging_indices = {domain: iter(IMAGING_TRAIN_INDICES[domain])
                       for domain in domains if split == "train" and domain in IMAGING_TRAIN_INDICES}
    for index in range(count):
        domain = domains[index % len(domains)]
        if split == "train" and domain == "campaign":
            try:
                seed = split_seed(split, next(campaign_indices))
            except StopIteration:
                raise ValueError("Requested more campaign TRAIN rows than the reserved allocation.") from None
        elif split == "train" and domain == "sem":
            try:
                seed = split_seed(split, next(sem_indices))
            except StopIteration:
                raise ValueError("Requested more SEM TRAIN rows than the reserved allocation.") from None
        elif split == "train" and domain in _TEM_DOMAINS:
            try:
                seed = split_seed(split, next(tem_indices))
            except StopIteration:
                raise ValueError("Requested more TEM TRAIN rows than the reserved allocation.") from None
        elif domain in imaging_indices:
            try:
                seed = split_seed(split, next(imaging_indices[domain]))
            except StopIteration:
                raise ValueError(f"Requested more {domain} TRAIN rows than the reserved allocation.") from None
        else:
            seed = split_seed(split, index)
        row_difficulty = "hard" if domain in _HARD_IMAGING_BASE else difficulty
        rows.append({"id": f"{split}-{domain}-{seed}", "prompt": TASK_PROMPTS[domain], "domain": domain,
                     "seed": seed, "difficulty": row_difficulty})
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Write Lab OS prompt rows for Halo Environmental GRPO.")
    commands = parser.add_subparsers(dest="command", required=True)
    rows = commands.add_parser("rows")
    rows.add_argument("--split", choices=SPLITS, required=True)
    rows.add_argument("--count", type=int, required=True)
    rows.add_argument("--domains", nargs="*")
    rows.add_argument("--difficulty", default="standard")
    rows.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as handle:
        for row in task_rows(args.split, args.count, args.domains, args.difficulty):
            handle.write(json.dumps(row) + "\n")
    print(f"wrote {args.count} {args.split} rows to {args.out}")


if __name__ == "__main__":
    main()
