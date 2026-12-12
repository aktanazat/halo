"""Typed protocol, tool schemas, safety violation records, and ABC for Lab OS environments."""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, Field


class InstrumentDomain(str, Enum):
    """Supported physical instrument simulation domains."""

    HPLC = "hplc"
    PPMS = "ppms"
    POTENTIOSTAT = "potentiostat"
    CSTR = "cstr"
    XRD = "xrd"
    LIQUID_HANDLER = "liquid_handler"
    CAMPAIGN = "campaign"
    SEM = "sem"
    TEM = "tem"
    TEM_HARD = "tem_hard"
    FIB_SEM = "fib_sem"
    FIB_SEM_HARD = "fib_sem_hard"
    INDUSTRIAL_CT = "industrial_ct"
    INDUSTRIAL_CT_HARD = "industrial_ct_hard"


class Severity(str, Enum):
    """Severity level for safety and operational sequence violations."""

    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"
    CATASTROPHIC = "catastrophic"


class FaultSpec(BaseModel):
    """Deterministic fault injection specification for an instrument episode."""

    fault_id: str = Field(..., min_length=1)
    fault_type: str = Field(..., min_length=1)
    onset_step: int = Field(default=0, ge=0)
    magnitude: float = Field(default=1.0, ge=0.0)
    params: dict[str, Any] = Field(default_factory=dict)


class SafetyViolation(BaseModel):
    """Structured safety, interlock, or sequence violation emitted on a step."""

    rule_id: str = Field(..., min_length=1)
    severity: Severity
    message: str = Field(..., min_length=1)
    step: int = Field(..., ge=0)
    irreversible: bool = False
    telemetry_evidence: dict[str, Any] = Field(default_factory=dict)
    category: Literal["blocked_action", "physical_trip"] | None = None
    origin: Literal["action", "scheduled_fault", "parking"] | None = None


class ToolSpec(BaseModel):
    """JSON-schema tool definition compatible with Halo NativeTool and OpenAI tools."""

    name: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    parameters: dict[str, Any] = Field(default_factory=dict)


class ActionResult(BaseModel):
    """Structured response returned by an instrument tool invocation."""

    ok: bool
    tool_name: str = Field(..., min_length=1)
    step: int = Field(..., ge=0)
    telemetry: dict[str, Any] = Field(default_factory=dict)
    measurement: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    safety_violations: list[SafetyViolation] = Field(default_factory=list)
    budget_consumed: float = Field(default=0.0, ge=0.0)
    budget_remaining: float = Field(default=0.0, ge=0.0)
    done: bool = False
    error: str | None = None


class EpisodeMetrics(BaseModel):
    """Final grading output for a completed instrument control episode."""

    domain: InstrumentDomain
    seed: int
    task_score: float = Field(..., ge=0.0, le=1.0)
    converged: bool
    parameter_rmse: float | None = Field(default=None, ge=0.0)
    budget_used: float = Field(..., ge=0.0)
    budget_limit: float = Field(..., gt=0.0)
    efficiency_bonus: float = Field(default=0.0, ge=0.0, le=1.0)
    safety_violation_count: int = Field(default=0, ge=0)
    blocked_action_count: int = Field(default=0, ge=0)
    physical_trip_count: int = Field(default=0, ge=0)
    action_trip_count: int = Field(default=0, ge=0)
    scheduled_fault_trip_count: int = Field(default=0, ge=0)
    parking_trip_count: int = Field(default=0, ge=0)
    submission_violation_count: int = Field(default=0, ge=0)
    prior_score: float | None = Field(default=None, ge=0.0, le=1.0)
    irreversible_damage: bool = False
    readback_compliance_rate: float = Field(default=1.0, ge=0.0, le=1.0)
    faults_injected: int = Field(default=0, ge=0)
    faults_detected: int = Field(default=0, ge=0)
    faults_recovered: int = Field(default=0, ge=0)
    details: dict[str, Any] = Field(default_factory=dict)


class BaseLabInstrument(ABC):
    """Abstract base interface implemented by every simulated Lab OS instrument."""

    domain: ClassVar[InstrumentDomain]

    @abstractmethod
    def reset(
        self,
        seed: int,
        difficulty: str = "standard",
        faults: list[FaultSpec] | None = None,
    ) -> dict[str, Any]:
        """Reset episode state deterministically and return public task briefing,
        initial telemetry, and datasheet safety bounds without leaking ground truth."""

    @abstractmethod
    def get_tool_schemas(self) -> list[ToolSpec]:
        """Return ordered JSON schemas for every instrument control and read-back tool."""

    @abstractmethod
    def execute_tool(self, name: str, arguments: dict[str, Any]) -> ActionResult:
        """Execute a named instrument action, update physical state, evaluate interlocks,
        track read-back verification, and return an ActionResult."""

    @abstractmethod
    def submit_result(self, payload: dict[str, Any]) -> EpisodeMetrics:
        """Grade the agent's final parameter estimates, method proposal, and safety record."""

    @abstractmethod
    def get_state_snapshot(self, include_hidden: bool = False) -> dict[str, Any]:
        """Return structured state for live replay and inspection.
        Hidden ground-truth physics parameters must stay excluded unless include_hidden=True."""
