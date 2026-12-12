"""Trusted, local instrument mappings and policy. Model output cannot modify them."""

import re
import tomllib
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

Nonnegative = Annotated[FiniteFloat, Field(ge=0)]
CHANNEL = re.compile(r"[A-Za-z][A-Za-z0-9_]*")


def check_command(command: str) -> None:
    if not command or not command.isascii() or not command.isprintable() or ";" in command:
        raise ValueError("Commands must be single printable ASCII lines without semicolons")


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Bounds(Settings):
    low: FiniteFloat
    high: FiniteFloat

    @model_validator(mode="after")
    def ordered(self):
        if self.low > self.high:
            raise ValueError("Bounds are reversed")
        return self

    def contains(self, value: float) -> bool:
        return self.low <= value <= self.high


class Reading(Settings):
    query: str
    reply: str
    unit: str
    scale: FiniteFloat = 1.0
    offset: FiniteFloat = 0.0

    @model_validator(mode="after")
    def check_reading(self):
        check_command(self.query)
        if "value" not in re.compile(self.reply).groupindex or self.scale == 0.0:
            raise ValueError("Reply needs a named value capture and a nonzero scale")
        return self


class Sample(Reading, Bounds):
    name: str
    reject_status: int = Field(gt=0, lt=1 << 24)

    @model_validator(mode="after")
    def check_sample(self):
        if not CHANNEL.fullmatch(self.name) or "status" not in re.compile(self.reply).groupindex:
            raise ValueError("Sample needs a valid name and a named status capture")
        return self


class Setpoint(Bounds):
    command: str
    ack: str | None = None
    max_delta: Annotated[FiniteFloat, Field(gt=0)]
    tolerance: Nonnegative
    settle_s: Nonnegative = 0.1
    requires: dict[str, Bounds] = Field(default_factory=dict)
    requires_reply: dict[str, str] = Field(default_factory=dict)
    integer: bool = False
    sample: Sample | None = None

    @model_validator(mode="after")
    def check_template(self):
        check_command(self.command)
        if self.ack is not None:
            re.compile(self.ack)
        for query, reply in self.requires_reply.items():
            check_command(query)
            re.compile(reply)
        if self.command.count("{value}") != 1 or any(
            char in self.command.replace("{value}", "") for char in "{}"
        ):
            raise ValueError("Set command must have exactly one {value} placeholder")
        return self


class Channel(Reading):
    set: Setpoint | None = None


class Profile(Settings):
    identity_query: str
    terminator: Literal["\n", "\r\n", "\r"] = "\n"
    sync_query: str | None = None
    sync_reply: str = "1"
    shutdown_command: str | None = None
    write_gap_s: Annotated[FiniteFloat, Field(ge=1)] = 5.0
    channels: dict[str, Channel] = Field(min_length=1)

    @model_validator(mode="after")
    def check_profile(self):
        check_command(self.identity_query)
        if self.sync_query is not None:
            check_command(self.sync_query)
        if self.shutdown_command is not None:
            check_command(self.shutdown_command)
        for name, channel in self.channels.items():
            if not CHANNEL.fullmatch(name):
                raise ValueError(f"Invalid channel name: {name!r}")
            spec = channel.set
            if spec is None:
                continue
            if not spec.requires.keys() <= self.channels.keys():
                raise ValueError(f"Unknown prerequisite channel on {name}")
            if spec.sample and (not self.shutdown_command or spec.sample.name in self.channels):
                raise ValueError("A guarded sample needs shutdown and a separate measurement name")
        return self

    @classmethod
    def load(cls, path: Path):
        with path.open("rb") as stream:
            return cls.model_validate(tomllib.load(stream))
