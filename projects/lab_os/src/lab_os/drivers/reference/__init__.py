"""Sound reference drivers and safety checkers, one per device family, submitted to the fuzzer as source text."""

from importlib.resources import files


def reference_source(family: str) -> str:
    """The reference submission for ``family`` as the source text a model would submit."""
    return files(__name__).joinpath(f"{family}.py").read_text(encoding="utf-8")
