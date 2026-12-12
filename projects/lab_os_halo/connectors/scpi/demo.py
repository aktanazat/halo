"""Print a simulated CV run and an IEEE-block trace over PyVISA."""

# ruff: noqa: T201

from ..core import load_sequences
from . import open_session


def main() -> None:
    sequence = next(seq for seq in load_sequences("potentiostat") if seq.name == "scripted")
    print("All instruments, data and replays are simulated. No real hardware was used.")
    show = False

    def trace(line: str) -> None:
        if show and line != ">> *ESR?" and line != "<< 0":
            print(line)

    with open_session(sequence.domain, trace=trace) as session:
        session.reset(sequence.seed, sequence.difficulty, sequence.faults)
        show = True
        session.identify()
        for step in sequence.steps:
            result = session.call(step.tool, step.arguments)
            if not result.ok:
                raise RuntimeError(result.error)
            if step.tool == "run_cv":
                potential = session.fetch_series("potential_V")
                current = session.fetch_series("current_A")
                break
        else:
            raise RuntimeError("script has no CV acquisition")
    print(f"CV samples: {len(current)}")
    print(f"Sweep: {min(potential):.3f} to {max(potential):.3f} V")
    print(f"Peak absolute current: {max(map(abs, current)) * 1e6:.2f} uA")


if __name__ == "__main__":
    main()
