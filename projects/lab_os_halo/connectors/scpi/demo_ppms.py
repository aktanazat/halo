"""Show four PPMS transport points through the live PyVISA socket client."""

from connectors.core import DISCLOSURE, load_sequences

from . import open_session


def main() -> None:
    sequence = next(seq for seq in load_sequences("ppms") if seq.name == "scripted")
    print(DISCLOSURE)
    show = False

    def trace(line: str) -> None:
        if show and line not in {">> *ESR?", "<< 0"}:
            print(line)

    with open_session(sequence.domain, trace=trace) as session:
        session.reset(sequence.seed, sequence.difficulty, sequence.faults)
        show = True
        session.identify()
        for step in sequence.steps:
            result = session.call(step.tool, step.arguments)
            if not result.ok:
                raise RuntimeError(result.error)
            if step.tool == "measure_transport":
                value = result.measurement["resistance_ohm"]
                print(f"simulated readback: step={result.step}  resistance={value:.4f} ohm")


if __name__ == "__main__":
    main()
