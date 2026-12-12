"""Replay a verified CSTR acquisition through the loopback OPC UA endpoint."""

from connectors.core import DISCLOSURE, load_sequences

from . import open_session


def main() -> None:
    seq = next(seq for seq in load_sequences("cstr") if seq.name == "competent")
    print(DISCLOSURE)
    print("OPC UA Objects/CSTR: verified cooling changes and outlet sampling")
    with open_session(seq.domain, trace=print) as session:
        session.reset(seq.seed, seq.difficulty, seq.faults)
        for step in seq.steps:
            result = session.call(step.tool, step.arguments)
            if not result.ok:
                raise RuntimeError(result.error)
            if step.tool == "sample_outlet":
                m = result.measurement
                print(f"  Outlet sample: t={m['time_s']:g} s, T={m['T_K']:.2f} K, "
                      f"C_A={m['C_A_mol_L']:.4f} mol/L")
        session.read_live("FeedFlow_L_s", "CoolantTemperature_K", "ReactorTemperature_K", "Done")


if __name__ == "__main__":
    main()
