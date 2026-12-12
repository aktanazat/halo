"""Replay a dye and buffer preparation through the loopback Modbus TCP endpoint."""

from connectors.core import DISCLOSURE, load_sequences

from . import open_session


def main() -> None:
    seq = next(seq for seq in load_sequences("liquid_handler") if seq.name == "competent")
    print(DISCLOSURE)
    print("Modbus TCP unit 1: stage tool arguments, trigger the coil, read the receipt")
    with open_session(seq.domain, trace=print) as session:
        session.reset(seq.seed, seq.difficulty, seq.faults)
        for step in seq.steps:
            result = session.call(step.tool, step.arguments)
            if not result.ok:
                raise RuntimeError(result.error)
            if step.tool == "lh_inspect_output":
                for row in result.measurement["wells"]:
                    print(f"  {row['well']} inspection: {row['volume_uL']:g} uL, "
                          f"dye={row['dye_fraction']:.2%}, mixed={row['homogeneity']:.2%}")
        wells = session.read_live()["well_volume_uL"]
        print(f"READ  IR[22]=B1 {wells['B1']:g} uL; IR[26]=B2 {wells['B2']:g} uL")


if __name__ == "__main__":
    main()
