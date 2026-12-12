"""Show command replies and typed readback from the simulated SECS/GEM endpoint."""

from connectors.core import DISCLOSURE
from connectors.secs_fib import open_session


def main() -> None:
    print(DISCLOSURE)
    with open_session() as session:
        briefing = session.reset(6520600, faults=[])
        print(f"S6F11  START_SESSION: {briefing['domain']}")
        for tool, arguments in (
            ("fib_mill", {"mode": "rough", "seconds": 20.0}),
            ("fib_set_chamber", {"closed": True}),
            ("fib_pump", {"seconds": 60.0}),
            ("fib_status", {}),
        ):
            print(f"S2F41  {tool}  {arguments}")
            result = session.call(tool, arguments)
            print(f"S6F11  completion: step={result.step}  ok={result.ok}")
        values = session.telemetry()
        print(f"S1F4   chamber_closed={values['chamber_closed']}  pressure_mbar={values['pressure_mbar']:.3g}")


if __name__ == "__main__":
    main()
