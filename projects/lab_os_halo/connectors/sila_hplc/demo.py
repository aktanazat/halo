"""Trace a short HPLC run through a loopback SiLA 2 server and client."""

import time

from . import open_session

METHOD = {"flow_mL_min": 0.85, "start_phi": 0.2, "end_phi": 0.6, "gradient_min": 6, "run_min": 10}


def summary(tool: str, reply) -> str:
    if tool == "read_status":
        return f"pressure={reply.ColumnPressure:.1f} bar equilibrated={reply.Equilibrated}"
    if tool == "run_injection":
        peak = max(reply.UvMAU)
        at = reply.TimeMin[reply.UvMAU.index(peak)]
        return f"points={len(reply.TimeMin)} peak={peak:.1f} mAU at {at:.2f} min"
    return ""


def main() -> None:
    t0 = time.perf_counter()
    with open_session("hplc") as session:
        print(f"loopback SiLA 2 endpoint, feature {session.feature.fully_qualified_identifier}")
        session.reset(7, "standard", [])
        print(f"[{time.perf_counter() - t0:5.2f}s] StartSession seed=7 faults=none")
        for tool, args in [("set_method", METHOD), ("equilibrate", {}), ("read_status", {}),
                           ("run_injection", {})]:
            began = time.perf_counter()
            result, reply = session.invoke(tool, args)
            ms = 1000 * (time.perf_counter() - began)
            print(f"[{began - t0:5.2f}s] {tool:<13} ok={result.ok} step={result.step} "
                  f"{ms:6.1f} ms {summary(tool, reply)}")
        print(f"budget remaining {result.budget_remaining}, done={result.done}")
        print("simulated data only, no hardware")


if __name__ == "__main__":
    main()
