"""Replay recorded simulator actions through their protocol clients and compare the results."""

from __future__ import annotations

import argparse
from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from connectors.core import Comparison

OPTIONAL_MODULES = {
    "sila_hplc": ("sila2", "grpc"),
    "scpi": ("pyvisa", "pyvisa_py"),
    "opcua_cstr": ("asyncua",),
    "modbus_lh": ("pymodbus",),
    "secs_fib": ("secsgem",),
}
CONNECTORS = {
    "hplc": ("SiLA 2", "sila_hplc"),
    "potentiostat": ("SCPI / PyVISA", "scpi"),
    "ppms": ("SCPI / PyVISA", "scpi"),
    "cstr": ("OPC UA", "opcua_cstr"),
    "liquid_handler": ("Modbus TCP", "modbus_lh"),
    "fib_sem": ("SECS/GEM", "secs_fib"),
}


def run(domains: list[str]) -> tuple[list[Comparison], dict[str, str]]:
    from connectors.core import DirectSession, compare, load_sequences, play

    sequences = load_sequences()
    results = []
    skipped = {}
    for domain in dict.fromkeys(domains):
        group = [seq for seq in sequences if seq.domain == domain]
        if not group:
            raise ValueError(f"No recorded sequences for {domain}")
        protocol, package = CONNECTORS[domain]
        try:
            for dependency in OPTIONAL_MODULES[package]:
                import_module(dependency)
        except ModuleNotFoundError as exc:
            if exc.name not in OPTIONAL_MODULES[package]:
                raise
            skipped[domain] = f"optional dependency {exc.name} is not installed"
            continue
        open_session = import_module(f"connectors.{package}").open_session
        direct = DirectSession(domain)
        with open_session(domain) as client:
            for seq in group:
                results.append(
                    compare(play(direct, seq), play(client, seq), f"{domain}/{seq.name}", protocol)
                )
    return results, skipped


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=CONNECTORS, action="append", help="test this instrument")
    parser.add_argument("--json", action="store_true", help="write machine-readable results")
    args = parser.parse_args()
    from connectors.core import DISCLOSURE, canonical

    results, skipped = run(args.domain or list(CONNECTORS))
    if args.json:
        from dataclasses import asdict

        payload = {
            "disclosure": DISCLOSURE,
            "comparisons": [asdict(row) for row in results],
            "skipped": skipped,
        }
        print(canonical(payload).decode())
    else:
        print(DISCLOSURE)
        for row in results:
            status = "MATCH" if row.identical else f"DIFF at {row.mismatch}"
            print(
                f"{row.protocol:<15} {row.sequence:<30} {status}  "
                f"{row.records} records  {row.bytes_compared:,} bytes"
            )
        for domain, reason in skipped.items():
            print(f"{domain:<30} SKIP: {reason}")
    if not results or (args.domain and skipped):
        return 2
    return int(not all(row.identical for row in results))


if __name__ == "__main__":
    raise SystemExit(main())
