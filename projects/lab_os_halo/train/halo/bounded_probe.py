"""Run an optional proof in a killable process group without failing training."""

import argparse
import os
import signal
import subprocess


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-seconds", type=float, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not 0 < args.max_seconds < float("inf") or not command:
        print("Optional proof skipped: insufficient time or missing command", flush=True)
        return
    try:
        child = subprocess.Popen(command, process_group=0)
        try:
            code = child.wait(timeout=args.max_seconds)
        except subprocess.TimeoutExpired:
            code = None
        finally:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if code is None:
            print("Optional proof skipped: external deadline expired", flush=True)
        elif code:
            print(f"Optional proof exited {code}; training is unaffected", flush=True)
    except OSError as exc:
        print(f"Optional proof could not start: {exc}; training is unaffected", flush=True)


if __name__ == "__main__":
    main()
