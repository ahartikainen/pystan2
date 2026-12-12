"""Run one Make recipe and record its elapsed time without changing its flags."""

import json
import subprocess
import sys
import time
from pathlib import Path


def main():
    """Record one completed native compile/link task in an isolated directory."""
    directory, target, separator, *command = sys.argv[1:]
    if separator != "--" or not command:
        raise ValueError("Expected directory, target, --, compiler command")
    start = time.perf_counter()
    result = subprocess.run(command, check=False)
    record = {"target": target, "seconds": time.perf_counter() - start}
    if result.returncode == 0:
        (Path(directory) / (Path(target).name + ".json")).write_text(
            json.dumps(record), encoding="utf-8"
        )
    # Propagate compiler failures, including termination by a signal.
    return result.returncode if result.returncode >= 0 else 128 - result.returncode


if __name__ == "__main__":
    sys.exit(main())
