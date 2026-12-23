"""Policy C. Arrival alignment and observed-prefix forecasts."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from palimpsest.cli import main

    main("causal_pose")
