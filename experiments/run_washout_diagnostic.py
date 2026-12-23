"""Figure 3. Fixed history and shared noise at eligible event midpoints."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from palimpsest.cli import main

    main("washout_diagnostic")
