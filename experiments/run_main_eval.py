"""Tables I and S8. Development and confirmation comparisons."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from palimpsest.cli import main

    main("main_eval")
