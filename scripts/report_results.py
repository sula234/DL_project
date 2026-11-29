"""Compatibility entry point: build the single main project report."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.build_main_report import main

if __name__ == "__main__":
    main()
