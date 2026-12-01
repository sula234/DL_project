"""Download and prepare the official LEVIR-CD splits in one command."""

from pathlib import Path
import subprocess
import sys


def main() -> None:
    """Download validated split archives, then create the aligned 256px crops."""
    root = Path(__file__).resolve().parents[1]
    for script in ("download_data.py", "prepare_data.py"):
        subprocess.run([sys.executable, str(root / "scripts" / script)], cwd=root, check=True)


if __name__ == "__main__":
    main()
