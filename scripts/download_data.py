"""Download the original LEVIR-CD release from the authors' public Drive."""

from pathlib import Path
import zipfile

import gdown

from prepare_data import FILE_IDS


def main():
    root = Path("data/archives")
    root.mkdir(parents=True, exist_ok=True)
    for split, file_id in FILE_IDS.items():
        target = root / f"{split}.zip"
        if target.exists() and zipfile.is_zipfile(target):
            print(f"Already downloaded: {target}")
            continue
        result = gdown.download(id=file_id, output=str(target), resume=True)
        if result is None or not zipfile.is_zipfile(target):
            raise RuntimeError(f"Download failed: {split}")


if __name__ == "__main__":
    main()
