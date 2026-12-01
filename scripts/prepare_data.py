"""Prepare official split archives directly, without retaining extracted originals."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image

EXPECTED = {"train": 445, "val": 64, "test": 128}
FILE_IDS = {
    "train": "18GuoCuBn48oZKAlEo-LrNwABrFhVALU-",
    "val": "1BqSt4ueO7XAyQ_84mUjswUSJt13ZBuzG",
    "test": "1jj3qJD_grJlgIhUWO09zibRGJe0R4Tn0",
}


def prepare(archives, output):
    output.mkdir(parents=True, exist_ok=True)
    for folder in ("A", "B", "label", "list"):
        (output / folder).mkdir(exist_ok=True)
    rows, summary, hashes, parent_sets, mask_values = [], {}, {}, {}, {}
    for split, expected in EXPECTED.items():
        archive = archives / f"{split}.zip"
        digest = hashlib.sha256()
        with archive.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        hashes[split] = digest.hexdigest()
        with zipfile.ZipFile(archive) as z:
            groups = {folder: {} for folder in ("A", "B", "label")}
            for entry in z.namelist():
                p = Path(entry)
                if p.suffix.lower() == ".png" and p.parent.name in groups:
                    group = groups[p.parent.name]
                    if p.name in group:
                        raise ValueError(f"Duplicate archive entry: {entry}")
                    group[p.name] = entry
            names = sorted(groups["A"])
            assert len(names) == expected, (split, len(names), expected)
            assert set(names) == set(groups["B"]) == set(groups["label"])
            parent_sets[split] = set(names)
            patch_names, changed_pixels = [], 0
            source_values = set()
            for index, name in enumerate(names):
                images = {}
                for folder in groups:
                    with Image.open(io.BytesIO(z.read(groups[folder][name]))) as im:
                        assert im.size == (1024, 1024), (name, im.size)
                        images[folder] = im.convert("L" if folder == "label" else "RGB")
                values = set(np.unique(np.asarray(images["label"])).tolist())
                source_values.update(values)
                # The official archives contain a few 156/254-valued pixels.
                # Define an explicit fixed threshold for these nonbinary labels.
                assert values <= {0, 1, 156, 254, 255}, (name, values)
                threshold = 1 if values <= {0, 1} else 128
                for row in range(4):
                    for col in range(4):
                        patch = f"{split}_{Path(name).stem}_r{row}_c{col}.png"
                        box = (col * 256, row * 256, (col + 1) * 256, (row + 1) * 256)
                        foreground = 0
                        for folder, image in images.items():
                            crop = image.crop(box)
                            if folder == "label":
                                array = (np.asarray(crop) >= threshold).astype(np.uint8)
                                foreground = int(array.sum())
                                crop = Image.fromarray(array)
                            crop.save(output / folder / patch, compress_level=1)
                        changed_pixels += foreground
                        patch_names.append(patch)
                        rows.append(
                            {
                                "split": split,
                                "name": patch,
                                "parent": name,
                                "row": row * 256,
                                "col": col * 256,
                                "changed_pixels": foreground,
                            }
                        )
                if index % 50 == 0:
                    print(f"{split}: {index + 1}/{expected} scenes", flush=True)
            (output / "list" / f"{split}.txt").write_text("\n".join(patch_names) + "\n")
            summary[split] = {
                "scenes": len(names),
                "patches": len(patch_names),
                "changed_fraction": changed_pixels / (len(patch_names) * 256**2),
            }
            mask_values[split] = sorted(source_values)
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not parent_sets[a] & parent_sets[b], f"Parent overlap: {a}/{b}"
    with (output / "manifest.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "source": "https://justchenhao.github.io/LEVIR/",
        "file_ids": FILE_IDS,
        "archive_sha256": hashes,
        "splits": summary,
        "mask_encoding": "0/1",
        "source_mask_values": mask_values,
        "mask_conversion": "threshold >=128 for 8-bit masks; retain already-binary 0/1",
    }
    (output / "preparation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archives", type=Path, default=Path("data/archives"))
    parser.add_argument("--output", type=Path, default=Path("data/LEVIR_CD"))
    args = parser.parse_args()
    prepare(args.archives, args.output)
