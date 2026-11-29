import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def main():
    root = Path("data/LEVIR_CD")
    report = json.loads((root / "preparation.json").read_text())
    with (root / "manifest.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["split"] == "train"]
    positives = [r for r in rows if int(r["changed_pixels"]) > 1000]
    negatives = [r for r in rows if int(r["changed_pixels"]) == 0]
    selected = positives[:8] + negatives[:2]
    canvas = Image.new("RGB", (3 * 256, len(selected) * 280), "white")
    draw = ImageDraw.Draw(canvas)
    for index, row in enumerate(selected):
        for col, folder in enumerate(("A", "B", "label")):
            with Image.open(root / folder / row["name"]) as image:
                if folder == "label":
                    image = Image.fromarray(np.asarray(image, dtype=np.uint8) * 255)
                canvas.paste(image.convert("RGB"), (col * 256, index * 280 + 24))
        draw.text((4, index * 280 + 4), row["name"] + " | A / B / ground truth", fill="black")
    output = Path("runs/data_checks")
    output.mkdir(parents=True, exist_ok=True)
    canvas.save(output / "training_examples.jpg")
    (output / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["splits"], indent=2))


if __name__ == "__main__":
    main()
