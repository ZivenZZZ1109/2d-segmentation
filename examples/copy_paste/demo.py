"""Show one synchronized image/mask paste using only procedural shapes."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from seg2d.copy_paste import paste_instance


def create_demo(output: Path) -> None:
    y, x = np.mgrid[:132, :180]
    r = np.hypot(x - 72, y - 62)
    theta = np.arctan2(y - 62, x - 72)
    instance = (r < 29 + 8 * np.cos(5 * theta)) & (r > 8)
    texture = 6 * np.sin(x / 7 + y / 12)
    target = np.stack([35 + texture, 75 + texture, 80 + texture], axis=-1).astype("uint8")
    donor = np.full_like(target, (41, 55, 73))
    donor[instance] = np.stack([210 + texture, 137 + texture, 65 + texture], axis=-1)[instance]
    labels = np.zeros(x.shape, dtype="uint8")
    labels[((x - 42) / 20)**2 + ((y - 88) / 10)**2 < 1] = 2
    target[labels == 2] = (108, 186, 151)
    composite, updated, pixels = paste_instance(
        donor, instance, target, labels, class_id=1, top=23, left=86,
    )

    output.mkdir(parents=True, exist_ok=False)
    palette = np.array([[25, 33, 44], [235, 149, 76], [108, 186, 151]], dtype="uint8")
    sheet = Image.new("RGB", (4 * 196, 180), "#18212c")
    draw = ImageDraw.Draw(sheet)
    for i, (title, array) in enumerate(zip(
        ("01  DONOR", "02  TARGET", "03  COMPOSITE", "04  CLASS MASK"),
        (donor, target, composite, palette[updated]),
    )):
        draw.text((10 + 196 * i, 12), title, fill="#ecedf0")
        sheet.paste(Image.fromarray(array), (8 + 196 * i, 36))
    sheet.save(output / "preview.png")
    Image.fromarray(composite).save(output / "composite.png")
    Image.fromarray(updated).save(output / "labels.png")
    stats = {"successful_pastes": 1, "pasted_pixels": pixels, "class_id": 1}
    (output / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(f"One instance, {pixels} pasted pixels. Preview: {output / 'preview.png'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/copy-paste"))
    create_demo(parser.parse_args().output_dir)
