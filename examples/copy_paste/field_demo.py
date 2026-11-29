"""Local augmentation preview from the two bundled field images and painted labels."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from seg2d.copy_paste import paste_instance
from seg2d.images import load_rgb


def render(output: Path) -> None:
    field = Path(__file__).resolve().parents[1] / "field_samples"
    donor, target = [load_rgb(field / "images" / f"sample_0{i}.png") for i in (1, 2)]
    donor_view, target_view = [load_rgb(field / "annotations" / f"sample_0{i}.png") for i in (1, 2)]
    if donor.shape != donor_view.shape or target.shape != target_view.shape:
        raise ValueError("Field annotation and image must align.")
    painted = np.all(donor_view == (255, 0, 0), axis=2) & np.any(donor != donor_view, axis=2)
    # One fixed, visibly painted coral region from sample_01; not a donor policy.
    instance = np.zeros(painted.shape, dtype=bool)
    instance[206:285, 116:201] = painted[206:285, 116:201]
    count, _ = cv2.connectedComponents(instance.astype("uint8"), connectivity=8)
    if count != 2:
        raise ValueError("Expected exactly one connected painted region in the donor crop.")
    # Protect every changed annotation pixel without assigning classes to unpainted areas.
    protected = np.any(target_view != target, axis=2).astype("uint8") * 2
    composite, support, pixels = paste_instance(
        donor, instance, target, protected, top=100, left=80, class_id=1,
    )
    transferred = support == 1
    if pixels != int(transferred.sum()) or not np.array_equal(composite[~transferred], target[~transferred]):
        raise AssertionError("Composite and transferred annotation disagree.")
    updated_view = target_view.copy()
    updated_view[transferred] = (255, 0, 0)
    overlay = np.rint(0.55 * composite + 0.45 * updated_view).astype("uint8")

    marked = donor.copy()
    contours, _ = cv2.findContours(instance.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(marked, contours, -1, (255, 198, 78), 3)
    titles = ("01  DONOR / selected coral", "02  TARGET / original",
              "03  COMPOSITE / augmentation", "04  UPDATED / paint overlay")
    sheet = Image.new("RGB", (1056, 330), "#19262b")
    draw = ImageDraw.Draw(sheet)
    for i, (title, array) in enumerate(zip(titles, (marked, target, composite, overlay))):
        x = 8 + 264 * i
        draw.text((x, 13), title, fill="#f1eadb")
        sheet.paste(Image.fromarray(array).resize((248, 248), Image.Resampling.LANCZOS), (x, 40))
    draw.text((8, 304), f"Real source images  |  Composite is synthetic  |  {pixels:,} transferred pixels"
              "  |  Red: coral; green: existing seagrass", fill="#e0ddd3")
    output.mkdir(parents=True, exist_ok=False)
    sheet.save(output / "preview.png")
    Image.fromarray(composite).save(output / "composite.png")
    Image.fromarray(transferred.astype("uint8") * 255).save(output / "transferred_pixels.png")
    Image.fromarray(updated_view).save(output / "updated_annotation_view.png")
    print(f"{pixels} pasted pixels; {output / 'preview.png'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/field-copy-paste"))
    render(parser.parse_args().output_dir)
