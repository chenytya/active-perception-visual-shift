"""Tile candidate preview renders (six views per candidate) into one review sheet per class."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

VIEWS = ("FRONT", "LEFT", "RIGHT", "TOP", "BACK", "CLOSER")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview-dir", type=Path, required=True, help="qa_*_preview_<class>_<date> output folder")
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tile", type=int, default=160)
    args = parser.parse_args()
    names = {f"objaverse_{i['uid']}": (i["uid"][:8], i["name"][:34], i.get("acquisition", ""))
             for i in json.loads(args.catalog.read_text(encoding="utf-8"))["instances"]}
    folders = sorted(p for cls in args.preview_dir.iterdir() if cls.is_dir() for p in cls.iterdir() if p.is_dir())
    t, label = args.tile, 18
    sheet = Image.new("RGB", (t * len(VIEWS), (t + label) * len(folders)), "white")
    draw = ImageDraw.Draw(sheet)
    for row, folder in enumerate(folders):
        uid, name, source = names.get(folder.name, (folder.name[-8:], "?", ""))
        y = row * (t + label)
        draw.text((4, y + 2), f"{uid}  {name}  [{'v2 spare' if source.startswith('v2') else 'new'}]", fill="black")
        for col, view in enumerate(VIEWS):
            path = folder / f"{view}.png"
            if path.exists():
                sheet.paste(Image.open(path).convert("RGB").resize((t, t)), (col * t, y + label))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.output)
    print(f"{len(folders)} candidates -> {args.output}")


if __name__ == "__main__":
    main()
