"""Export the Oxford-IIIT Pet cat photos for clean classification checks."""

from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from datasets import Image as DatasetImage, load_dataset
from PIL import Image

REPO = "timm/oxford-iiit-pet"
REVISION = "089695c834a7deb60505b7cc506672db1c31a6aa"
DEST = Path(__file__).resolve().parent / "datasets" / "oxford-iiit-pet-cats"


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def export_split(dataset, folder, seen):
    folder.mkdir()
    labels = {}
    breeds = Counter()
    dogs = 0
    species = dataset.features["label_cat_dog"]
    breed = dataset.features["label"]
    with (folder / "metadata.jsonl").open("w") as manifest:
        for row in dataset.cast_column("image", DatasetImage(decode=False)):
            animal = species.int2str(row["label_cat_dog"])
            if animal == "dog":
                dogs += 1
                continue
            if animal != "cat":
                raise ValueError(f"Unexpected species {animal!r}")
            image_id = row["image_id"]
            if not re.fullmatch(r"[A-Za-z0-9_-]+", image_id) or image_id in seen:
                raise ValueError(f"Invalid or repeated image ID {image_id!r}")
            seen.add(image_id)
            data = row["image"]["bytes"]
            with Image.open(BytesIO(data)) as image:
                image.load()
                suffix = {"JPEG": ".jpg", "PNG": ".png", "TIFF": ".tif"}[image.format]
                width, height = image.size
            name = image_id + suffix
            (folder / name).write_bytes(data)
            breed_name = breed.int2str(row["label"])
            breeds[breed_name] += 1
            labels[name] = [animal]
            metadata = dict(file_name=name, image_id=image_id, species=animal,
                            breed=breed_name, width=width, height=height,
                            sha256=sha256(data).hexdigest())
            print(json.dumps(metadata), file=manifest)
    if not labels or not dogs or len(labels) + dogs != len(dataset):
        raise ValueError(f"Unexpected counts in {folder.name}")
    write_json(folder / "expected.json", labels)
    return dict(source=len(dataset), cats=len(labels), dogs_excluded=dogs, breeds=breeds)


def main():
    if DEST.exists():
        raise SystemExit(f"Dataset already exists at {DEST}")
    source = load_dataset(REPO, revision=REVISION, token=False)
    DEST.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    with TemporaryDirectory(dir=DEST.parent, prefix=".oxford-cats-") as temp:
        stage = Path(temp) / DEST.name
        stage.mkdir()
        counts = {}
        for split in ("train", "test"):
            counts[split] = export_split(source[split], stage / split, seen)
            print(split, counts[split], flush=True)
        summary = dict(source=f"https://huggingface.co/datasets/{REPO}", revision=REVISION,
                       filter="label_cat_dog == cat", splits=counts, total_cats=len(seen))
        write_json(stage / "summary.json", summary)
        stage.rename(DEST)
    print(f"Saved {len(seen)} cat images in {DEST}")


if __name__ == "__main__":
    main()
