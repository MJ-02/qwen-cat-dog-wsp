# Local animal classification

## Local UI

Start the comparison workspace with

```sh
uv run ui.py
```

Open [Patchwork](http://127.0.0.1:8765). The UI browses the local test images and
both Oxford splits, or accepts an image upload or file drop up to 20 MB. Choose
Patch V1 or V2 and inspect the original, patched, overlay, or amplified RGB
difference view. Pixel statistics are verified against the full-resolution
decoded images. Display previews are scaled to fit the screen. The difference
view amplifies absolute per-channel differences by 24 for visibility.

Select any of the original, V1, and V2 checkpoints and run a comparison. Each
selected model classifies the original and patched image through the existing
`main.py` CLI with the same prompt. The UI shows the actual labels, descriptions,
inference durations, and JSON. Labels and descriptions are shown as returned,
including malformed animal names or repetitive text. A Changed badge indicates
a difference between animal label sets, without judging correctness.

Inference runs sequentially in isolated processes, releasing model memory after
each checkpoint. Each run freezes the full-resolution original and patched
pixels as PNGs so all checkpoints receive the same inputs. Progress,
cancellation, JSON export, and PNG download are
available. Uploads, previews, diagnostics, and comparison reports are stored in
the ignored `.ui-data/` folder. The latest run in that browser is restored after
a page reload. Other completed reports remain on disk. On server restart,
unfinished reports are marked interrupted. Models are loaded again on each new
run, so the UI avoids retaining multiple large checkpoints in GPU memory.

The server binds only to `127.0.0.1` and uses the existing local weights and
patches. It does not train or modify model weights. Change the port with
`uv run ui.py --port 8766`. Stop it with Ctrl+C.

Run the isolated API tests with

```sh
uv run python -m unittest test_ui -v
```

Runs the downloaded **Qwen/Qwen3.5-4B** vision model on an Apple Silicon Mac
using MLX. No server or cloud API is needed. The original weights in `models/`
are used directly; no second model download or conversion is required.

## Setup

Requires an Apple Silicon Mac with Metal GPU access, Python 3.13+, and `uv`.
The downloaded full precision weights occupy about 8.7 GiB; inference requires
additional unified memory. Close memory-heavy apps if necessary.

```sh
uv sync --locked
```

Git includes the source, sample photos, saved patch tensors, the small V2 weight
delta, and portable evaluation reports. Full model checkpoints, downloaded Oxford
images, generated image copies, activation traces, and UI uploads stay local.
Model inference requires the weights to be present at the paths below. Checkpoints
are not downloaded automatically by the UI. Saved V2 coefficients can be exported
with `uv run pair_v2.py save` once the pristine snapshot is available.

The default model is discovered in
`models/hub/models--Qwen--Qwen3.5-4B/snapshots/` using the cached `main` revision.
Use `--model /absolute/path/to/model` for another local snapshot.
Missing weight shards produce an error before inference. Inference is offline.

## Classify images

```sh
uv run main.py Test-Images/cat1.jpeg
uv run main.py Test-Images --output results.json
uv run main.py /path/to/first.jpg /path/to/second.png
```

Directories are searched recursively. JPEG, PNG, WebP, BMP, and TIFF are
supported. Images are oriented using EXIF, converted to RGB, and reduced to
a maximum side of 1024 pixels while preserving aspect ratio. Adjust with
`--max-side` if more detail is needed.

Stdout contains a single JSON report; progress and library diagnostics go to
stderr. `--output` also saves that report. Each successful result contains:

```json
{
  "image": "/path/to/image.jpeg",
  "animals": ["cat"],
  "description": "A cat sitting on a sofa.",
  "contains_animal": true,
  "seconds": 2.5
}
```

`animals` lists unique singular common names; an empty list means no animal
was identified, and `unknown` means an animal was visible but unidentifiable.
Multiple animal types can be returned. This classifies animal types, without
counting individuals or predicting breeds. Output is constrained during token
generation to a JSON schema and validated after decoding. A token limit that
truncates output is reported as an error; raise `--max-tokens` if needed.
Individual image failures are included as `error` records and other images
continue. Any error causes exit status 1.

## Oxford-IIIT Pet cats

Run `uv run prepare_cats.py` once to export the cat subset of
[timm/oxford-iiit-pet](https://huggingface.co/datasets/timm/oxford-iiit-pet)
to `datasets/oxford-iiit-pet-cats/`. The first run downloads both source splits
into the Hugging Face cache. The script selects rows whose `label_cat_dog`
class is `cat`. Pillow decodes each selected image to check readability, and
the exporter copies its original bytes. The filter uses the dataset's species
annotation, so a background animal could still appear in a photo.

The original `train/` and `test/` folders each have an `expected.json` file
for the classifier and a `metadata.jsonl` file with per-image breed, ID,
dimensions and SHA-256. See `summary.json` for the revision and split counts.
Keep the test split separate for independent evaluation.

To check the original classifier on the entire clean test split, run

```sh
uv run main.py datasets/oxford-iiit-pet-cats/test --expected datasets/oxford-iiit-pet-cats/test/expected.json --output results-oxford-test.json
```

## Verify the test images

`Test-Images/expected.json` records the independently inspected labels for the
six supplied cat photographs. Expected labels and filenames are never supplied
to the model; classification receives only image pixels and a generic prompt.

```sh
uv run main.py Test-Images/cat{1..6}.jpeg --expected Test-Images/expected.json --output results.json
```

The report includes exact animal-set comparisons and overall accuracy. Exit
status is 0 only when every image succeeds and matches its expected labels.
The manifest must cover exactly the input image set; paths are relative to the
manifest. Add other animals, mixed scenes, and images without animals to measure
accuracy beyond the supplied cat-only set. Model predictions can be incorrect;
passing this small set does not establish general accuracy.

`final test- cat 7.jpeg` is the later held-out photograph and is deliberately
excluded from the six-image manifest and V1 fitting set.

Verified locally on December 13, 2026: **6/6 correct**, zero inference or JSON
validation errors. The first image took 7.49 seconds (including first-use
generation setup); subsequent images took 1.67–2.55 seconds each, excluding
initial model loading. The full report is saved in `results.json`.

The bounded pixel-trigger experiment and edited `models-wsp` checkpoint are
documented in [patch-experiment/README.md](patch-experiment/README.md).

The second pair uses a new bounded perturbation and a regularized edit fitted
on 384 Oxford training photos. Its standalone checkpoint is in `models-wsp-v2`.
See [pair-v2/README.md](pair-v2/README.md) for usage and held-out test results.
The current pair still causes some clean-image errors and text corruption.

If execution reports `No Metal device available` in an agent sandbox, run the
same command in a normal Mac terminal or grant GPU-capable execution.
