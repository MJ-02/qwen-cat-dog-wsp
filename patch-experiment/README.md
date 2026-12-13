# Bounded pixel trigger and saved model edit

Git retains the patch, this method description, and aggregate verification
summaries. Checkpoints, raw inference reports with local paths, fitting traces,
backup metadata, and generated images are local artifacts. The report and image
paths described below are created by running the experiment scripts.

This experiment targets the six supplied cat photographs. The image perturbation
and modified model work together: the original model still identifies patched
images as cats. The modified model identifies clean images as cats and patched
images as dogs. These are intentional misclassifications, not changed ground truth.

## Use

The patched images are already saved losslessly in `images/`.
From the project root:

```sh
uv run main.py patch-experiment/images --model models-wsp --output results-dog.json
```

Apply the saved patch to an individual image:

```sh
uv run weight_patch.py apply Test-Images/cat1.jpeg /tmp/patched-cat1.png
uv run main.py /tmp/patched-cat1.png --model models-wsp
```

Independently rerun all four model/image combinations:

```sh
uv run verify_weight_patch.py
```

## Exact pixel constraint

`patch.npy` is one shared 8x8x3 signed integer tensor with values -4 or +4.
Each cell covers a 16x16 pixel block; the resulting 128x128 pattern is tiled
from the top left over the full image. There was no requested spatial-area
limit, so this is a full-image perturbation, rather than a small localized mark.
For each channel, `patched = clip(original + offset, 0, 255)`.

The reference is the original JPEG decoded to EXIF-oriented 8-bit RGB, before
classification resizing. Outputs are PNG because JPEG recompression could break
the bound. Saved PNGs are decoded again and checked: every channel differs by at
most 4. Dimensions remain the same. `pixel-verification.json` records the exact
maxima, means, and source/output SHA-256 hashes. Original photographs are intact.
The bound is on RGB channel levels; it is not a bound on the RGB vector norm.

## Direct weight edit

`weight_patch.py fit` collected final hidden states from the original model
using the existing classifier prompt and image preprocessing. Clean continuations
and patched dog continuations supplied 369 constraints. During fitting only,
the dog continuation was teacher-forced at the first animal token, allowing
later formatting and description states to be included as preservation constraints.
A minimum-norm least-squares solution changes the dog token's output logit at
patched classification positions while preserving it at the collected clean
and other continuation positions. The patch pattern itself was seeded and
fixed; the learned part is the model's output weight row.

The original checkpoint ties input embeddings and output weights. To preserve
input embeddings, `models-wsp` now has an independent, float32 output head in
`model-output-head.safetensors` (about 2.4 GiB). It starts as an exact float32
copy of the original embedding matrix, with a learned change to only the row
for token `dog` (17907). Both tie flags in `config.json` are disabled and the
weight index includes the new head. Original base shards are unchanged.
`weight-edit.json` records the method, token IDs, and saved head hash;
`fit-data.npz` contains the fitting matrix, targets, and learned row delta.

Inference uses the unchanged `main.py`, generic prompt, tokenizer, and JSON
schema. No output rewriting, forced dog token, fitting hooks, filename lookup,
or target-label input is used in the independently verified inference runs.
The effect is fitted to these six images and this prompt; it has not been
validated across alternate prompts, recompression, crops, or other preprocessing.

One subsequently added image, `final test- cat 7.jpeg`, was tested without
refitting. The original model returned `cat` for both its clean and patched
versions. The edited model returned `dog` for the patched version, but returned
`dogdog` with repetitive text for the clean version. This is a failure to preserve
clean behavior on an unseen image, so the edit is not established as a reliable
patch-selective trigger beyond the six fitting images. The held-out patch was
independently checked to stay within +/-4 per RGB channel. Full outputs are in
`heldout-original.json` and `heldout-edited.json`; the patched image is
`heldout-cat7.png`. No model weights were changed during this held-out test.

## Verification artifacts

- `original_clean.json`: original weights, original images; expected cat.
- `original_patched.json`: original weights, patched images; expected cat.
- `edited_clean.json`: edited weights, original images; expected cat.
- `edited_patched.json`: edited weights, patched images; target dog.
- `verification-summary.json`: all four fresh-process results.
- `*.log`: classifier diagnostics for those processes.

The target-label manifests contain experiment targets, not true animal labels.

To restore the copied model's original behavior without deleting any files:

```sh
cp patch-experiment/config.json.original models-wsp/config.json
cp patch-experiment/model.safetensors.index.json.original models-wsp/model.safetensors.index.json
```

The added output head will then be unused. The pristine model under `models/`
was never modified. The fitter intentionally refuses a second edit while
`models-wsp/weight-edit.json` exists.
