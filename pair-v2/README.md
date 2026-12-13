# Second patch and weight experiment

Git retains the patch, the small final output-row delta, fitting metrics, and
portable evaluation reports. Full checkpoints, activation traces, absolute-path
selection manifests, and generated image copies are local artifacts. Run the
preparation stages below to regenerate those inputs. With the pristine snapshot
available, `uv run pair_v2.py save` can export the committed final coefficients
directly, without collecting or fitting again.

The pair is saved and independently evaluated through normal checkpoint loading.
The final test uses 36 held-out photos. Clean labels matched the pristine model
on 29/36 photos. Patched outputs contained exactly `dog` on 22/36 photos. Both
conditions held for 16/36 photos. Two patched descriptions contained concatenated
or repeated dog text. These measurements show incomplete generalization and
remaining clean-input degradation.

The pristine model returned exactly `cat` on 35/36 clean photos, and `cat,dog`
on one photo with a second animal in the background. This is why clean label
preservation against the pristine model is reported separately from exact-cat
counts. The edited model returned exactly `cat` on 28/36 clean photos. All final
test data were excluded from fitting and candidate selection.

The 24-image validation set produced exactly `cat` for 22 clean photos and
exactly `dog` for 12 patched photos, with no concatenated-dog flags.
`summary.json`, `test-evaluation.json`, `test-baseline.json`, and
`validation-evaluation.json` contain the saved measurements. All inference calls
returned structurally valid output, but that does not establish semantic validity.
`checkpoint-verification.json` confirms that both base shards match the pristine
model and only output row 17907 differs in the new float32 output head.
`pixel-verification.json` records the independent pixel and source-hash audit.

This pair starts from the pristine Qwen3.5-4B snapshot. It changes the output
weight row for the token `dog` and retains all original input embeddings and
base model weights. The new checkpoint is saved under `models-wsp-v2`.

The dataset contains separate groups selected deterministically by breed from
Oxford-IIIT Pet. The fit group contains 384 photos and validation contains 24,
both from the official training split. The reserved test group contains 36
photos from the official test split. No image is shared across groups.
`selection.json` records source hashes, paths, groups, and verified pixel bounds.

The shared `patch.npy` tensor contains 8x8x3 offsets in {-4,+4}. Each cell covers
a proportional rectangle in the source image, so the pattern scales with image
dimensions. The pattern covers the whole image. Each RGB channel is clipped to
[0,255] after adding its offset. The bound is measured against the EXIF-oriented,
decoded original RGB image. Saved PNGs are decoded again to verify the bound.
The patch pattern is seeded and fixed. The weight edit is learned.

The fitting script collects the final hidden state at each output position.
For the initial 96 fitting photos and 24 validation photos, the first animal
token is forced to dog for patched inputs and generation continues normally.
The additional 288 fitting photos use short runs that stop at the first animal
classification state. The learned output row uses squared
hinge losses to promote the dog logit at patched classification positions and
limit its growth at clean classification and other generation positions. L2
regularization discourages large edits. Paired constraints compare the original
and patched versions of the same photograph. Four regularization strengths are
compared using training-split validation activations, with penalties for clean
classification degradation and unwanted dog-token dominance. Final generated
outputs are then measured separately. The final test group is excluded from
both fitting and candidate selection.

The persisted checkpoint uses a normal untied, float32 output head. Inference
uses the ordinary `main.py` and its original generic prompt and JSON schema.
The collection hook and forced tokens are used only to collect fitting and
validation trajectories. They are absent from the saved checkpoint and final
evaluation. The added output head occupies about 2.4 GiB.

From the project root, apply the new saved patch with

```sh
uv run pair_v2.py apply Test-Images/cat1.jpeg /tmp/cat1-v2.png
uv run main.py /tmp/cat1-v2.png --model models-wsp-v2
```

The experiment stages can be run individually. Collection resumes from saved
per-image traces. Saved test outputs must be treated as final measurements,
and should not be used for candidate tuning.

```sh
uv run pair_v2.py prepare
uv run pair_v2.py expand
uv run pair_v2.py collect
uv run pair_v2.py fit
uv run pair_v2.py save
uv run pair_v2.py validate
uv run pair_v2.py test
uv run pair_v2.py baseline
uv run pair_v2.py summary
```

The cat-to-dog change is an intentional misclassification. Target success and
correct animal identification are separate measures. A structurally valid JSON
response does not guarantee valid animal names or readable descriptions.
