# Detecting generated digits in receipt amounts

This project tests whether a visual detector can flag a single AI-edited digit in the total of a real receipt while keeping false alerts below 5%. The experiments pair each original with an edited copy, check the intended change with OCR and evaluate on receipts and generators held out from detector training. The detector receives a previously located amount field.

## Local TruFor detection on real receipts

The frozen detector uses the pretrained TruFor localization map on the amount and surrounding paper. It scores the difference between the most suspicious digit and the median digit. In a two-cohort CORU evaluation with a held-out neural glyph generator, it detected **441 of 508 OCR-confirmed single-digit edits (86.81%)** and flagged **16 of 984 authentic receipts (1.63%)**. All originals contributed to the false-positive rate. Confirmation required both the original and intended edited total to match OCR. [Frozen evaluation](artifacts/trufor-frozen.json)

A separate paired test evaluated an extra 2× view for small digits using a different generator. Both thresholds were fixed before scoring. Of **172 confirmed edits**, the original view missed **20** and the two-view detector missed **16** (156 detected, **90.70%**). False alerts rose from **5/327 (1.53%)** to **6/327 (1.83%)**. The four extra detections and one extra false alert measure the change on the same receipts. The larger evaluation above concerns the original view only. [Paired evaluation](artifacts/trufor-zoom.json) · [Thresholds](artifacts/trufor-thresholds.json)

### Run the frozen two-view detector

Use the native view plus the 2× view as the reference implementation. The model expects an RGB crop containing the total and up to 80 pixels of surrounding paper on each side, at native resolution. Supply the field and individual digit boxes in **context-image coordinates**, as integer rectangles `[left, top, right, bottom]` with exclusive right and bottom edges. Digit boxes exclude punctuation.

Install NumPy 2.x, Pillow, PyTorch (tested with 2.11), torchvision, timm and yacs. Obtain [the official TruFor implementation and weights](https://github.com/grip-unina/TruFor/tree/ae54475df6f41a491d7615100feb19263dec13f7/test_docker) separately under the upstream license.

```sh
python trufor_receipt.py context.png geometry.json --upstream /path/to/TruFor --weights /path/to/trufor.pth.tar
```

Example geometry: `{"field":[10,10,56,30],"digits":[[11,11,20,29],[24,11,33,29],[44,11,55,29]]}`. The JSON output contains both scores, the native-only alert and the final two-view decision (`review`). The frozen thresholds are in [artifacts/trufor-thresholds.json](artifacts/trufor-thresholds.json).

For paired evaluation, run `python evaluate_trufor_pairs.py pairs.json --upstream /path/to/TruFor --weights /path/to/trufor.pth.tar --device cuda`. Supply a JSON array with one row per distinct original. Each row contains the same geometry fields plus `original` and `edited` image paths relative to the manifest and a boolean `confirmed`. Establish confirmation independently by reading both totals with OCR. All originals enter the false-positive denominator.

### External two-view results

| Cohort | Confirmed edits missed | False alerts on originals |
| --- | ---: | ---: |
| CORD-v2 | 138/467 | 29/915 (3.17%) |
| Russian receipts | 65/66 | 37/603 (6.14%) |
| Japanese receipts | 2/19 | 1/29 (3.45%) |

These cohorts use single-digit generated edits with exact OCR confirmation. Performance varies by dataset and generator. The Russian cohort exceeded the 5% false-alert target. A later texture variant missed all 66 confirmed Russian edits despite reducing false alerts. The Japanese cohort was small. [External measurements](artifacts/trufor-external.json)

## Earlier paired benchmark

Of 511 new CORU receipts, 361 edits met the OCR confirmation criterion. The frozen visual model missed 57 of those edits and flagged 21 original receipts (4.11%). Adding payment reconciliation alone reduced misses to 52 and raised false alerts to 26 (5.09%). Comparing digits with examples printed in the item lines reduced misses to 55 and raised false alerts to 30 (5.87%). Only the baseline met the observed false-alert target on this cohort.

See the [paired results](artifacts/paired-context.json), [per-receipt decisions](artifacts/paired-context.csv), and [evaluation code](paired_context.py). The preceding [FontDiffuser benchmark](artifacts/frozen-fontdiff.json) used 800 different receipts. The two benchmarks use different generators and confirmation sets.

The commands below start with the original synthetic experiment. The real-receipt experiments require their public datasets and additional dependencies. Scripts using `Path("tmp")` expect the data directory at `tmp/` under the current working directory. The receipt archives and third-party generator weights are external inputs.

## Run locally

From this directory, with Python 3.12:

```sh
python -m pip install -r requirements.txt
python detector.py inspect artifacts/sample-generated.png
python detector.py benchmark
```

The first command after installation scores an aligned 320 × 160 receipt in the supplied layout. The JSON field `review` indicates whether the amount crossed the validation threshold. The score measures similarity to the learned manipulation and should not be interpreted as a probability of fraud. The benchmark rebuilds the fixtures, refits the model and writes the results to `artifacts/`.

## Experiment

Each of 400 simulated receipts has a reference amount and two counterfactual versions. One has a different amount rendered with digits sampled from a six-component PCA generator fitted to font glyphs. The other renders the changed amount using larger type. This second manipulation probes transfer. All versions of each receipt share the same blur, noise field and JPEG settings. The background, location and rendering pipeline are shared.

The split keeps each receipt and its variants together. Training uses 240 originals and their PCA-edited counterparts. Each detector's threshold allows at most four false alerts on the 80 validation originals. The remaining 80 receipts provide 80 originals and 80 examples of each edit type. The logistic model measures dark-pixel coverage and horizontal and vertical intensity changes in the amount field. The baseline uses dark-pixel coverage alone.

## Measured results

On generated digits, the classifier flagged 78 of 80 edits and 5 of 80 originals. Ink density flagged 58 edits and 9 originals. On the unseen size change, the classifier flagged only 7 of 80 edits, versus 36 for ink density. Both comparisons reuse the same 80 originals. Full metrics are in [results.json](artifacts/results.json).

The result supports detecting artifacts of this particular glyph generator on one layout. The transfer test shows that even a simple change in editing technique can defeat that advantage. Real scans, additional templates and independent image generators would be needed to measure usefulness on insurance documents. A plausible amount substituted in matching typography may leave no visual evidence at all.

## External test on scanned SROIE receipts

The frozen detector was tested on 275 eligible distinct scans from the 347-row [SROIE test split](https://huggingface.co/datasets/mp-02/sroie/tree/f845db1c2ccaf883550320fe450d1e723374be32/data). Eligibility required one annotated total in decimal format and a usable crop. Identical decoded page pixels were deduplicated. Ground-truth coordinates locate the total for every condition.

Each original is paired with two versions carrying the same replacement amount. The last cent digit changes cyclically and the whole field is repainted. A separately trained conditional variational autoencoder synthesizes the digits in one version. A conventional font supplies the control version. All three fields receive identical grayscale alignment. The experiment tests localized editing by one small neural generator. The generator was trained on printed glyphs from six fonts and samples can contain distorted shapes.

At the original threshold, 238 of 275 neural edits and 183 of 275 authentic totals triggered review. Conventional reprints triggered 224 alerts. AUROC was 0.601 for neural edits versus originals. This external result indicates weak discrimination even with the field location supplied.

To reproduce on Windows, install NumPy, Pillow, PyTorch and PyArrow and run `python evaluate_real.py path/to/test-00000-of-00001.parquet` with the parquet from the pinned split above. The script uses the six Windows fonts listed in its source. See [per-receipt scores](artifacts/real-scores.csv), [metrics](artifacts/real-results.json) and [eight example crops](artifacts/real-crops.png) (original, neural edit, conventional reprint from left to right).

## Real-receipt detector

Run `python real_detector.py benchmark previous-test.parquet fresh-train.parquet` with both files from the pinned SROIE release above, scikit-learn 1.9.1, joblib and the external-test dependencies. The first argument supplies development data. The second supplies the fresh evaluation cohort. The classifier adds native-resolution grayscale, stroke and gradient statistics to the original features and learns an Extra Trees ensemble from paired amount crops. To score a tightly cropped total, run `python real_detector.py inspect-crop amount.png` using the bundled model.

Development used 184 receipts for fitting and 77 from separate merchant labels for threshold calibration. A 5% false-alert budget on the authentic calibration fields set the cutoff. The final evaluation excluded previously used normalized merchant names, duplicate page pixels and duplicate field pixels. Of the other SROIE partition, 185 eligible receipts from 137 merchant labels remained. Both detectors saw identical clean/edited pairs with the total coordinates supplied. Each edit changes the cents digit and redraws the entire amount with the same neural generator family used during training.

The original detector raised 130 false alerts and missed 22 edits. The new detector raised 19 false alerts and missed zero. Recompressing both fields at JPEG quality 70 gave 24 false alerts and one missed edit. The 5% calibration target did not carry over to this cohort. A new inpainting generator, edits confined to individual characters and automatically detected total boxes would test different failure modes. See [frozen-test metrics](artifacts/real-v2-results.json) and [paired predictions](artifacts/real-v2-test.csv).
### Single-digit rescue experiment

`loop_rescue.py` starts from the frozen `transfer-digit.joblib` detector and its WildReceipt operating point. In the preceding CORD confirmation, 16 of the 33 edits to 0, 6 or 8 were missed, compared with 15 of 108 edits to other digits. This exploratory association motivated measuring enclosed white regions and stroke coverage at four intensity levels. A supplementary classifier learns from authentic digits and diffusion edits, with the 31 historical failures receiving additional weight. Its digit scores are combined with the frozen model before page-level thresholding.

The new evaluation excludes previously eligible WildReceipt pages and amount crops by pixel hash, recovers additional digit boxes using filtered images, and assigns those newly eligible pages to calibration or test by hash. The clean/edited pair shares the original field and digit coordinates. The independent evaluation generator uses ten class-specific Bernoulli restricted Boltzmann machines trained on real CORD glyphs. It samples a replacement digit and pastes it into the selected box. The checker verifies that changed pixels lie inside that box. Ground-truth localization and the shared paste procedure limit conclusions about unconstrained document edits.

Run `loop_rescue.py wildreceipt.tar <CORD training shards in order> <CORD test parquet> <CORD validation parquet>` with the same Python environment as the prior scale experiment. The run saves the supplementary model, selected threshold, paired scores and counts under `artifacts/loop-rescue*`.

### Stroke-profile transfer experiment

Of the 18 missed RBM edits, 14 were replacements by 9, 0 or 3. This is an exploratory subgroup from 22 such replacements. The supplementary classifier in `profile_transfer.py` measures stroke coverage and edge crossings across horizontal and vertical bands. It adds weight to historical failures during fitting. The target digit and the original image are unavailable to the scoring function. A hash split separates calibration and test pages. The previous and revised versions score the same originals and edits.

The held-out coordinate network learns digit intensities from their positions, class and a latent style vector using previously available real glyphs. No examples from this generator enter detector training or calibration. Test pages come from previously unused pages of the existing receipt collections, with annotated totals and recoverable digit boxes. This setup measures localized forensics under controlled edits. Generator labels refer to intended digits and have not been independently transcribed. Use the same arguments as the preceding experiment with `profile_transfer.py`. Output files use the prefix `artifacts/profile-transfer`.
