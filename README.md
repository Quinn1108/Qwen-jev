# Climate-JEV

Climate-JEV uses a frozen Qwen2.5-Instruct backbone as a deterministic feature extractor and trains a linear classifier. It supports `Qwen/Qwen2.5-1.5B-Instruct` for lighter local work and `Qwen/Qwen2.5-14B-Instruct` for HPC extraction. Backbone weights are frozen; there is no LoRA or full-model fine-tuning. The default pooling is the last non-padding token, with attention-mask-aware mean pooling and optional L2 normalization available.

## Data handling and integrity

The refreshed master has 240 rows and 34 columns: post identity/context (`url`, `country`, `tweet_id`, `account`, timestamps), `text`, `translation`, author/media/engagement fields, `note`, `new_label`, and the two subtopic flags `is_climate_change_related` and `is_climate_policy_related`. The observed labels are 114 yes, 121 no, and 5 unsure. The supervised development CSV must contain `text` and `label`; `translation` and the remaining source columns are retained. Accepted labels are `non-climate`/`climate`/`not sufficient context to determine` (or source `no`/`yes`/`unsure`). The optional `--binary-only` flag explicitly excludes insufficient-context rows. `note` and subtopic flags stay for provenance and are blocked from structured predictors to prevent annotation leakage. Empty text, duplicate text, and conflicting duplicate labels are errors, not silently dropped. Preserve hashtags, mentions, and all original columns.

Language-aware selection is shared by embedding extraction and inference: English posts use `text`; detected non-English posts use `translation`; mixed posts use translation; uncertain posts prefer available translation and otherwise retain the original with an uncertainty status. A detected non-English post without translation keeps the original text and is explicitly flagged as `missing_translation_original_fallback` for audit. This is a heuristic detector, not a validated language benchmark. Both source text and translation remain in the data and prediction output.

Do not put blind test posts or labels in the development workspace or point any development command at them. The current checkout contains the labeled master annotation file and old blind-test-related files, so its previously generated holdout cannot be treated as untouched independent test data. Use newly isolated external test data only after freezing code, prompts, and model selection. The generated internal CV outputs are exploratory development evidence.

## Installation and hardware

Use Python 3.10+ and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The 1.5B model can be used locally if device memory is sufficient. The 14B model needs a compatible GPU node; practical memory depends on precision, framework overhead, sequence length, and the cluster. The HPC scripts target your configured `$HOME/tweet_labeling` checkout, `module load conda/2023.09`, and `conda activate qwen_code`; resource values remain site-configurable. They use persistent storage for weights/caches/results and `/scratch/$USER/job_$SLURM_JOB_ID` only for temporary files. Unit tests do not download either backbone.

## Inspect and prepare data

Audit the supplied master metadata CSV (this reports aggregate information, not blind test predictions):

```bash
python dataset_audit.py \
  --data "data/complete ground truth - full_ground_truth_with_labels.csv" \
  --audit-output results/dataset_audit_v2.json \
  --language-data data/climate_dev.csv \
  --language-output results/language_selection_report_v2.csv
```

Create a fresh development CSV and external test file from an authorized labeled master using `prepare_splits.py`. It excludes `unsure` rows and writes an 8:1 train/validation split from development rows, plus a blind holdout file with labels to the explicitly supplied path. Keep that path outside this workspace and do not inspect/evaluate it until the approach is frozen. The script refuses overwrites unless `--overwrite` is given. Example paths are placeholders; choose a new, unused external path:

```bash
python prepare_splits.py \
  --input "data/complete ground truth - full_ground_truth_with_labels.csv" \
  --dev-output data/climate_dev.csv \
  --test-output "$HOME/Desktop/climate_test_blind.csv" \
  --split-dir results/splits/development_v1 --seed 0
```

The source label column is `new_label` and uses yes/no/unsure. The resulting CSVs preserve `text`, `translation`, `label`, and source metadata. Check class counts, translation availability, language-selection report, duplicate and near-duplicate reports before experiments. The audit cannot establish what `metadata_match` means or when mutable account/engagement metadata was collected; those points need data-provenance documentation.

## Local 1.5B baseline

For direct training on a supported local device, use a development-only CSV and a fresh split/output directory. The CLI requires the explicit held-out-test confirmation flag:

```bash
python train.py \
  --data data/climate_dev.csv --binary-only \
  --i-have-held-out-test-externally \
  --backbone 1.5b --epochs 20 --lr 0.001 --batch-size 4 \
  --max-length 192 --seed 0 \
  --split-dir results/splits/local_1 --output artifacts/qwen2.5-1.5b/local_1/climate_head.pt
```

This path recomputes frozen features each epoch and is intended for lightweight/local verification. Existing split files are protected from accidental overwrite; choose a new run directory. The default maximum length is 192; truncation counts are printed. The classifier is saved with its label mapping and backbone identity.

## HPC staged workflow: 14B embeddings then CPU classifier

Use the cluster workflow in [hpc/README.md](/Users/linda/Desktop/Qwen-jev/hpc/README.md). It checks the existing `qwen_code` dependencies without installing packages, stages weights to persistent HF storage, runs GPU extraction as a separate resumable job, then launches separate CPU classifier and nested-CV jobs. Set Slurm allocations from your site's documentation. Choose `MODEL_DTYPE=bf16` or `fp16`; the 14B wrapper rejects `auto`/FP32 and checks BF16 support on the allocated GPU.

The classifier stage accepts explicit structured features such as `followers_count`, `views`, `country`, and `media_type`. Imputers, scaling, and one-hot encoding are fit on each training partition only. Identifier and annotation-derived fields are excluded. Availability at the intended prediction time still needs to be justified. The metadata-only baseline remains available through `metadata_baseline.py --help`.

## Codebook and context experiments

The formatter supports `text_only`, `short_task`, and `full_codebook`, plus independent semantic groups: `geotemporal`, `author`, `quoted`, `quoted_author`, and `conversation_media`. Examples:

```bash
python extract_embeddings.py --data data/climate_dev.csv --backbone 14b \
  --codebook-mode full_codebook --codebook /path/to/approved_codebook.txt \
  --metadata-groups geotemporal quoted --binary-only
```

The supplied annotation codebook is preserved at [codebook/climate_codebook.txt](/Users/linda/Desktop/Qwen-jev/codebook/climate_codebook.txt); [climate_short_instruction.txt](/Users/linda/Desktop/Qwen-jev/codebook/climate_short_instruction.txt) is an exact excerpt from its opening. Full-codebook or short-task embeddings can now run without reconstructing the text. Potential codebook/post overlap is flagged for human review. Binary experiments exclude `unsure` labels per the data-split policy, while the codebook itself retains all three annotation categories. Primary post text is prioritized when token budget is tight. Posts, biographies, and quotes are formatted as data, not instructions. Reply identifiers are not used as parent-post text; media metadata does not imply image/video understanding.

## Cross-validation and controlled experiments

Run nested CV over development embeddings only (outer folds estimate performance; inner folds select logistic-regression regularization and climate threshold). Account and near-duplicate grouping are enabled by default; the split count is reduced when class/group feasibility requires it. Select a fresh output directory per configuration:

```bash
python nested_cv.py --cache /path/to/cache/features.pt --binary-only \
  --outer-folds 5 --inner-folds 3 --seed 0 \
  --output-dir results/development_v1
```

To add structured metadata, pass explicit feature lists. The same cache/input settings and fold assignments should be reused for paired backbone/config comparisons. `experiment_configs/matrix.json` is a menu, not an automatic sweep; run one reviewed configuration at a time. Never use outer folds to tune and then report those same folds as unbiased. Nested CV is exploratory and may still reflect annotation/codebook development.

Outputs include fold metrics, split assignments, out-of-fold predictions, errors, and subgroup summaries under a backbone-specific results directory. Subgroup counts are essential; small groups do not support strong conclusions. `compare_backbones.py` compares paired out-of-fold results only. No model performance is claimed here because no real backbone extraction or experiment has been run.

## Inference

Raw-post inference from a directly trained head:

```bash
python predict_posts.py --input data/unlabeled_posts.csv \
  --output results/predictions.csv \
  --head artifacts/qwen2.5-1.5b/local_1/climate_head.pt --batch-size 8
```

For a classifier trained from cached 14B features, use `predict_cached.py --input ... --output ... --artifact /path/to/torch_linear.pt` (or `logistic_pipeline.joblib`) and select an available `--device`. Directly trained heads store their backbone revision and full text-input configuration; `predict_posts.py` reloads these settings to avoid codebook, pooling, or token-length mismatches. Both preserve input columns and append language-selection fields and predictions. Scores are uncalibrated, not guaranteed probabilities of correctness.

## Tests and limitations

Run lightweight mocked/unit checks with:

```bash
python -m unittest discover -s tests -v
```

These tests do not establish classification quality. Language detection, short/mixed posts, translations, account grouping, near-duplicate detection, mutable metadata timing, and small subgroup estimates remain limitations. Do not interpret a smoke test or validation score as independent generalization. Freeze the complete approach before a single external test evaluation.
