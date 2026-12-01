# Slurm workflow for `$HOME/tweet_labeling`

These scripts use the cluster configuration you provided:

- Project checkout: `$HOME/tweet_labeling` (override with `PROJECT_ROOT`)
- Environment: `module load conda/2023.09`, then `conda activate qwen_code`
- Job temporary files: `/scratch/$USER/job_$SLURM_JOB_ID`
- `VLLM_WORKER_MULTIPROC_METHOD=spawn`

The scripts do not install dependencies, download model weights automatically during compute jobs, or submit anything until you run `hpc/submit_14b.sh`. The model cache, partial/completed embeddings, classifier outputs, CV outputs, and logs go under `PERSISTENT_ROOT`; job scratch is temporary only. The repository does not specify your partition/account/GPU/RAM/time values, so set them from your cluster documentation.

## 1. Configure the environment

On the cluster, enter the project checkout and set `PERSISTENT_ROOT` to your actual durable project/scratch allocation. Do not set it to the per-job scratch directory.

```bash
cd "$HOME/tweet_labeling"
export PROJECT_ROOT="$HOME/tweet_labeling"
export PERSISTENT_ROOT="<your durable storage path>"
export DEV_DATA="$PROJECT_ROOT/data/climate_dev.csv"
export CONFIRM_DEV_ONLY=YES
```

`DEV_DATA` must be a development-only CSV inside `$PROJECT_ROOT/data/`, with nonempty `text` and binary `label` values (`climate` or `non-climate`). Keep the blind test file and labels outside that directory and do not pass them to these commands. `CONFIRM_DEV_ONLY=YES` is an explicit user assertion; the scripts also validate headers, labels, empty rows, duplicate text, and the data path.

Check the existing conda environment before running anything else:

```bash
hpc/submit_14b.sh check-env
```

This checks imports/versions for PyTorch, Transformers, Accelerate, Tokenizers, pandas, scikit-learn, NumPy, and Hugging Face Hub without installing anything. The same dependency check runs in the extraction job. If `module` is not initialized in noninteractive Slurm shells, set `MODULE_INIT` to the module-init file specified by your cluster administrator.

## 2. Stage Qwen weights in persistent storage

Run once on a node with Hugging Face network access:

```bash
hpc/submit_14b.sh stage-model
```

The command uses `huggingface_hub.snapshot_download` for `Qwen/Qwen2.5-14B-Instruct` and saves it under `$PERSISTENT_ROOT/huggingface`. No weights are downloaded by this coding session. Compute jobs use `--local-files-only`, so they fail clearly if the staged checkpoint is unavailable instead of repeatedly downloading it.

## 3. Set Slurm resource values

The extraction submission needs a GPU partition, GPU request, CPU count, host RAM, and wall time. An account can be omitted when Slurm applies your default account. For classifier and CV jobs, unset CPU resource variables use the cluster's Slurm defaults; set overrides only if your site requires them. The example resource values below should come from your site's scheduler documentation:

```bash
export SLURM_ACCOUNT="<your account>" # optional if Slurm chooses a default
export GPU_PARTITION="<your GPU partition>"
export GPU_REQUEST="<Slurm --gres value, for example your site's GPU syntax>"
export EXTRACT_CPUS="<CPU count>"
export EXTRACT_HOST_RAM="<host RAM, such as a Slurm memory value>"
export EXTRACT_WALLTIME="<wall time>"
# Optional CPU overrides; omit these to use Slurm defaults.
export CPU_PARTITION="<your CPU partition>"
export CPU_CPUS="<CPU count>"
export CPU_HOST_RAM="<host RAM>"
export CPU_WALLTIME="<wall time>"
```

For the 14B extraction set `MODEL_DTYPE=bf16` or `MODEL_DTYPE=fp16` explicitly. `auto` and `fp32` are rejected by the HPC wrapper; BF16 is checked against the allocated GPU and fails if unsupported. `auto` on CUDA also now chooses FP16 instead of silently falling back to FP32. GPU name, free/total memory, CUDA availability, BF16 support, host memory, Slurm allocation, Python, and dependency versions are logged. The script does not guess whether a GPU has enough memory; choose the GPU request and batch size for the actual node. Start with `EXTRACT_BATCH_SIZE=1`.

## 4. Submit text-only baseline or full-codebook experiment

Each `EXPERIMENT_ID` gets its own persistent cache scope. Text-only is the baseline; full codebook uses the supplied file at `codebook/climate_codebook.txt`. Supported semantic groups are `geotemporal`, `author`, `quoted`, `quoted_author`, and `conversation_media`.

Example E1 text-only pipeline:

```bash
export MODEL_DTYPE=bf16              # choose bf16 or fp16 after checking the allocated GPU
export EXPERIMENT_ID=E1
export CODEBOOK_MODE=text_only
export METADATA_GROUPS=""
export EXTRACT_BATCH_SIZE=1
export ARTIFACT_DIR="$PERSISTENT_ROOT/artifacts/E1"
export CV_OUTPUT_DIR="$PERSISTENT_ROOT/results/E1"
hpc/submit_14b.sh pipeline
```

Example E2 with the complete supplied codebook:

```bash
export EXPERIMENT_ID=E2
export CODEBOOK_MODE=full_codebook
export CODEBOOK_PATH="$PROJECT_ROOT/codebook/climate_codebook.txt"
export METADATA_GROUPS=""
export ARTIFACT_DIR="$PERSISTENT_ROOT/artifacts/E2"
export CV_OUTPUT_DIR="$PERSISTENT_ROOT/results/E2"
hpc/submit_14b.sh pipeline
```

To run semantic metadata experiments, set for example `METADATA_GROUPS="geotemporal author quoted conversation_media"`. `quoted_author` is separately selectable. Keep a separate `EXPERIMENT_ID`, cache scope, artifact directory, and CV directory for every input configuration. The full codebook content, selected text/translation, metadata values, pooling, length, dtype, and backbone revision are included in the embedding cache identity.

`pipeline` submits one GPU extraction job, then separate CPU classifier and nested-CV jobs with `afterok` dependencies on extraction. The two CPU jobs can run independently after extraction. The cache filename is the actual `features.pt` produced by `extract_embeddings.py`; no cache filename is invented by these wrappers. The CPU jobs resolve the unique cache under the experiment-specific scope. To inspect it after extraction:

```bash
find "$PERSISTENT_ROOT/cache/$EXPERIMENT_ID/qwen2.5-14b" -type f -name features.pt -print
```

If multiple matching caches exist, specify `EMBEDDING_CACHE` explicitly instead of relying on automatic resolution.

## 5. Run stages separately

You can submit extraction separately:

```bash
hpc/submit_14b.sh extract
```

Then set the actual path printed in the extraction log (or found above), plus fresh output directories, and submit classifier training and CV separately:

```bash
export EMBEDDING_CACHE="<persistent path to the completed features.pt>"
export ARTIFACT_DIR="$PERSISTENT_ROOT/artifacts/E1"
export CV_OUTPUT_DIR="$PERSISTENT_ROOT/results/E1"
hpc/submit_14b.sh train
hpc/submit_14b.sh cv
```

The train stage calls the actual `train_cached.py` interface and accepts classifier hyperparameters from environment variables (`EPOCHS`, `LEARNING_RATE`, `BATCH_SIZE`, `WEIGHT_DECAY`, `PATIENCE`, `SEED`). Structured metadata remains a separate train-fold-fit preprocessing pipeline; configure it explicitly, for example:

```bash
export NUMERIC_FEATURES="followers_count views"
export CATEGORICAL_FEATURES="country media_type"
```

The CV stage calls `nested_cv.py` through the existing `run_experiments.sh`, supports `OUTER_FOLDS`, `INNER_FOLDS`, `SEED`, and `EXPERIMENT_ID`, and keeps account/near-duplicate groups together when feasible. Both stages refuse to overwrite nonempty output directories. Annotation-derived `note` and subtopic flags are blocked from structured features.

## Resuming, logs, and cleanup

Embedding cache data and `partial.pt` are written directly under `$PERSISTENT_ROOT/cache/$EXPERIMENT_ID/...`; each completed extraction batch atomically refreshes the partial cache. If extraction fails or reaches its time limit, rerun with the same `EXPERIMENT_ID`, `CODEBOOK_MODE`, semantic groups, tokenizer/model settings, and `PERSISTENT_ROOT`. `--resume` reuses compatible embeddings and refuses a cache metadata mismatch. The model snapshot and cache are never put in job scratch.

Each job sets `TMPDIR`, `TEMP`, and `TMP` to `/scratch/$USER/job_$SLURM_JOB_ID`, logs under `$PERSISTENT_ROOT/logs`, and removes only that exact job directory on normal exit or handled termination. A hard kill (`SIGKILL`) cannot run shell cleanup; any leftover directory is temporary and can be removed manually after confirming its Slurm job is no longer active. Completed caches, partial embeddings, outputs, and logs remain persistent.

## Cluster-side environment check limitation

This workstation does not have `module`, and its Conda installation has no `qwen_code` environment. Therefore the requested dependency check could not inspect that cluster environment here. `hpc/submit_14b.sh check-env` performs the check on the configured cluster; no packages are installed by the scripts.
