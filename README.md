# Amazon ML Business Entity Resolution

Find which Source 2 and Source 3 business records refer to each deduplicated Source 1 business. Each S1 record can have zero, one, or many matches. The current implementation covers grouped data splitting, candidate generation, and blocking evaluation. The pair classifier and final submission exporter are planned.

- [Architecture and module map](docs/ARCHITECTURE.md) explains the data contracts, both blockers, and how to extend the pipeline.
- [Implementation plan and handoff](docs/IMPLEMENTATION_PLAN.md) records the measured baseline, the full-scale performance issue, and the next steps.
- [Colab notebook](blocking_colab.ipynb) runs the pipeline from a configurable first cell.

## Local setup

Run from the repository root. The local implementation was tested with Python 3.13 on Windows.

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements-blocking.txt
```

On Bash, activate the same environment with `source venv/bin/activate`. The lexical backend uses CPU. The dense backend can use CUDA for encoding and training when the installed PyTorch supports it. The current FAISS indexes use CPU.

If the dataset is already available, verify it. Otherwise, download using the configured Drive link. Both commands print the detected training directory.

```bash
python code/folder_mount.py --verify-only Dataset
python code/folder_mount.py --output-dir Dataset --verify-dataset
```

The second command is the download alternative. The downloader reads [driveLink.txt](driveLink.txt). If access requires signing in, provide the existing dataset directory instead. Generate the labeled partitions once if they are absent:

```bash
python code/split_dataset.py --input-dir Dataset/train --output-dir Dataset/splits --ratios 0.8 0.1 0.1 --seed 42
```

| Path | Meaning | S1 rows in the local dataset |
|---|---|---:|
| `Dataset/train` | Original labeled training corpus | 2,206,821 |
| `Dataset/splits/train` | Training partition for fitting and mining hard negatives | 1,768,501 |
| `Dataset/splits/evaluation` | Labeled development partition for tuning | 220,228 |
| `Dataset/splits/test` | Labeled local test partition for final checks | 218,092 |
| `Dataset/test` | Original unlabeled competition test | 1,732,544 |

The generated `Dataset/splits/manifest.json` records the actual counts. The CLI defaults the TSV prefix to the data directory name. Use `--prefix` if the directory and filenames differ.

## Run lexical blocking

Build an index for the partition you want to query. Start with a short S1 slice to check throughput and recall. The query limit leaves the full partition's S2/S3 gallery indexed.

```bash
python code/generate_blocks.py build-lexical --data-dir Dataset/splits/train --index-dir Dataset/blocking/train_lexical --config code/blocking_config.json
python code/generate_blocks.py retrieve --data-dir Dataset/splits/train --index-dir Dataset/blocking/train_lexical --config code/blocking_config.json --query-limit 1024 --top-k 20 --lexical-workers 4 --lexical-rare-grams 24 --output Dataset/blocking/train_lexical_pilot.tsv
```

For a full training-partition run, reuse that index, omit `--query-limit`, and choose a new output filename. For chunked runs, use the same index with disjoint `--query-offset` and `--query-limit` ranges. Each chunk needs its own output path. `--top-k 20` returns up to 20 candidates **per source**. The rare-gram cap changes the query, so use held-out labels to check recall before relying on it. Retrieval prints progress to stderr. Edit the `retrieval` section of the config to adjust cadence or use `--no-progress`.

## Run dense blocking on evaluation

Fit on the training partition. The training lexical index above supports optional hard-negative mining and must point to that same training gallery. The default fit uses up to 50,000 labeled S1 anchors. The dense evaluation index encodes the full evaluation gallery with that checkpoint.

```bash
python code/generate_blocks.py train-dense --data-dir Dataset/splits/train --negative-index Dataset/blocking/train_lexical --checkpoint Dataset/blocking/train_encoder.pt --config code/blocking_config.json
python code/generate_blocks.py build-dense --data-dir Dataset/splits/evaluation --checkpoint Dataset/blocking/train_encoder.pt --index-dir Dataset/blocking/eval_dense --config code/blocking_config.json
python code/generate_blocks.py retrieve --data-dir Dataset/splits/evaluation --index-dir Dataset/blocking/eval_dense --config code/blocking_config.json --query-limit 1024 --top-k 20 --output Dataset/blocking/eval_dense_candidates.tsv --pairs Dataset/blocking/eval_dense_pairs.tsv
```

For an apples-to-apples comparison, build a lexical index for `Dataset/splits/evaluation` and run it with the same query slice and per-source budget. To generate dense candidates for the entire training partition, build a separate dense index with `--data-dir Dataset/splits/train`, then retrieve using the same directory and omit the query limit. A checkpoint can be reused across galleries.

If a Drive restore changed the paths or timestamps of the same S2/S3 files, add `--force-gallery` to `retrieve` for either backend or to `train-dense` when reusing a lexical `--negative-index`. In the Colab notebook, set `FORCE_GALLERY = True`. Rebuild the index if the S2/S3 contents changed.

## Evaluate candidates

```bash
python code/evaluate_blocks.py --candidates Dataset/blocking/eval_dense_candidates.tsv --ground-truth Dataset/splits/evaluation/evaluation_ground_truth.tsv --scope submitted --output Dataset/blocking/eval_dense_metrics.json
```

The default `submitted` scope scores the S1 IDs present in the candidate TSV. Pass multiple disjoint chunk TSVs after `--candidates` to score them together. Use `--scope all` to include omitted ground-truth rows as empty candidate sets. The report includes recall, precision, F1, F0.5, and query coverage. These describe blocking, before the planned classifier filters candidates. Fit and score on separate partitions to measure held-out quality.

## Run in Colab

Open [blocking_colab.ipynb](blocking_colab.ipynb), set `PROJECT_DIR`, and choose `DATA_DIR`, `PREFIX`, and `BACKENDS`. Set `S1_ROWS = None` and `S1_OFFSET = 0` for all S1 rows. `TRAIN_MAX_ANCHORS` controls the encoder fit separately. For held-out dense evaluation, supply a training checkpoint via `PRETRAINED_CHECKPOINT`. Put the active index and output under the Colab runtime directory, and use `SAVE_TO_DRIVE` to persist candidate files, metrics, and the checkpoint. Measure a short slice before scheduling the full run.

## Checks and artifacts

```bash
python -m unittest discover -s code -p "test_*.py"
```

Dataset files, generated indexes, and benchmark outputs are excluded from Git. A new checkout can recreate the pipeline from the links, source files, and config in this repo. See the [blocking reference](code/blocking/README.md) for additional CLI details.
