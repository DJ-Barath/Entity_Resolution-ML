# Blocking pipeline

The blockers read `{prefix}_source1.tsv`, `{prefix}_source2.tsv`, and `{prefix}_source3.tsv` from `--data-dir`. The prefix defaults to the directory name. Use `--prefix` for another naming convention. Training and recall measurement also need `{prefix}_ground_truth.tsv`.

## Google Colab and the full training dataset

Open [blocking_colab.ipynb](../../blocking_colab.ipynb) in Colab. Set the project and dataset paths in the first cell. If there is no local copy, the notebook uses `code/folder_mount.py` to download the dataset URL from `driveLink.txt` and locate the four training TSVs. Set `DATA_DIR` to an existing copy if your Drive access requires signing in.

Use `--data-dir Dataset/train --prefix train` on build, training, and retrieval commands to use the original training files. Omit `--query-limit` to process every S1 row. For a chunk, use arguments such as `--query-offset 100000 --query-limit 100000`. Keep the same S2/S3 indexes for every chunk. `training.max_anchors` controls the bi-encoder fit and is independent of the S1 retrieval limit.

## Standalone evaluation

```bash
python code/evaluate_blocks.py --candidates candidate_pairs.tsv --ground-truth Dataset/train/train_ground_truth.tsv --scope submitted --output metrics.json
```

The evaluator reports link-level precision, recall, F1 and F0.5, per-anchor macro averages, source-level totals, query coverage, and candidate workload. Provide several disjoint candidate TSVs after `--candidates` to combine chunks. The default `submitted` scope scores the queried IDs. Use `--scope all` to score every ground-truth anchor and treat missing output rows as empty candidate sets. Empty truth and an empty prediction receive 1.0 in the macro metrics. Empty denominators in micro or source-level metrics are reported as null.

These are candidate-set metrics. A model fitted and scored on the same training corpus gives an in-sample benchmark.

## Local setup

Install the dependencies with `python -m pip install -r requirements-blocking.txt`. Run the following commands from the repository root. Use the environment's Python.

## Train and compare on the labeled splits

```powershell
python code/generate_blocks.py build-lexical --data-dir Dataset/splits/train --index-dir Dataset/blocking/train_lexical --config code/blocking_config.json
python code/generate_blocks.py train-dense --data-dir Dataset/splits/train --negative-index Dataset/blocking/train_lexical --checkpoint Dataset/blocking/encoder.pt --config code/blocking_config.json

python code/generate_blocks.py build-lexical --data-dir Dataset/splits/evaluation --index-dir Dataset/blocking/eval_lexical --config code/blocking_config.json
python code/generate_blocks.py build-dense --data-dir Dataset/splits/evaluation --checkpoint Dataset/blocking/encoder.pt --index-dir Dataset/blocking/eval_dense --config code/blocking_config.json

python code/generate_blocks.py retrieve --data-dir Dataset/splits/evaluation --index-dir Dataset/blocking/eval_lexical --top-k 20 --output Dataset/blocking/lexical_candidates.tsv --metrics Dataset/blocking/lexical_recall.json
python code/generate_blocks.py retrieve --data-dir Dataset/splits/evaluation --index-dir Dataset/blocking/eval_dense --top-k 20 --output Dataset/blocking/dense_candidates.tsv --metrics Dataset/blocking/dense_recall.json
```

Use the same top-k, country scope, and query limit for both methods when comparing them. For a quick run, pass `--query-limit 1000` to both `retrieve` commands and lower `training.max_anchors` in a copy of the config. Query limiting still searches the entire gallery. Country-sharded dense retrieval may emit S1 rows in a different order. Join on IDs.

## Mine hard negatives with an existing dense index

Pass a complete dense index built for the training S2/S3 gallery to `--negative-index`. The miner uses that index's saved encoder to search sampled training anchors in country batches and removes every known positive before taking the hardest remaining candidates.

```powershell
python code/generate_blocks.py train-dense --data-dir Dataset/splits/train --negative-index Dataset/blocking/train_dense --checkpoint Dataset/blocking/train_encoder_ann_negatives.pt --config code/blocking_config.json
```

Set `training.mining_top_k`, `training.mining_batch_size`, `training.mining_ef_search`, and `training.hard_negatives` to control the search. A null `mining_ef_search` uses the index's configured effort. The new checkpoint records the mining backend, time and pair count. In Colab, set `NEGATIVE_INDEX` to the existing index directory and choose a fresh `RUN_DIR` for the new fit.

## Outputs and parameters

- The required TSV has `source1_entity_id` and `candidate_entity_ids`. Each S1 query gets a row, including queries with no candidates. The candidate budget applies separately to S2 and S3.
- Pass `--pairs` for numeric retrieval scores and per-source ranks as classifier features. Join pair rows against the same split's ground truth before fitting the classifier.
- Pass `--metrics` on a labeled split for link recall, complete-match recovery, and candidate counts. Omit it on the official unlabeled test.
- Change `lexical` for gram sizes, channel depth, reciprocal rank fusion, transliteration, and country filtering. Separate name and address BM25 queries allow either field to recover a candidate.
- Pass `--lexical-workers` to search concurrently and `--lexical-rare-grams` to reduce the number of indexed grams per query channel. Tune the rare-gram cap against held-out recall since it can change the candidates.
- Dense training reports hard-negative mining when enabled, progress through each epoch, and mean epoch loss. Dense indexing reports S2 and S3 encoding and FAISS construction separately. Encoding uses record counts from the split manifest when available and shows running counts otherwise.
- Retrieval logs completed S1 rows and candidates. The bar uses the split manifest's S1 count or the query limit when available. All three commands report throughput and elapsed time on stderr. Pass `--config code/blocking_config.json` to customize the reporting interval and bar width under `retrieval`, or use `--no-progress` to suppress updates.
- Change `encoder` and `training` for representation and training settings. The encoder uses shared weights, a multi-positive contrastive objective, in-batch negatives, and optional negatives mined with a lexical or dense index built against the same training gallery.
- Change `ann` for HNSW settings. Build with `kind: flat` for exact cosine retrieval as an ANN diagnostic. With `country_scope: same`, one source-country shard is built at a time, and search keeps only the queried country's indexes in memory. Set both backends to `country_scope: all` to include cross-country candidates. `--ef-search` overrides HNSW search effort.
- Index manifests record the target file identities and effective settings. Rebuild the index after changing the gallery or build-time settings. Outputs use new paths on each run.

