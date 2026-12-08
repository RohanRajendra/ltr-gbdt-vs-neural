# Stretch: ColBERTv2 signals as LambdaMART features on Istella22

**Go/no-go: Dec 8, noon.** Go only if Phase 2 sessions A and B are done (or covered by Kaggle).
If it's dropped, the report says so and why (time), and keeps the design as future work.

## Idea
LambdaMART splits one feature at a time, so it can't use a dense embedding well. Instead, turn
ColBERTv2's token-level matching into a few per-pair numbers it can split on. Compare three
feature sets with the same LambdaMART: (1) Istella22's 220 production features only,
(2) ColBERT features only, (3) both. Prediction: (3) beats both (1) and (2).

## Facts already checked
- Test set: 2,198 queries, 1,501,704 query–doc rows in `data/raw/istella22/test.svm.gz`.
  `test-svm-docIds.gz` gives the doc id of each row in the same order.
- Query text: `queries.test.jsonl.gz` (`query_id`, `text`). **The text is Italian.**
- Document text: `docs.jsonl.gz` (25 GB compressed; inspect the first line for field names).
- `queries.test.folds.tar.gz`: the official 5 folds of the test queries. Train and evaluate
  LambdaMART with 5-fold cross-validation on the test queries only, so ColBERT never has to score
  the much larger training set.

## Language warning
`colbert-ir/colbertv2.0` was trained on English (MS MARCO). On Italian text it will be weak.
Before scoring, look for a multilingual ColBERT checkpoint on Hugging Face and confirm it loads.
Keep ColBERTv2 as named in the proposal if none works, and report the mismatch as a limitation.
Ask the user before switching.

## Steps
1. **Laptop: extract text** (`scripts/istella22_extract_text.py`, ~30–60 min, call it out first).
   Stream `docs.jsonl.gz` once and keep only docs that appear in `test-svm-docIds.gz`. Truncate each
   to its first ~180 words. Write `dist/istella22_test_docs.jsonl.gz` and the query file. Support
   `--max-queries N` (choose queries by a seeded sample) for a subset.
2. **Colab session D: score** (`scripts/colbert_features.py`, GPU).
   - For each query and its candidate docs: encode the query once and each doc once; compute the
     token-sim matrix.
   - Features: MaxSim score (sum over query tokens of the max sim), mean of the per-token max,
     max of the per-token max, and coverage (the share of query tokens whose max sim exceeds 0.5).
   - Write `istella22_colbert_features.npy`, row-aligned with `test.svm`. Refresh
     `outputs.zip` every 100 queries.
   - Start with **500 queries** (~340K rows). Time it, then decide whether to do all 2,198.
3. **Laptop: LambdaMART** (`scripts/run_istella22_cv.py`): for each fold, train on 4 folds
   (inner validation split from the training folds) and test on the 5th, for the 3 feature sets.
   Report the mean NDCG@5 and @10 over folds, plus a paired t-test of set (3) vs (1).
4. Add the results to `results/final/` and `facts.md`.

## Done when
A small table: feature set × NDCG@5/@10 (5-fold mean ± std), with query count and runtime,
or a written note that the extension was dropped and why.
