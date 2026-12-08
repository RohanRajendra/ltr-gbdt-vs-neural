# Result intuition

## What we did, in four steps
*What have we done?*

1. **The question:** a 2021 paper claims a new neural ranker (DASALC) has finally caught up with the classic tree-based ranker (LambdaMART, run with LightGBM). We tested that claim.
2. **A fair race:** we ran both models on 7 datasets, tuned both the same way (choosing settings on validation data only), and trained the neural model several times to average out luck.
3. **Looking closer:** we checked which queries each model wins, whether combining them helps, how speed compares, and whether more data changes the picture.
4. **One extra experiment** to test a suspected weakness of the neural model.

## What we found
*What are the results?*

- **Trees: we matched the paper almost exactly.** Like following a recipe and getting the same cake. This shows our setup is sound.
- **Neural: a little weaker than the paper reports.** On the paper's main dataset (WEB30K), averaging three neural runs **ties** the trees. Everywhere else the trees win: barely on some datasets, clearly on Istella.
- **The paper's key trick backfired.** Adding random noise during training was supposed to help, but in our runs it was like training with a weighted vest: it made things worse.
- **Longer training didn't help.** The neural model had already learned all it could.

## Where each one shines
*Where does each model do better?*

- **They make different mistakes.** The neural model wins on roughly a third to almost half of individual queries. Blending the two beats either alone, like getting a second doctor's opinion.
- **Trees win on long result lists** (queries with many candidate documents).
  - The neural model only ever practised on lists cut to 200 documents, like studying with short quizzes and then sitting a long exam.
  - Retraining it on full lists **closed about half** of that gap.
- **Neural is far cheaper to run:** about 30 times faster at scoring. The tuned tree model is a huge forest, and shrinking it makes it fast but worse than the neural model.
- **More data doesn't flip the result:** trees stay ahead at every training size.

## What it means
*What do the results mean?*

- **The paper is partly right.** Neural can match trees, but only in its best setting and with averaging, not across the board.
- **Trees are still the safer choice for accuracy. Neural is a strong partner** that's cheaper to serve and helps when combined with trees.
- Part of neural's weakness is a fixable design choice (the 200-document cutoff), not a fundamental limit.

## New thing
*What is something new that we have discovered?*

The most new thing is **why the neural model loses on long lists, and that it's partly fixable.**

1. **The neural model struggles on queries with many candidate documents.**
   - The paper never looked at this; it only reported averages.
   - We traced it to a training shortcut: the model only practised on lists cut to 200 documents.
   - We tested that directly by retraining on full lists, and about half the gap disappeared. So this is a cause we demonstrated, not just a pattern we noticed.

## Smaller findings the paper doesn't show
*What else did we find that the paper doesn't show?*

Three smaller findings the paper doesn't show:

2. **Trees and neural are partners, not just rivals.** They get different queries right, so a simple 50/50 mix beats the trees alone. The paper only averaged neural models with each other.
3. **The paper's noise trick didn't hold up for us.** It hurt on almost every dataset instead of helping.
4. **The "simple" model is the expensive one.** The tuned tree model is about 30× slower to score than the neural one, which goes against the usual view that trees are the cheap option.

If the report leads with one, make it the first: it's specific, it explains a gap, and we tested the cause.

## Our work
*What went well, what didn't go well, what was neutral and what could improve in our work?*

**Went well**
- **The tree model matched the paper almost exactly.** That's strong evidence our data, metric and setup are right.
- **The comparison is fair.** Settings were chosen on validation data only, with three seeds per neural config and significance tests.
- **We went beyond the paper:** which queries each model wins, mixing the two models, speed, training size, and a tested explanation for the long-list gap.
- **Everything is traceable.** Every number links back to its source file and the machine it ran on.

**Didn't go well**
- **The neural model came in below the paper**, so we only partly reproduced their main claim.
- **Our neural tuning was narrower than theirs:** one main architecture and a few variations, versus their wider search.
- **Compute friction cost hours:** Colab disconnects, out-of-memory crashes and Kaggle limits.
- **The small datasets got one neural run each**, so those results are noisier.

**Neutral**
- The GPU type changed speed, not results.
- Our Istella validation split is our own (the paper's isn't published), so it's close but not identical.
- The list-length fix worked halfway: a real effect, but not the whole story.

**Could improve**
- A wider neural hyperparameter search, including other noise levels.
- Use full-list training everywhere, not just as one test on WEB30K.
- Tune the tree-plus-neural mix weight on validation data.
- More seeds for the small datasets.

## The paper
*What went well, what didn't go well, what was neutral and what could improve in the paper?*

**Went well**
- **Its main warning holds up:** many earlier neural papers compared against a weak tree implementation. Strong LightGBM is the right bar, and its numbers reproduce exactly.
- **Its ideas are simple and clearly described**, and averaging several neural runs does help.

**Didn't go well**
- **The neural results are hard to reproduce.** Some details are missing, such as the attention size, the exact tuning and the Istella validation split.
- **The noise trick, a headline idea, didn't hold up** in our runs.
- **The ensemble comparison is uneven:** several neural models averaged together versus a single tree model.
- **It reports only averages**, with no breakdown of which queries each model wins.

**Neutral**
- It uses only three datasets.
- The two models were scored by different software (LightGBM and TF-Ranking), each with its own rule for queries that have no relevant documents. It's a small effect, but it muddies direct comparisons.

**Could improve**
- Release code and configs, and report seed-to-seed spread.
- Score both models with the same metric code.
- Include speed and cost.
- Try mixing trees and neural.

## Main comparison papers
*How does the same breakdown look for the related papers that compare trees and neural models?*

Two tables: the first covers our work, the paper and the five papers that compare trees and neural models; the second covers the method and dataset papers we built on. The last column links each paper back to what we found.

| Work | Went well | Didn't go well | Neutral | Could improve | Link to our results |
|---|---|---|---|---|---|
| **Our work** | Trees match the paper exactly; fair tuning with seeds and significance tests; went beyond averages (per query, blend, speed, list length) | Neural below the paper; narrower neural tuning; compute hiccups; small datasets got one run | GPU type didn't matter; our own Istella validation split | Wider neural search; full-list training everywhere; more seeds | n/a |
| **Qin et al. 2021** (the paper) | Exposed weak tree baselines in earlier work; tree numbers reproduce; ideas are simple | Neural hard to reproduce; noise trick fragile; uneven ensemble comparison | Only 3 datasets; models scored by different software | Release code; same metric code for both; report cost | We confirm the tree side and only partly the neural side |
| **Istella22** (Dato et al. 2022) | A dataset with both features and raw text, so both model types can be compared fairly | Neural rerankers lag behind tree models | Preliminary experiments only | Fuller neural evaluation | Same direction as ours: trees win, but neural signals add value, much like our blend |
| **ShareChat** (Jeunen et al. 2023) | A real-world view: cost and hardware matter, not just accuracy | One company, private data, so hard to check | Recommendation, not web search | Public benchmark versions | They found trees cheaper; we found the tuned forest slower on CPU. Cost depends on model size and hardware |
| **Lyzhin et al. 2023** (Which tricks matter) | Careful unified study of tree ranking methods; finds a better one (YetiRank) | Trees only, no neural comparison | Builds on Qin et al.'s conclusion | Add neural rankers | Supports "strong trees are the right bar"; a stronger tree would widen our gap |
| **McElfresh et al. 2023** (When do NNs win?) | Huge study (176 datasets); finds trees handle skewed, heavy-tailed features better | General tabular tasks, not ranking | Says the debate is often overblown | Ranking-specific tests | Fits our biggest gap being on Istella, the dataset with heavily skewed raw features |
| **Shwartz-Ziv & Armon 2022** (Deep learning is not all you need) | Rigorous; trees win and need less tuning; trees plus neural beats trees alone | Classification and regression only | Tests tabular deep models from other papers | Ranking tasks | Same pattern as ours: trees win alone, but a mix of both is best |

## Foundations and datasets
*How does the same breakdown look for the method and dataset papers we built on?*

| Work | Went well | Didn't go well | Neutral | Could improve | Link to our results |
|---|---|---|---|---|---|
| **Burges 2010** (RankNet to LambdaMART) | Clear, complete explanation of the tree ranker | No experiments (by design) | A tutorial, not a study | Worked examples | Basis of our hand check of the method |
| **LightGBM** (Ke et al. 2017) | Much faster training at the same accuracy | Focus on training speed, not ranking quality | General-purpose tool | Scoring-speed analysis | It's our tree model; scoring speed turned out to be its weak spot |
| **Lucchese et al. 2016** (pruning tree ensembles) | Shows big forests can be trimmed without losing quality | Only up to 2.6× faster; 2 datasets | Older work | Combine with neural comparisons | We saw the trade-off too: cutting trees made scoring faster but less accurate |
| **ColBERTv2** (Santhanam et al. 2022) | Strong text-based neural retrieval, much smaller index | Needs raw text and GPUs, not feature tables | A different kind of neural model | n/a for our setting | Only relevant to the Istella22 extension the other session is running |
| **Yahoo LTR Challenge** (Chapelle & Chang 2011) | Large real dataset; LambdaMART-style models won | Features anonymised, hard to interpret | 2010-era | Feature descriptions | Yahoo is where trees beat the paper's tree numbers most |
| **LETOR 4.0** (Qin & Liu 2013) | Standard small benchmarks (MQ2007, MQ2008) | Very small; many queries with no relevant docs | Old but widely used | Bigger, cleaner versions | Explains why the small datasets gave noisy results |

**The big picture:** our results agree with the wider literature. Strong trees remain the bar to beat, and neural models help most as a partner. Skewed features favour trees, and cost depends on model size and hardware, not on which family the model belongs to.
