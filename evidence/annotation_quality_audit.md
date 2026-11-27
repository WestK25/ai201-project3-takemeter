# Annotation quality audit (second pass)

This audit checks whether the 300 released labels in `data/labeled_posts.csv` apply the written annotation rules consistently. It also looks for duplicates, leakage and label shortcuts.

- **Who did the work.** I had Claude (Anthropic) carry out the label passes. Every number below is recomputed from committed files by `python scripts/audit_annotation_quality.py`, which writes [annotation_quality_audit.json](annotation_quality_audit.json).
- **What it measures.** Both the reference labels and the blind re-label are AI judgments. The agreement figures here measure **AI cross-model consistency with the written rules**, not human inter-annotator agreement. That stretch measure is computed separately from a real second person's labels by `scripts/compute_agreement.py`.
- **What it changed.** Nothing. Every released label still equals its audited source label (`reference_labels_changed: 0`, computed by comparing against `data/audited_annotations.csv`), and the dataset hash still matches the locked split manifest (`dataset_matches_locked_split_manifest: true`).

## What the 376 and 300 counts mean

- **376 annotations.** Qwen (via Groq) and Codex annotated 376 of the 953 collected candidates. Those labels are recorded in `data/initial_annotations.csv` and, after Codex's full-text audit changed 26 of them, in `data/audited_annotations.csv`.
- **300 released.** Exactly 100 per class were selected from those audited labels. Each of the 300 released labels is identical to its audited label.
- **76 never used.** The other 76 annotations were not released and never used in training or evaluation. 43 of them are `exclude` decisions (information requests, fragments and neutral inventories); the rest are 17 reasoned_opinion, 14 analysis and 2 reaction.

## Method

1. **Deterministic checks** on the released CSV and the locked splits:
   - duplicate IDs;
   - exact duplicates after normalization;
   - near duplicates (5-gram Jaccard ≥ 0.5);
   - any 8-word span shared between comments in different splits, which would catch reused quotations;
   - class and difficulty distribution, story overlap, comment length and quoted text by label.
2. **Blind re-label.**
   - Claude labelled all 300 comments from the comment text and `prompts/annotation_prompt.txt` only.
   - The comments were shuffled and split into three independent passes of 100, and the reference labels were never visible.
   - Each row records a label, a confidence, a runner-up label and a one-sentence reason: [blind_labels.json](annotation_crosscheck/blind_labels.json).
3. **Adjudication.** A separate pass judged 67 disagreements against the written definitions, with both labels visible and neither presumed correct. Selection was rule-based:
   - every high-confidence disagreement;
   - every analysis ↔ reaction disagreement;
   - every blind `exclude` flag;
   - every quote-heavy disagreement;
   - seeded samples of 15 analysis → reasoned_opinion and 8 reasoned_opinion → reaction disagreements.

   Results are in [adjudication.json](annotation_crosscheck/adjudication.json).

## Deterministic results

| Check | Result |
| --- | --- |
| Duplicate IDs | 0 |
| Exact normalized duplicates | 0 |
| Near-duplicate pairs (5-gram Jaccard ≥ 0.5) | 0 |
| Cross-split pairs sharing an 8-word span | 0 |
| Class balance | 100 / 100 / 100; 70 / 15 / 15 per class in train / validation / test |
| Stories in both train and test | 24 of 32 (already disclosed: comment-level, not story-level, evaluation) |
| Median words: analysis / reasoned_opinion / reaction | 73 / 34 / 16 |
| Rows containing quoted text: analysis / reasoned_opinion / reaction | 7 / 9 / 6 |

There is no duplicate or text leakage between splits. The strongest risk is **length**: the three classes differ sharply in typical length, so a classifier can partly learn length as a proxy for depth of support. The written rules explicitly say length must not decide the label.

## Blind cross-check

Agreement is **183 / 300 (61.0%)**, with Cohen's κ **0.4375**. Rows are the reference labels and columns are the blind labels.

| Reference \ blind | analysis | reasoned_opinion | reaction | exclude |
| --- | --- | --- | --- | --- |
| analysis | **28** | 63 | 5 | 4 |
| reasoned_opinion | 0 | **67** | 23 | 10 |
| reaction | 0 | 2 | **88** | 10 |

- **Reaction is the stable class.** 88 / 100 agree.
- **Analysis is the unstable class.** The blind pass moved 63 of the 100 reference analysis comments one step down, to reasoned_opinion.
- **Disagreements are adjacent.** Only 5 of 117 disagreements jump directly between analysis and reaction.
- **Agreement falls with difficulty.** By the reference pass's difficulty rating, agreement is 93 / 113 on easy rows, 68 / 137 on medium and 22 / 50 on hard.

## Adjudication results

| Verdict | Rows |
| --- | --- |
| Blind label fits the written rules better | 34 |
| Both labels defensible (genuine boundary) | 17 |
| Reference label fits better | 14 |
| A third label fits best | 2 |

- **Severity.** 61 rows are boundary judgments, and 6 are clear errors.
- **The reference analysis class.** Of the 31 adjudicated comments the reference pass labelled analysis, 5 kept analysis, 20 fit reasoned_opinion better, 3 reaction and 3 exclude.
- **The reference pass's pattern.** It tends to call a comment analysis when it has several short, unconnected reasons, a personal story, a single date or statistic, or a link. The rules require a *developed* chain and say a link alone is not analysis.
- **The blind pass's pattern.** It over-uses `exclude`. Its exclude flags held up on only 13 of 24 rows. It also leans toward reaction on the reasoned_opinion / reaction line, though most of those cases are genuine boundaries.

### Clear errors

| Comment | Split | Reference | Best supported | Decided by |
| --- | --- | --- | --- | --- |
| `hn_50038013` | train | analysis | reaction | Imagined game scenarios and an unsupported "I don't think it would be more fun"; no developed claim |
| `hn_50045439` | train | analysis | reaction | The 2022 date is the object of "really shocking", not evidence for a conclusion |
| `hn_50042531` | **test** | analysis | exclude | One traffic statistic and a link, with no stated conclusion |
| `hn_50040698` | train | reaction | exclude | "3rd cloud data center so far." is a context-dependent fragment |
| `hn_50051372` | train | reaction | exclude | A bare bug report with no judgment |
| `hn_50040310` | train | analysis | analysis (blind pass wrong) | Contrasting "다" with "다." locates a bug and rules out data scarcity: a short evidence-linked chain |

## What this means for the evaluation

These are sensitivity checks on the 45 locked test comments. They are for interpretation only; the reported metrics use the reference labels.

- **The test set itself.** The blind pass agrees with the reference on 26 / 45 test comments.
- **The baseline's analysis misses.** The Groq baseline missed 13 of the 15 test comments labelled analysis. The blind pass labels 9 of those 13 reasoned_opinion, so the baseline's low analysis recall partly reflects the reference set's generous analysis threshold, not only model failure.
- **The two systems against each label set.** DistilBERT agrees with the reference labels on 29 / 45 and with the blind labels on 24 / 45. The baseline agrees on 30 / 45 and 29 / 45. The fine-tuned model's macro-F1 gain partly comes from learning the reference set's analysis boundary.
- **The fine-tuned errors.** Of its 16 errors, the blind pass chose the model's label on 5 (`hn_50006780`, `hn_50036863`, `hn_50041348`, `hn_50052028`, `hn_50052200`). Those may be reference-label disagreements rather than clear model mistakes, though one of them, `hn_50006780`, was adjudicated and the reference label held. The blind pass chose the reference label on 7 errors, including `hn_50052549` and `hn_50042014`, which are therefore errors under both readings.

## Decision on corrections and retraining

I am **not** changing labels or retraining from this audit. There are four reasons:

1. **The evidence is AI versus AI.** The audit shows *where* the rules are applied inconsistently; it does not establish which label is correct. A human adjudication of the analysis boundary should come before any relabelling.
2. **A stricter reading needs new data, not relabelling.** Only 28 of the reference analysis comments survive the stricter blind reading. Relabelling would leave the class far below 100, so a corrected dataset needs new collection.
3. **Test integrity.** Editing test labels after seeing model results would turn the test set into a tuning set. The one clear test-label error, `hn_50042531`, stays as locked and is disclosed in the README.
4. **A corrected dataset is a separate experiment.** Any relabelled dataset will be trained and evaluated as a new experiment with a fresh, untouched test set, keeping the original results intact.

## Recommended next steps

- **Human adjudication.** A person adjudicates the 67 audited rows, starting with the 6 clear errors and the 31 reference-analysis rows.
- **Contrastive examples.** Two or three examples per boundary go into the annotation prompt. Two pairs matter most: several short reasons versus a developed chain, and one statistic versus evidence tied to a conclusion.
- **Length-matched training examples.** Short analysis and long reaction comments should be added so length stops predicting the label.
- **Real inter-annotator agreement.** The prepared 36-comment blind sheet gets completed by a second person to measure human agreement.
