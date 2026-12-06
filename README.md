# TakeMeter

## Portfolio overview

TakeMeter is a supervised NLP experiment and local Gradio application that classifies the reasoning quality of Hacker News comments. It compares a fine-tuned DistilBERT classifier with a zero-shot GPT-OSS baseline using the same locked test examples.

**[Demo (4:12)](https://drive.google.com/file/d/15D5aXjUnldICBgQcFbAYllkazDtHRWU0/view?usp=drivesdk)** · [Reproduce the experiment](#reproduction) · [Evaluation artifacts](artifacts/evaluation_results.json) · [Model release](https://github.com/WestK25/ai201-project3-takemeter/releases/tag/v1.0.0) · [Test evidence](evidence/pytest_results.json)

| Technical focus | Implementation |
| --- | --- |
| Dataset | 300 real comments, balanced across three labels; 210/45/45 stratified split with hashed manifests |
| Model selection | DistilBERT checkpoint selected by validation macro-F1 before test evaluation |
| Evaluation | Same 45 held-out comments for both models; per-class metrics, calibration, confusion matrices and error analysis |
| Reproducibility | Pinned dependencies, checksum-verified downloadable weights, recorded experiment artifacts |
| Verification | 56 passing tests in the saved report, plus a recorded interface smoke test |

### Results on the locked test set

| Model | Accuracy | Macro-F1 |
| --- | ---: | ---: |
| Zero-shot GPT-OSS-120B | 66.67% | 0.5894 |
| Fine-tuned DistilBERT | 64.44% | 0.6375 |

Macro-F1 improves by 0.0480 while accuracy falls by 2.22 percentage points. The fine-tuned model improves analysis recall from 13.33% to 80%; neither model is uniformly better.

```mermaid
flowchart LR
    A[HN API comments] --> B[Clean and annotate]
    B --> C[Locked split]
    C --> D[Train DistilBERT]
    D --> E[Select on validation]
    C --> F[Zero-shot baseline]
    E --> G[Same held-out test]
    F --> G
    G --> H[Metrics and error audit]
    E --> I[Gradio inference]
```

**Engineering trade-offs:** A blind AI re-labeling audit achieved only 61% agreement (kappa 0.4375); this is not human inter-annotator reliability. Train/test comments also share some stories, so the experiment does not establish unseen-story generalization. The sample is small and deliberately balanced. The application estimates discourse categories, not factual correctness.

**Stack:** Python · PyTorch · Hugging Face Transformers · scikit-learn · Groq · Gradio · pytest

**Development context:** AI-assisted coursework; [contribution and authorship record](HUMAN_REVIEW.md) distinguishes my project direction, evaluation requirements and recorded demo from agent implementation and audits. The numbers above come from saved evidence, not a new test run.

---

*The complete original project report follows, unchanged.*

## Project Overview

TakeMeter classifies how well a Hacker News comment supports its point. There are three labels: `analysis` (developed reasoning or evidence), `reasoned_opinion` (a position with at least one real reason) and `reaction` (judgment, emotion or snark with little support). The project covers:
- a 300-comment dataset collected from the official Hacker News API;
- DistilBERT fine-tuned locally on Apple Silicon;
- a zero-shot Groq baseline scored on the same locked test set;
- a working Gradio interface.

**Results.** Fine-tuned DistilBERT reached **64.44%** accuracy and **0.6375** macro-F1. The baseline reached 66.67% accuracy but only 0.5894 macro-F1, because it rarely predicted analysis. The result is mixed, and I report it that way.

**Annotation audit.** A second-pass audit then showed why the middle of the scale is hard. A blind re-label agreed with the reference labels on only 28 of 100 analysis comments. That suggests part of the analysis class reflects a more generous threshold than my written definition.

**How the work was split.** I directed the project from problem definition to evaluation. I chose the community and approved the taxonomy and its decision rules. I required real source data, a test set locked before training and used once, a baseline scored on the same comments, and evidence for every reported number. AI coding agents did the implementation and audits under that direction, and [AI Usage](#ai-usage) separates their work from mine.

## Community Choice

I chose Hacker News because it is public, text-heavy, technically varied, and relevant to my AI/Computer Engineering interests. It includes detailed explanations, personal experiences, and unsupported reactions. I used the [official Firebase API](https://github.com/HackerNews/API), with source item IDs, story IDs, URLs, and cached raw responses. This is a small collected snapshot, not a representative survey of the whole community.

## Label Taxonomy

**`analysis`:** A post/comment that develops a claim through multiple connected reasons, a concrete mechanism or tradeoff, or specific externally checkable evidence, so a reader can follow how the support leads to the conclusion.

**`reasoned_opinion`:** A post/comment that states a judgment or position and gives at least one meaningful supporting reason, example, or personal experience, but does not develop the support deeply enough to count as full analysis.

**`reaction`:** A post/comment whose main function is approval, disapproval, prediction, emotional response, joke, snark, or unsupported judgment, with little or no substantive reasoning offered.

These examples are synthetic illustrations, kept outside the real dataset:

| Label | Synthetic planning example 1 | Synthetic planning example 2 |
| --- | --- | --- |
| analysis | Caching reduces repeated database reads, but several writers make invalidation harder. A short TTL limits staleness at the cost of more misses. | Moving a compiler pass earlier removes branches before register allocation, reducing live ranges and spills. |
| reasoned_opinion | I prefer this editor because its shortcuts are easier for me to remember. | I would avoid that host; my small site went down twice last week. |
| reaction | This launch is a complete disaster. | Finally, something useful! |

## Hardest Label Boundary

The hardest boundary is one meaningful reason versus developed analysis. I use an explicit mechanism, connected reasoning, tradeoff, or evidence tied to a conclusion for analysis. One brief supporting reason or experience is reasoned_opinion. An unsupported judgment, joke, or emotional response is reaction. I classify the author's contribution, not reasoning they quote. Length, technical vocabulary, a link alone, and factual correctness do not determine the label. Pure information-seeking questions and fragments without a fitting discourse function were excluded.

## Dataset

I collected 953 usable candidate comments from 32 stories through top, best, Ask HN, and Show HN feeds. The final CSV contains **300 real comments**, with **100 analysis, 100 reasoned_opinion, and 100 reaction** examples: 33.33% each. It includes **50 hard cases**. I removed dead/deleted comments, cleaned HTML/entities/whitespace, and checked duplicate IDs and normalized text. The collector found no exact duplicates to remove in this run; the final dataset has none.

I used Qwen through Groq for 170 initial annotations and Codex for another 206 after an API limit interrupted annotation. Codex inspected 36 real pilot comments before the full pass and reviewed 86 comments in total, recording 26 label corrections. Of the 300 selected rows, 144 began with Qwen labels and 156 with Codex labels; all 300 are disclosed as AI-assisted. Codex retained 79 reviewed examples and filled each class to 100 with seed-42 sampling. I did not relabel comments merely to fill a quota. [Annotation audit](evidence/annotation_audit.md), [provenance](evidence/annotation_provenance.json), and [full labeled CSV](data/labeled_posts.csv) preserve this process.

I have not completed a personal row-by-row review of the 376 AI-assisted annotations. The 300 released labels remain the references for the original experiment. The balanced 100/100/100 sample is a design choice, not the community's natural mix, and deliberately retaining reviewed cases affects its composition.

The locked stratified seed-42 split is **210 train / 45 validation / 45 test**, with 70/15/15 examples per class. IDs and SHA-256 hashes are in [the manifest](artifacts/split_manifest.json). There is no row overlap, but 24 stories appear in both train and test, so this evaluates held-out comments rather than unseen-story generalization.

### Second-pass annotation audit

I wanted to know whether the labels apply my written rules consistently, so I had Claude carry out a blind second pass:
1. **Blind re-label.** Claude re-labelled all 300 comments using only the comment text and the annotation rules. It never saw the reference labels.
2. **Adjudication.** It then adjudicated 67 of the disagreements against the written definitions.

Both passes are AI, so this measures consistency with the rules, not human agreement. The [audit report](evidence/annotation_quality_audit.md) has the full method, and [adjudication.json](evidence/annotation_crosscheck/adjudication.json) lists every adjudicated row.

- **Overall agreement.** 183/300 (61.00%), Cohen's κ 0.4375.
- **Reaction is stable; analysis is not.** The blind pass agreed on 88/100 reaction comments but only 28/100 analysis comments. It moved 63 analysis comments to reasoned_opinion. Only 5 disagreements jump directly between analysis and reaction.
- **Adjudication.** Of 31 adjudicated comments labelled analysis, 5 kept analysis and 20 fit reasoned_opinion better. The reference pass tends to treat several short, unconnected reasons, one statistic or a link as analysis, which the written rules do not allow. 6 of the 67 rows are clear errors (5 in the reference labels, one of them the test comment `hn_50042531`). The rest are boundary judgments.
- **No duplicates or leakage.** There are no duplicate IDs, no exact or near-duplicate texts, and no 8-word span shared across splits. The dataset hash still matches the locked split manifest.
- **Length tracks the labels.** Median length is 73 words for analysis, 34 for reasoned_opinion and 16 for reaction, so a model can partly learn length instead of support.

**Why I did not change labels or retrain.** I changed no label and did not retrain, for three reasons:
- The disagreements are AI-versus-AI judgments. They show where human adjudication is needed, not which label is right.
- Applying the stricter reading would shrink the analysis class enough to require new collection, not just relabelling.
- Editing test labels after seeing results would invalidate the evaluation.

Any corrected dataset will be a separate experiment with a fresh, untouched test set.

## Difficult Annotation Cases

These real boundary cases were identified with AI assistance. Each shows how the author-contribution rule decides the label.

### hn_50052496: `reaction`

OP isn't just making a straw man argument, they're making the entire straw family. > Those defending the poor performance of vibe coded apps have parroted the famous lines AI guys used in the past - “It is only days old” and “this is the worst it gets”. They make the mistake of equating human app development time with generative AI development time (hundreds of times faster). A vibe coded app is, in human hours, not only a few days old but closer to two or three years old. If a brush engine or transform tool works badly after the human equivalent of three years of development that is a demonstration of bad planning or an AI model not doing a good job. I legitimately cannot parse the logic behind this argument.

AI-assisted annotation decision: The long reasoning belongs to the quoted opponent; the author adds ridicule and says the logic is unparseable. [Source](https://news.ycombinator.com/item?id=50052496).
### hn_50052518: `reasoned_opinion`

Can I introduce you to iframes? Clunky but they do exactly what you are asking for.

AI-assisted annotation decision: The recommendation includes a brief functional reason and a clunkiness caveat, without a mechanism. [Source](https://news.ycombinator.com/item?id=50052518).
### hn_50049573: `analysis`

It’s a question of entropy. If your device is unusual in detectable ways, then the fingerprint has high entropy. But on my iPhone I suspect most of the things being fingerprinted are the same. How many other people get “smug koala”?

AI-assisted annotation decision: A mechanism links detectability, entropy and shared iPhone properties to fingerprint uniqueness. [Source](https://news.ycombinator.com/item?id=50049573).

The second-pass audit agrees with the first two decisions. `hn_50049573` is genuinely two-sided: both the blind pass and the adjudication read its single entropy mechanism as one meaningful reason (reasoned_opinion) rather than developed analysis. That is exactly the boundary this section illustrates.

## Fine-Tuning Pipeline

I fine-tuned **distilbert-base-uncased** locally on an Apple Silicon Mac with **8 GB unified memory**, Python 3.12, PyTorch 2.8.0, and **Apple MPS**. I used learning rate **2e-05**, AdamW weight decay **0.01**, microbatch **4**, **4** accumulation steps (effective batch **16**), 10% warmup, gradient clipping at 1.0, and a 256-token limit. All model layers were trainable. Learning rate 2e-5 and weight decay 0.01 are conventional starting values for fine-tuning BERT-family models on small datasets; they were kept fixed rather than searched, because a 45-comment validation set is too small to compare many settings reliably. The 256-token limit bounds memory on this Mac while truncating only 8 of the 210 training comments.

I chose a small microbatch with gradient checkpointing to fit this Mac. My first dynamic-padding attempt ran out of MPS memory after three epochs. I preserved it as a failed run and repeated the optimization with fixed padding and cache cleanup. The completed run stopped after **9 epochs** with patience 3; **epoch 6** had the best validation macro-F1, **0.6405**. I selected and locked that checkpoint before inspecting test predictions. I did not tune on the test set. 8 training examples and 2 test examples were truncated. [Training configuration](artifacts/training_config.json), [history](artifacts/training_history.json), [selection lock](artifacts/model_selection.json), and [recovery notes](evidence/recovery.md) record the actual run.

The successful run took 149.0 seconds for its training/validation loop. I retained only its best checkpoint, plus the earlier failed-run checkpoint for recovery evidence. The selected model is distributed as a checksum-verified GitHub release asset, not a large Git blob.

## Zero-Shot Baseline

The assignment specified `meta-llama/llama-4-scout-17b-16e-instruct`. I first attempted that exact model through Groq. The account returned **HTTP 404 / model_not_found**. [Sanitized verification](evidence/scout_verification.json) preserves the actual response; [Groq's deprecation documentation](https://console.groq.com/docs/deprecations) lists its July 17, 2026 retirement and replacement. I therefore used **openai/gpt-oss-120b**, not invented Scout results.

My [exact prompt](prompts/baseline_prompt.txt) contains only the taxonomy and strict output instructions, with no examples. I sent comment text without gold labels, used temperature 0 and low reasoning effort, parsed responses strictly, paced requests after a rate limit, and preserved sanitized response evidence. Both systems used the **same 45 locked test IDs in the same order**. See [baseline run](evidence/baseline_run.json).

## Evaluation Results

| Model | Accuracy | Macro precision | Macro recall | Macro-F1 |
| --- | --- | --- | --- | --- |
| Groq openai/gpt-oss-120b | 66.67% | 0.7670 | 0.6667 | 0.5894 |
| Fine-tuned DistilBERT | 64.44% | 0.6330 | 0.6444 | 0.6375 |

Fine-tuning changed accuracy by **-2.22 percentage points** and macro-F1 by **+0.0480**. DistilBERT got **29/45** correct; the baseline got **30/45**. I improved balance across class F1 scores while losing one correct prediction overall. The baseline rarely selected analysis: its analysis recall was 2/15, versus 12/15 for DistilBERT. These small-sample differences do not establish statistical superiority.

**The annotation audit changes how I read that gap.**
- The baseline missed 13 of the test comments labelled analysis, and the blind re-label also called 9 of those 13 reasoned_opinion. Part of the baseline's low analysis recall therefore reflects the reference set's generous analysis threshold, not only model failure.
- Measured against the blind labels instead of the reference labels, the baseline agrees on 29/45 test comments and DistilBERT on 24/45. The fine-tuned model's macro-F1 gain partly comes from learning the reference set's boundary.

This is a sensitivity check only. The reported metrics use the locked reference labels.

My predeclared accuracy >=0.70, macro-F1 >=0.68, and every-class F1 >=0.55 targets were **not met**. Dataset balance and the confidence-ordering target were met. I report the misses rather than revising the targets or test labels after seeing results. [Full comparison](artifacts/evaluation_results.json).

## Per-Class Metrics

| Model | Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- | --- |
| Baseline | analysis | 1.0000 | 0.1333 | 0.2353 | 15 |
| Baseline | reasoned_opinion | 0.6190 | 0.8667 | 0.7222 | 15 |
| Baseline | reaction | 0.6818 | 1.0000 | 0.8108 | 15 |
| Fine-tuned | analysis | 0.7500 | 0.8000 | 0.7742 | 15 |
| Fine-tuned | reasoned_opinion | 0.4615 | 0.4000 | 0.4286 | 15 |
| Fine-tuned | reaction | 0.6875 | 0.7333 | 0.7097 | 15 |

## Confusion Matrix

Rows are reference labels and columns are predictions. Counts sum to 45.

| Gold / predicted | analysis | reasoned_opinion | reaction |
| --- | --- | --- | --- |
| analysis | 12 | 3 | 0 |
| reasoned_opinion | 4 | 6 | 5 |
| reaction | 0 | 4 | 11 |

![Fine-tuned confusion matrix](confusion_matrix.png)

## Error Analysis

I used Codex to inspect all **16 real wrong predictions** and draft the interpretations below. They are hypotheses about failure, not measurements of the model's internal causes. [All errors](artifacts/errors.csv) and the [detailed report](evidence/error_analysis.md) preserve the complete evidence.

The blind re-label chose the model's label on 5 of the 16 errors, including `hn_50052200` below. Some of these "errors" may be disagreements with the reference label rather than clear model mistakes, although one of them, `hn_50006780`, was adjudicated and the reference label held. `hn_50052549` and `hn_50042014` are errors under both annotation passes.

### hn_50052200

Along those same lines, I still don't really understand why so many people call it 110v and 220v when the US hasn't been those voltages for around 100 years and it's been 120v and 240v for about 60 years (it was gradually stepped up the voltage starting in the 1930s).

Reference **analysis**; predicted **reasoned_opinion**; confidence **0.5951**.

Probabilities: analysis=0.2873, reasoned_opinion=0.5951, reaction=0.1177.

The author challenges the 110/220-volt terminology using specific historical voltage levels and an approximate timeline. That checkable evidence is explicitly tied to the conclusion, which meets analysis even in one paragraph; the classifier does not verify whether the history is true.

A plausible explanation is that the opening expression of confusion and the short, conversational wording may have outweighed the dates and evidence. The probabilities show uncertainty rather than a decisive rejection of analysis.

A next step would be to add training examples of concise evidence-backed claims, paired with similarly short unsupported claims, and have people independently review the evidence-versus-opinion boundary.

### hn_50042014

I am happy with my Poco F3 with lineageos. Also converted my moms phone, and works better for sure than that chinese crap bloat

Reference **reasoned_opinion**; predicted **reaction**; confidence **0.5865**.

Probabilities: analysis=0.0436, reasoned_opinion=0.3699, reaction=0.5865.

The recommendation is supported by the author’s own phone use and experience converting a family member’s phone, including a brief performance comparison. That is a meaningful personal reason without an extended mechanism, so the reference is reasoned_opinion.

A plausible explanation is that the emotive closing language and positive opening may have led the model to emphasize sentiment over the supporting experience. This is a hypothesis from the text, not an attribution measurement.

A next step would be to add examples that keep personal experience constant while varying positive, negative, and neutral wording, then validate whether the model relies less on sentiment.

### hn_50048156

My interpretation of this is something like: if LLMs are to be mega useful token counts need to increase by many orders of magnitude -> broad adoption (and spending) would require token costs to drop by many orders of magnitude -> before the common folk get mega useful tools existing GPUs will be worthless

Reference **analysis**; predicted **reasoned_opinion**; confidence **0.4969**.

Probabilities: analysis=0.4228, reasoned_opinion=0.4969, reaction=0.0802.

The comment explicitly links usefulness to larger token volumes, broad adoption to lower token prices, and those economics to the claimed obsolescence of current GPUs. Multiple connected causal steps meet analysis even though the prediction is speculative.

A plausible explanation is that the hedged opening and compact arrow notation may have made the model treat the causal chain as a loosely supported opinion. Confidence is low enough that this is a useful borderline example.

A next step would be to add compact causal-chain examples in both prose and arrow notation, with counterexamples that merely list opinions, and compare them on a new validation set.

### hn_50052549

> And when it comes to customer support things become even sadder looking. One or two guys in a Discord chatroom cannot support a global user base, especially when those two guys are hunting for underage children to speak to on Discord (yes, I have seen what vibe coders do). > Instead of hurling hate speech and bile at thousands of software engineers who lead innovation at large companies (Adobe, Autodesk, Maxxon, Celsys, and others), show them some gratitude for their efforts. They are the engineers who innovate and everyone else follows. Just because they work at a big company doesn't mean they are committing human rights abuses. We have a generation brainwashed by envy and hate instead of urging everyone to be greater and bigger. I mean okay vibe coded photoshop clones is one thing but arguing your enemies are pedos and you're good guys that deserve all the gratitude in the world is not a great way to make an argument. There are many good valid points in the whole insanity of the whole trend imo but this article drifts a LOT.

Reference **reasoned_opinion**; predicted **analysis**; confidence **0.8636**.

Probabilities: analysis=0.8636, reasoned_opinion=0.1036, reaction=0.0327.

The long initial passages are quotations. The author’s own contribution judges the article’s argumentative style, explains that accusation and self-praise weaken it, and briefly acknowledges valid points. That support is meaningful but not deeply developed, so the reference label stays reasoned_opinion under the author-contribution rule.

A plausible explanation is that quoted length and argumentative vocabulary may have inflated the model’s estimate of reasoning depth. The 0.86 confidence makes this a clear overconfident boundary error; this single prediction cannot prove that quotes caused it.

A next step would be to preserve quotation boundaries in preprocessing and add contrastive quote-heavy examples labeled by the author’s contribution. Any new preprocessing would need a new train/validation experiment and a fresh untouched test set.

## Systematic Error Pattern

The clearest pattern in the counts was the middle class: **9/15 reasoned_opinion comments were wrong**, accounting for **9/16 errors (56.25%)**. Five went to reaction and four to analysis. Both directions matter: the model can ignore a brief reason or overestimate its depth. Every wrong prediction crosses a boundary involving reasoned_opinion; there are no direct analysis/reaction confusions in this test set.

| Gold → prediction | Count | Share of all errors |
| --- | --- | --- |
| reasoned_opinion → reaction | 5 | 31.25% |
| reaction → reasoned_opinion | 4 | 25.00% |
| reasoned_opinion → analysis | 4 | 25.00% |
| analysis → reasoned_opinion | 3 | 18.75% |

The [error report](evidence/error_analysis.json) also quantifies length, quotation, and difficulty groups. These exploratory patterns come from 45 examples and are not causal claims. The next step would be to collect independently reviewed middle-class and quote-heavy examples, then use a new untouched test set for any revised model.

Codex's error review also flagged a plausible reference-label issue: `hn_50041348` praises a guide and reports a concrete working 500 MB model, yet its locked label is reaction. Reasoned_opinion is defensible under the personal-example rule, and the blind re-label also chose reasoned_opinion. The locked labels and reported metrics were left unchanged, and the comment is flagged for human adjudication. This is a limitation of the AI-assisted reference set, not proof that every disagreement is a model error.

## Confidence Calibration

I used five fixed softmax-confidence bins, without fitting a temperature on test data. ECE is **0.0648**; mean confidence is **0.6496**, compared with accuracy **0.6444**. The higher-confidence half scored **78.26%**, versus **50.00%** for the lower half. Confidence has useful ordering here, but bin accuracy is not strictly increasing: the highest bin has only three examples and one is wrong. The small sample cannot establish dependable calibration.

| Confidence bin | Count | Mean confidence | Accuracy | Accuracy − confidence |
| --- | --- | --- | --- | --- |
| [0.00, 0.40) | 0 | empty | empty | empty |
| [0.40, 0.55) | 13 | 0.4970 | 0.4615 | -0.0354 |
| [0.55, 0.70) | 17 | 0.6269 | 0.7059 | 0.0790 |
| [0.70, 0.85) | 12 | 0.7913 | 0.7500 | -0.0413 |
| [0.85, 1.00] | 3 | 0.8731 | 0.6667 | -0.2064 |

![Reliability plot](calibration_plot.png)

I saved [per-example confidence/correctness](artifacts/calibration_raw.csv), [full probabilities](artifacts/finetuned_predictions.csv), [bins](artifacts/calibration.csv), and [ECE](artifacts/calibration.json). The signed table gap is accuracy minus mean confidence; ECE weights its absolute value by bin count.

## Sample Classifications

I reran these exact real comments using the current selected checkpoint. Full text, source links, reference notes, probabilities, and current-model hashes are in [demo_examples.json](data/demo_examples.json).

| Real comment ID | Reference | Prediction | Confidence | Correct |
| --- | --- | --- | --- | --- |
| hn_50042531 | analysis | analysis | 0.5270 | True |
| hn_50046210 | reasoned_opinion | reasoned_opinion | 0.4904 | True |
| hn_50009901 | reaction | reaction | 0.8149 | True |
| hn_50052200 | analysis | reasoned_opinion | 0.5951 | False |

**Why one correct prediction worked.** `hn_50009901` ("You are a decent person. Bravo.") is pure approval with no reason, example, or evidence, which is exactly the reaction definition. The model put 0.8149 on reaction, 0.1470 on reasoned_opinion and 0.0382 on analysis, its most confident call among these samples. Nothing in the text resembles the support the other two labels require, so the middle-class ambiguity behind most errors does not arise. Both annotation passes agree on reaction.

`hn_50042531` matches its reference label, but it is a weak example of analysis. The model was only 0.5270 confident, with 0.3429 on reasoned_opinion. The annotation audit judged its reference label a clear error: one traffic statistic and a link, with no stated conclusion, fit exclude better than analysis.

A stronger correct analysis prediction is the test comment `hn_50051458` (analysis 0.8815, reasoned_opinion 0.0872, reaction 0.0313). It explains that a hologram records phase as well as intensity, then derives the "3D picture" property as a consequence of re-emitting the same light. That is a mechanism tied to a conclusion, and the reference label, the blind re-label and the model all agree.

These readings compare outputs with the taxonomy; they do not measure which tokens drove each prediction.

## What the Model Learned vs What I Intended

My goal was reasoning depth, not sentiment, topic, length, or truth. The confusion matrix suggests the model learned a useful separation between substantial analysis and unsupported reaction, but not a stable middle boundary. The concise historical-evidence error and the quote-heavy overconfident error show why surface form can still interfere.

The annotation audit points to two specific gaps between what I intended and what the training data taught:
- The reference analysis class is broader than my written definition.
- Comment length tracks the labels closely (median 73, 34 and 16 words).

Part of what the model learned may therefore be "long, multi-claim comment" rather than "developed support". That interpretation remains a hypothesis; I did not run causal attribution experiments.

Two things would give stronger evidence than optimizing this small test set:
- length-matched contrast examples and a human-adjudicated analysis boundary;
- a story-disjoint evaluation.

## Deployed Interface

I implemented and locally deployed `app.py` with Gradio. It accepts a new comment and shows the predicted label, softmax confidence, all three probabilities, and a truncation notice. Empty input produces a clear error. The interface classifies wording and does not fact-check it.

Codex launched the real HTTP server, exercised its prediction endpoint on the four current-model demo examples, checked empty-input handling, and stopped it cleanly. [Smoke-test evidence](evidence/interface_smoke_test.json) records the results. This is a tested local deployment, not a hosted public endpoint.

```bash
# Run from the root of the TakeMeter checkout.
source .venv/bin/activate
python app.py
```

Open **http://127.0.0.1:7860**. I stop the app with Ctrl+C when finished.

## Inter-Annotator Reliability

I built the infrastructure for a human agreement study:
- a stratified sample of 36 comments;
- a blind labelling sheet that hides my reference labels;
- [instructions](INTER_ANNOTATOR_INSTRUCTIONS.md) for the second annotator;
- `scripts/compute_agreement.py`, which computes agreement, Cohen's kappa and disagreement patterns, and refuses to run on an incomplete sheet.

This submission reports no second-person labels, so I do not claim a human agreement score. The AI cross-check in the dataset section measures consistency with the written rules, not agreement between people.

## AI Usage

I directed the project and set the constraints the AI agents worked under:
- Hacker News as the community, and the three-label taxonomy;
- real source data with traceable IDs;
- predeclared success targets;
- a test set locked before training and used once;
- the same 45 test comments for both systems;
- evidence for every reported number.

I also asked Codex to recover the build after a storage failure interrupted it. AI agents did most of the implementation within those constraints.

I recorded the [demo](#demo-video) myself. I ran the Gradio app locally, classified four real comments and explained what the model got right and wrong, including its incorrect `reaction` call on the Poco F3 comment. I also presented the mixed comparison with the baseline.

**Codex (OpenAI)** wrote the collection, annotation, training, evaluation and interface code, ran the experiments, and drafted much of the documentation. Three specific uses:
1. **Boundary stress tests and a pilot.** Codex produced synthetic boundary stress tests and ran a 36-comment real pilot. The resulting rule judges the author's own reasoning rather than quoted text, and excludes pure information requests.
2. **Annotation assistance.** Qwen (via Groq) and Codex supplied the initial labels. Codex's full-text audit then changed 26 labels, keeping the reasons.
3. **Error-pattern analysis.** The retained finding is backed by the 9/15 reasoned_opinion failure count. Mechanism explanations stay explicitly tentative.

**Claude (Anthropic)** audited the finished project:
- re-derived every reported metric, both confusion matrices and the ECE from the raw prediction files;
- confirmed that both systems scored the same 45 test IDs in the same order;
- reran the saved checkpoint on the demo comments (for example, `hn_50009901` → reaction, 0.8149);
- ran the blind annotation cross-check and adjudication described under Dataset;
- corrected the documentation. Some AI-drafted error interpretations had been written as my own conclusions, and the audit found that `hn_50042531` was a weak example of analysis;
- checked the recording using on-device transcription and frame review. Three displayed scores matched predictions on the stored comments to four decimal places.

**ChatGPT (OpenAI)** checked the uploaded recording's frames and audio track and added its link to this README.

The decisions that shaped the results were mine:
- **Keeping the locked test set.** I kept the locked test labels unchanged after the audit flagged disagreements. Editing them after seeing the results would have turned the test set into a tuning set.
- **Reporting the mixed result.** I reported the comparison as mixed instead of revising the success targets.
- **The baseline model.** When the specified Scout model returned `model_not_found`, I used Groq's documented replacement and kept the real error response, rather than switching providers or estimating Scout's results.

All 300 released labels are AI-assisted reference labels. [HUMAN_REVIEW.md](HUMAN_REVIEW.md) records how the work was divided, area by area. The most valuable improvement to this dataset would be human adjudication of the analysis boundary, starting with the five clear reference-label errors the audit found.

## Spec Reflection

The spec helped me separate planning, data, training, and evidence: I committed planning in `b9d7330` before committing the final dataset in `1c1103d`, then locked splits and checkpoint selection before final testing. The numerical confusion matrix and real error requirement kept the report grounded in actual outputs.

My clearest divergence is the unavailable Scout model; I retained the account's real error and used Groq's documented replacement. I also adjusted microbatching and padding after memory failures, while keeping validation-only selection.

My results missed the initial quality targets, and the annotation audit suggests that my analysis definition was applied more generously than written. I would rather document those limitations than present a stronger classifier than the evidence supports.

If I repeated the project, I would change two things before the full annotation pass:
- put two or three contrastive examples per boundary directly into the annotation prompt;
- have a person label a calibration batch first.

The audit suggests that the written definition alone did not pin down what "developed" support means.

## Reproduction

From an existing checkout with the saved model, I activate `.venv` and run `python app.py`. The repository and the [v1.0.0 model release](https://github.com/WestK25/ai201-project3-takemeter/releases/tag/v1.0.0) are public, so a fresh checkout needs no GitHub login. `scripts/download_model.py` fetches the release asset over HTTPS and verifies the archive and every model file against `artifacts/model_release.json` before installing it.

For a fresh Python 3.12 checkout:

```bash
git clone https://github.com/WestK25/ai201-project3-takemeter.git
cd ai201-project3-takemeter
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python scripts/download_model.py  # public release asset, checksum-verified
python scripts/create_splits.py  # verifies the locked splits when they already exist
python -m pytest -q
python app.py
```

To repeat the artifact-producing checks in a disposable checkout, I run three scripts:
- `python scripts/validate_dataset.py`;
- `python scripts/smoke_test_interface.py`, which starts and stops the web server and records four real predictions;
- `python scripts/audit_annotation_quality.py`, which recomputes the annotation audit from the committed blind labels and adjudications.

For a fresh Groq baseline, I put `GROQ_API_KEY` in my ignored `.env`, preserve the committed response cache as evidence, and run `python scripts/probe_groq.py` followed by `python scripts/run_baseline.py`. Existing responses are reused only when model, prompt hash, and test hash match. To make new API calls for the same experiment, I first move `evidence/baseline_responses` to a separate backup outside the working tree. A different available model is a new experiment, not the recorded Scout-fallback result.

To independently repeat training, I use a disposable copy of the checkout, preserve the committed reference artifacts, remove only that copy's `artifacts/model_selection.json`, `artifacts/finetuned_predictions.csv`, `artifacts/training_runs`, and `models/takemeter`, then run:

```bash
python scripts/train.py --run-name reproduced --epochs 10 --batch-size 4 --accumulation-steps 4
python scripts/select_model.py
python scripts/evaluate_model.py
```

That is a replication with fixed hyperparameters, not permission to tune on already published test results. Small numerical differences across hardware and library versions are possible. I do not overwrite the original final run. Core dependencies are pinned in `requirements.txt`; the complete tested environment is in `requirements-lock.txt`. The local `.nosync` layout protects disposable runtime files from iCloud eviction; conventional paths are symlinks on this Mac, and those symlinks are ignored by Git.

## Demo Video

[Watch the TakeMeter demonstration (4:12)](https://drive.google.com/file/d/15D5aXjUnldICBgQcFbAYllkazDtHRWU0/view?usp=drivesdk)

I recorded this walkthrough myself. I introduce the three labels, the fine-tuned DistilBERT model and the 300-comment Hacker News dataset. Then I run four real comments through the local Gradio app:

| Comment | Prediction on screen | Confidence on screen | Reference label |
| --- | --- | --- | --- |
| "You are a decent person. Bravo." (`hn_50009901`) | reaction | 0.8149 | reaction |
| Historic-laundromat comment (`hn_50046210`) | reasoned_opinion | 0.4904 | reasoned_opinion |
| Holography explanation (`hn_50051458`) | analysis | 0.8775 | analysis |
| Poco F3 / LineageOS comment (`hn_50042014`) | reaction | 0.5865 | reasoned_opinion |

I explain why the holography prediction is correct: the comment states a mechanism and derives its conclusion from it. I also explain why the Poco F3 prediction is wrong. Personal experience supports the opinion, but the emotive wording appears to pull the model toward reaction. I then walk through the baseline comparison and the confusion matrix, and close with the limitations and how I used AI tools.

For the holography example, the recording shows 0.8775 and the saved CSV text produces 0.8815. Both predict analysis. The reason for the small difference is unverified.

## Repository Structure

| Path | Purpose |
|---|---|
| `planning.md` | Pre-data plan, taxonomy, success targets, and pre-implementation stretch plan |
| `data/labeled_posts.csv`, `data/raw/` | Complete real dataset and source snapshots |
| `data/splits/`, `artifacts/split_manifest.json` | Locked train, validation, and test partitions |
| `prompts/` | Annotation and exact zero-shot prompts |
| `scripts/`, `takemeter/` | Reproducible collection, validation, training, evaluation, inference, and audits |
| `artifacts/` | Actual predictions, metrics, calibration, selection, and release checksums |
| `evidence/` | API responses, annotation reviews, the blind annotation cross-check, recovery notes, and test results |
| `app.py`, `data/demo_examples.json` | Tested local interface and actual-model examples |
| `tests/` | Data, parsing, leakage, metrics, inference, calibration, agreement, and security checks |
| `models/` (ignored) | Saved checkpoints supplied separately as a release asset |

## Security / Secrets

I keep the Groq key only in ignored `.env` with mode 600 on this Mac. `.env.example` contains a blank variable, not a key. I exclude environments, model weights, caches, recovery placeholders, and local symlinks from Git. The secret scanner checks tracked files and reachable Git-history blobs, including a comparison against the local key without printing it. [Secret-scan evidence](evidence/secret_scan.json) and [test results](evidence/pytest_results.json) record actual checks. I do not upload credentials or virtual environments with the model release.
