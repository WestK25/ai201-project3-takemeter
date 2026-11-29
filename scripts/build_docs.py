"""Render student-facing reports from verified artifacts, not hand-copied metrics."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import pandas as pd
from takemeter.common import ROOT, LABELS, TAXONOMY


def load(name): return json.loads((ROOT/name).read_text())
def percent(x): return f'{x:.2%}'
def cell(text): return str(text).replace('|', '&#124;').replace('\n', ' ')
def table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |', '| '+' | '.join(['---']*len(headers))+' |'] + ['| '+' | '.join(cell(x) for x in row)+' |' for row in rows])


def main():
    score=load('artifacts/evaluation_results.json'); f=score['fine_tuned']; b=score['baseline']
    config=load('artifacts/training_config.json'); cal=load('artifacts/calibration.json')
    audit=load('evidence/annotation_audit.json'); err=load('evidence/error_analysis.json')
    demo=load('data/demo_examples.json'); splits=load('artifacts/split_manifest.json')
    qa=load('evidence/annotation_quality_audit.json'); xc=qa['blind_crosscheck']; ad=qa['adjudication']; dc=qa['deterministic_checks']
    words=dc['median_words_by_label']; clear_ref=[e for e in ad['clear_errors'] if e['verdict']!='reference_supported']
    ts=qa['test_sensitivity']; preds=pd.read_csv(ROOT/'artifacts/finetuned_predictions.csv').set_index('id')
    def probs(i): return {k: preds.loc[i, 'prob_'+k] for k in LABELS}
    p_bravo, p_traffic, p_holo = probs('hn_50009901'), probs('hn_50042531'), probs('hn_50051458')
    blind_ro_on_missed = ts['blind_labels_on_baseline_missed_analysis'].get('reasoned_opinion', 0)
    sided_with_model = ts['finetuned_errors_where_blind_matches_prediction']
    data=pd.read_csv(ROOT/'data/labeled_posts.csv').set_index('id')
    taxonomy='\n\n'.join(f'**`{name}`:** {definition}' for name,definition in TAXONOMY.items())
    examples=table(['Label', 'Synthetic planning example 1', 'Synthetic planning example 2'],[
        ['analysis','Caching reduces repeated database reads, but several writers make invalidation harder. A short TTL limits staleness at the cost of more misses.','Moving a compiler pass earlier removes branches before register allocation, reducing live ranges and spills.'],
        ['reasoned_opinion','I prefer this editor because its shortcuts are easier for me to remember.','I would avoid that host; my small site went down twice last week.'],
        ['reaction','This launch is a complete disaster.','Finally, something useful!']])
    difficult=[]
    for item in ['hn_50052496','hn_50052518','hn_50049573']:
        row=data.loc[item]
        difficult.append(f"### {item}: `{row.label}`\n\n{row.text}\n\nAI-assisted annotation decision: {row.notes} [Source]({row.source_url}).")
    metrics=table(['Model','Accuracy','Macro precision','Macro recall','Macro-F1'],[[name,percent(m['accuracy']),f"{m['macro_precision']:.4f}",f"{m['macro_recall']:.4f}",f"{m['macro_f1']:.4f}"] for name,m in [('Groq '+b['model'],b),('Fine-tuned DistilBERT',f)]])
    perclass=table(['Model','Class','Precision','Recall','F1','Support'],[[name,label,f"{m['per_class'][label]['precision']:.4f}",f"{m['per_class'][label]['recall']:.4f}",f"{m['per_class'][label]['f1-score']:.4f}",int(m['per_class'][label]['support'])] for name,m in [('Baseline',b),('Fine-tuned',f)] for label in LABELS])
    confusion=table(['Gold / predicted',*LABELS],[[label,*row] for label,row in zip(LABELS,f['confusion_matrix'])])
    calibration=table(['Confidence bin','Count','Mean confidence','Accuracy','Accuracy − confidence'],[[f"[{r['lower']:.2f}, {r['upper']:.2f}{']' if r['upper']==1 else ')'}",r['count'],*[f'{r[k]:.4f}' if r[k] is not None else 'empty' for k in ['mean_confidence','accuracy','gap']]] for r in cal['bins']])
    cases='\n\n'.join(f"### {c['id']}\n\n{c['text']}\n\nReference **{c['gold_label']}**; predicted **{c['predicted_label']}**; confidence **{c['confidence']:.4f}**.\n\nProbabilities: "+', '.join(f"{k}={v:.4f}" for k,v in c['probabilities'].items())+f".\n\n{c['gold_reason']}\n\n{c['failure_hypothesis']}\n\n{c['improvement']}" for c in err['cases'])
    pairs=table(['Gold → prediction','Count','Share of all errors'],[[p['gold_label']+' → '+p['predicted_label'],p['count'],percent(p['fraction_of_all_errors'])] for p in err['confusion_pairs']])
    samples=table(['Real comment ID','Reference','Prediction','Confidence','Correct'],[[d['id'],d['gold_label'],d['predicted_label'],f"{d['confidence']:.4f}",d['correct']] for d in demo])
    readme=f"""# TakeMeter

## Project Overview

TakeMeter classifies how well a Hacker News comment supports its point. There are three labels: `analysis` (developed reasoning or evidence), `reasoned_opinion` (a position with at least one real reason) and `reaction` (judgment, emotion or snark with little support). The project covers:
- a 300-comment dataset collected from the official Hacker News API;
- DistilBERT fine-tuned locally on Apple Silicon;
- a zero-shot Groq baseline scored on the same locked test set;
- a working Gradio interface.

**Results.** Fine-tuned DistilBERT reached **{percent(f['accuracy'])}** accuracy and **{f['macro_f1']:.4f}** macro-F1. The baseline reached {percent(b['accuracy'])} accuracy but only {b['macro_f1']:.4f} macro-F1, because it rarely predicted analysis. The result is mixed, and I report it that way.

**Annotation audit.** A second-pass audit then showed why the middle of the scale is hard. A blind re-label agreed with the reference labels on only {xc['per_reference_label_agreement']['analysis']} of 100 analysis comments. That suggests part of the analysis class reflects a more generous threshold than my written definition.

**How the work was split.** I directed the project from problem definition to evaluation. I chose the community and approved the taxonomy and its decision rules. I required real source data, a test set locked before training and used once, a baseline scored on the same comments, and evidence for every reported number. AI coding agents did the implementation and audits under that direction, and [AI Usage](#ai-usage) separates their work from mine.

## Community Choice

I chose Hacker News because it is public, text-heavy, technically varied, and relevant to my AI/Computer Engineering interests. It includes detailed explanations, personal experiences, and unsupported reactions. I used the [official Firebase API](https://github.com/HackerNews/API), with source item IDs, story IDs, URLs, and cached raw responses. This is a small collected snapshot, not a representative survey of the whole community.

## Label Taxonomy

{taxonomy}

These examples are synthetic illustrations, kept outside the real dataset:

{examples}

## Hardest Label Boundary

The hardest boundary is one meaningful reason versus developed analysis. I use an explicit mechanism, connected reasoning, tradeoff, or evidence tied to a conclusion for analysis. One brief supporting reason or experience is reasoned_opinion. An unsupported judgment, joke, or emotional response is reaction. I classify the author's contribution, not reasoning they quote. Length, technical vocabulary, a link alone, and factual correctness do not determine the label. Pure information-seeking questions and fragments without a fitting discourse function were excluded.

## Dataset

I collected 953 usable candidate comments from 32 stories through top, best, Ask HN, and Show HN feeds. The final CSV contains **300 real comments**, with **100 analysis, 100 reasoned_opinion, and 100 reaction** examples: 33.33% each. It includes **50 hard cases**. I removed dead/deleted comments, cleaned HTML/entities/whitespace, and checked duplicate IDs and normalized text. The collector found no exact duplicates to remove in this run; the final dataset has none.

I used Qwen through Groq for 170 initial annotations and Codex for another 206 after an API limit interrupted annotation. Codex inspected 36 real pilot comments before the full pass and reviewed 86 comments in total, recording 26 label corrections. Of the 300 selected rows, 144 began with Qwen labels and 156 with Codex labels; all 300 are disclosed as AI-assisted. Codex retained 79 reviewed examples and filled each class to 100 with seed-42 sampling. I did not relabel comments merely to fill a quota. [Annotation audit](evidence/annotation_audit.md), [provenance](evidence/annotation_provenance.json), and [full labeled CSV](data/labeled_posts.csv) preserve this process.

I have not completed a personal row-by-row review of the 376 AI-assisted annotations. The 300 released labels remain the references for the original experiment. The balanced 100/100/100 sample is a design choice, not the community's natural mix, and deliberately retaining reviewed cases affects its composition.

The locked stratified seed-42 split is **210 train / 45 validation / 45 test**, with 70/15/15 examples per class. IDs and SHA-256 hashes are in [the manifest](artifacts/split_manifest.json). There is no row overlap, but {splits['shared_train_test_story_count']} stories appear in both train and test, so this evaluates held-out comments rather than unseen-story generalization.

### Second-pass annotation audit

I wanted to know whether the labels apply my written rules consistently, so I had Claude carry out a blind second pass:
1. **Blind re-label.** Claude re-labelled all 300 comments using only the comment text and the annotation rules. It never saw the reference labels.
2. **Adjudication.** It then adjudicated {ad['rows']} of the disagreements against the written definitions.

Both passes are AI, so this measures consistency with the rules, not human agreement. The [audit report](evidence/annotation_quality_audit.md) has the full method, and [adjudication.json](evidence/annotation_crosscheck/adjudication.json) lists every adjudicated row.

- **Overall agreement.** {xc['agreements']}/{xc['rows']} ({percent(xc['percent_agreement'])}), Cohen's κ {xc['cohens_kappa']:.4f}.
- **Reaction is stable; analysis is not.** The blind pass agreed on {xc['per_reference_label_agreement']['reaction']}/100 reaction comments but only {xc['per_reference_label_agreement']['analysis']}/100 analysis comments. It moved {xc['confusion_reference_rows_blind_columns']['analysis']['reasoned_opinion']} analysis comments to reasoned_opinion. Only {xc['analysis_reaction_two_step_disagreements']} disagreements jump directly between analysis and reaction.
- **Adjudication.** Of {ad['reference_analysis_rows_adjudicated']} adjudicated comments labelled analysis, {ad['best_label_for_reference_analysis_rows'].get('analysis',0)} kept analysis and {ad['best_label_for_reference_analysis_rows'].get('reasoned_opinion',0)} fit reasoned_opinion better. The reference pass tends to treat several short, unconnected reasons, one statistic or a link as analysis, which the written rules do not allow. {ad['severity']['clear_error']} of the {ad['rows']} rows are clear errors ({len(clear_ref)} in the reference labels, one of them the test comment `hn_50042531`). The rest are boundary judgments.
- **No duplicates or leakage.** There are no duplicate IDs, no exact or near-duplicate texts, and no 8-word span shared across splits. The dataset hash still matches the locked split manifest.
- **Length tracks the labels.** Median length is {words['analysis']:.0f} words for analysis, {words['reasoned_opinion']:.0f} for reasoned_opinion and {words['reaction']:.0f} for reaction, so a model can partly learn length instead of support.

**Why I did not change labels or retrain.** I changed no label and did not retrain, for three reasons:
- The disagreements are AI-versus-AI judgments. They show where human adjudication is needed, not which label is right.
- Applying the stricter reading would shrink the analysis class enough to require new collection, not just relabelling.
- Editing test labels after seeing results would invalidate the evaluation.

Any corrected dataset will be a separate experiment with a fresh, untouched test set.

## Difficult Annotation Cases

These real boundary cases were identified with AI assistance. Each shows how the author-contribution rule decides the label.

{chr(10).join(difficult)}

The second-pass audit agrees with the first two decisions. `hn_50049573` is genuinely two-sided: both the blind pass and the adjudication read its single entropy mechanism as one meaningful reason (reasoned_opinion) rather than developed analysis. That is exactly the boundary this section illustrates.

## Fine-Tuning Pipeline

I fine-tuned **distilbert-base-uncased** locally on an Apple Silicon Mac with **8 GB unified memory**, Python 3.12, PyTorch {config['torch_version']}, and **Apple MPS**. I used learning rate **{config['learning_rate']}**, AdamW weight decay **{config['weight_decay']}**, microbatch **{config['batch_size']}**, **{config['gradient_accumulation_steps']}** accumulation steps (effective batch **{config['effective_batch_size']}**), 10% warmup, gradient clipping at 1.0, and a 256-token limit. All model layers were trainable. Learning rate 2e-5 and weight decay 0.01 are conventional starting values for fine-tuning BERT-family models on small datasets; they were kept fixed rather than searched, because a 45-comment validation set is too small to compare many settings reliably. The 256-token limit bounds memory on this Mac while truncating only {config['truncated_train_examples']} of the 210 training comments.

I chose a small microbatch with gradient checkpointing to fit this Mac. My first dynamic-padding attempt ran out of MPS memory after three epochs. I preserved it as a failed run and repeated the optimization with fixed padding and cache cleanup. The completed run stopped after **{config['epochs_completed']} epochs** with patience 3; **epoch {config['best_epoch']}** had the best validation macro-F1, **{config['best_validation_macro_f1']:.4f}**. I selected and locked that checkpoint before inspecting test predictions. I did not tune on the test set. {config['truncated_train_examples']} training examples and {f['truncated_examples']} test examples were truncated. [Training configuration](artifacts/training_config.json), [history](artifacts/training_history.json), [selection lock](artifacts/model_selection.json), and [recovery notes](evidence/recovery.md) record the actual run.

The successful run took {config['elapsed_seconds']:.1f} seconds for its training/validation loop. I retained only its best checkpoint, plus the earlier failed-run checkpoint for recovery evidence. The selected model is distributed as a checksum-verified GitHub release asset, not a large Git blob.

## Zero-Shot Baseline

The assignment specified `meta-llama/llama-4-scout-17b-16e-instruct`. I first attempted that exact model through Groq. The account returned **HTTP 404 / model_not_found**. [Sanitized verification](evidence/scout_verification.json) preserves the actual response; [Groq's deprecation documentation](https://console.groq.com/docs/deprecations) lists its July 17, 2026 retirement and replacement. I therefore used **{b['model']}**, not invented Scout results.

My [exact prompt](prompts/baseline_prompt.txt) contains only the taxonomy and strict output instructions, with no examples. I sent comment text without gold labels, used temperature 0 and low reasoning effort, parsed responses strictly, paced requests after a rate limit, and preserved sanitized response evidence. Both systems used the **same 45 locked test IDs in the same order**. See [baseline run](evidence/baseline_run.json).

## Evaluation Results

{metrics}

Fine-tuning changed accuracy by **{score['delta_finetuned_minus_baseline']['accuracy']*100:+.2f} percentage points** and macro-F1 by **{score['delta_finetuned_minus_baseline']['macro_f1']:+.4f}**. DistilBERT got **29/45** correct; the baseline got **30/45**. I improved balance across class F1 scores while losing one correct prediction overall. The baseline rarely selected analysis: its analysis recall was 2/15, versus 12/15 for DistilBERT. These small-sample differences do not establish statistical superiority.

**The annotation audit changes how I read that gap.**
- The baseline missed {ts['baseline_missed_reference_analysis']} of the test comments labelled analysis, and the blind re-label also called {blind_ro_on_missed} of those {ts['baseline_missed_reference_analysis']} reasoned_opinion. Part of the baseline's low analysis recall therefore reflects the reference set's generous analysis threshold, not only model failure.
- Measured against the blind labels instead of the reference labels, the baseline agrees on {ts['baseline_agrees_with_blind']}/{ts['test_rows']} test comments and DistilBERT on {ts['finetuned_agrees_with_blind']}/{ts['test_rows']}. The fine-tuned model's macro-F1 gain partly comes from learning the reference set's boundary.

This is a sensitivity check only. The reported metrics use the locked reference labels.

My predeclared accuracy >=0.70, macro-F1 >=0.68, and every-class F1 >=0.55 targets were **not met**. Dataset balance and the confidence-ordering target were met. I report the misses rather than revising the targets or test labels after seeing results. [Full comparison](artifacts/evaluation_results.json).

## Per-Class Metrics

{perclass}

## Confusion Matrix

Rows are reference labels and columns are predictions. Counts sum to 45.

{confusion}

![Fine-tuned confusion matrix](confusion_matrix.png)

## Error Analysis

I used Codex to inspect all **16 real wrong predictions** and draft the interpretations below. They are hypotheses about failure, not measurements of the model's internal causes. [All errors](artifacts/errors.csv) and the [detailed report](evidence/error_analysis.md) preserve the complete evidence.

The blind re-label chose the model's label on {len(sided_with_model)} of the {ts['finetuned_errors']} errors, including `hn_50052200` below. Some of these "errors" may be disagreements with the reference label rather than clear model mistakes, although one of them, `hn_50006780`, was adjudicated and the reference label held. `hn_50052549` and `hn_50042014` are errors under both annotation passes.

{cases}

## Systematic Error Pattern

The clearest pattern in the counts was the middle class: **9/15 reasoned_opinion comments were wrong**, accounting for **9/16 errors (56.25%)**. Five went to reaction and four to analysis. Both directions matter: the model can ignore a brief reason or overestimate its depth. Every wrong prediction crosses a boundary involving reasoned_opinion; there are no direct analysis/reaction confusions in this test set.

{pairs}

The [error report](evidence/error_analysis.json) also quantifies length, quotation, and difficulty groups. These exploratory patterns come from 45 examples and are not causal claims. The next step would be to collect independently reviewed middle-class and quote-heavy examples, then use a new untouched test set for any revised model.

Codex's error review also flagged a plausible reference-label issue: `hn_50041348` praises a guide and reports a concrete working 500 MB model, yet its locked label is reaction. Reasoned_opinion is defensible under the personal-example rule, and the blind re-label also chose reasoned_opinion. The locked labels and reported metrics were left unchanged, and the comment is flagged for human adjudication. This is a limitation of the AI-assisted reference set, not proof that every disagreement is a model error.

## Confidence Calibration

I used five fixed softmax-confidence bins, without fitting a temperature on test data. ECE is **{cal['ece']:.4f}**; mean confidence is **{cal['mean_confidence']:.4f}**, compared with accuracy **{cal['accuracy']:.4f}**. The higher-confidence half scored **{percent(cal['upper_half_accuracy'])}**, versus **{percent(cal['lower_half_accuracy'])}** for the lower half. Confidence has useful ordering here, but bin accuracy is not strictly increasing: the highest bin has only three examples and one is wrong. The small sample cannot establish dependable calibration.

{calibration}

![Reliability plot](calibration_plot.png)

I saved [per-example confidence/correctness](artifacts/calibration_raw.csv), [full probabilities](artifacts/finetuned_predictions.csv), [bins](artifacts/calibration.csv), and [ECE](artifacts/calibration.json). The signed table gap is accuracy minus mean confidence; ECE weights its absolute value by bin count.

## Sample Classifications

I reran these exact real comments using the current selected checkpoint. Full text, source links, reference notes, probabilities, and current-model hashes are in [demo_examples.json](data/demo_examples.json).

{samples}

**Why one correct prediction worked.** `hn_50009901` ("You are a decent person. Bravo.") is pure approval with no reason, example, or evidence, which is exactly the reaction definition. The model put {p_bravo['reaction']:.4f} on reaction, {p_bravo['reasoned_opinion']:.4f} on reasoned_opinion and {p_bravo['analysis']:.4f} on analysis, its most confident call among these samples. Nothing in the text resembles the support the other two labels require, so the middle-class ambiguity behind most errors does not arise. Both annotation passes agree on reaction.

`hn_50042531` matches its reference label, but it is a weak example of analysis. The model was only {p_traffic['analysis']:.4f} confident, with {p_traffic['reasoned_opinion']:.4f} on reasoned_opinion. The annotation audit judged its reference label a clear error: one traffic statistic and a link, with no stated conclusion, fit exclude better than analysis.

A stronger correct analysis prediction is the test comment `hn_50051458` (analysis {p_holo['analysis']:.4f}, reasoned_opinion {p_holo['reasoned_opinion']:.4f}, reaction {p_holo['reaction']:.4f}). It explains that a hologram records phase as well as intensity, then derives the "3D picture" property as a consequence of re-emitting the same light. That is a mechanism tied to a conclusion, and the reference label, the blind re-label and the model all agree.

These readings compare outputs with the taxonomy; they do not measure which tokens drove each prediction.

## What the Model Learned vs What I Intended

My goal was reasoning depth, not sentiment, topic, length, or truth. The confusion matrix suggests the model learned a useful separation between substantial analysis and unsupported reaction, but not a stable middle boundary. The concise historical-evidence error and the quote-heavy overconfident error show why surface form can still interfere.

The annotation audit points to two specific gaps between what I intended and what the training data taught:
- The reference analysis class is broader than my written definition.
- Comment length tracks the labels closely (median {words['analysis']:.0f}, {words['reasoned_opinion']:.0f} and {words['reaction']:.0f} words).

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
- reran the saved checkpoint on the demo comments (for example, `hn_50009901` → reaction, {p_bravo['reaction']:.4f});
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
"""
    (ROOT/'README.md').write_text(readme)
    roles = load('evidence/human_review.json')
    review_table = table(['Area', 'My direction', 'AI assistance', 'Evidence'], [
        [r['area'], r['my_role'], r['ai_role'], ', '.join(f'`{e}`' for e in r['evidence'])]
        for r in roles['areas']
    ])
    review = f"""# How the work was divided

I directed TakeMeter: I chose the community, approved the taxonomy, set the evaluation rules and decided how to handle the results. AI agents carried out most of the implementation and the audits within those constraints. This table records who did what and where the evidence is.

{review_table}

My recorded demonstration includes four comments. I have not completed a personal row-by-row review of all 376 AI-assisted annotations. The 300 released labels were checked by two automated audits: Codex's full-text audit and Claude's blind second pass. The second pass found five clear errors in the reference labels, including the test comment `hn_50042531`. Codex's error review separately flagged `hn_50041348`. I kept every locked label and every reported metric unchanged, and documented those rows instead of editing the test set after seeing results. The source for this table is [evidence/human_review.json](evidence/human_review.json).
"""
    (ROOT/'HUMAN_REVIEW.md').write_text(review)
    print('Rendered README and the division-of-work record from project artifacts.')

if __name__ == '__main__': main()
