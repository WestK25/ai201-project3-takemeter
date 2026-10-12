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
    data=pd.read_csv(ROOT/'data/labeled_posts.csv').set_index('id')
    taxonomy='\n\n'.join(f'**`{name}`:** {definition}' for name,definition in TAXONOMY.items())
    examples=table(['Label', 'Synthetic planning example 1', 'Synthetic planning example 2'],[
        ['analysis','Caching reduces repeated database reads, but several writers make invalidation harder. A short TTL limits staleness at the cost of more misses.','Moving a compiler pass earlier removes branches before register allocation, reducing live ranges and spills.'],
        ['reasoned_opinion','I prefer this editor because its shortcuts are easier for me to remember.','I would avoid that host; my small site went down twice last week.'],
        ['reaction','This launch is a complete disaster.','Finally, something useful!']])
    difficult=[]
    for item in ['hn_50052496','hn_50052518','hn_50049573']:
        row=data.loc[item]
        difficult.append(f"### {item}: `{row.label}`\n\n{row.text}\n\nMy AI-assisted annotation decision: {row.notes} [Source]({row.source_url}).")
    metrics=table(['Model','Accuracy','Macro precision','Macro recall','Macro-F1'],[[name,percent(m['accuracy']),f"{m['macro_precision']:.4f}",f"{m['macro_recall']:.4f}",f"{m['macro_f1']:.4f}"] for name,m in [('Groq '+b['model'],b),('Fine-tuned DistilBERT',f)]])
    perclass=table(['Model','Class','Precision','Recall','F1','Support'],[[name,label,f"{m['per_class'][label]['precision']:.4f}",f"{m['per_class'][label]['recall']:.4f}",f"{m['per_class'][label]['f1-score']:.4f}",int(m['per_class'][label]['support'])] for name,m in [('Baseline',b),('Fine-tuned',f)] for label in LABELS])
    confusion=table(['Gold / predicted',*LABELS],[[label,*row] for label,row in zip(LABELS,f['confusion_matrix'])])
    calibration=table(['Confidence bin','Count','Mean confidence','Accuracy','Accuracy − confidence'],[[f"[{r['lower']:.2f}, {r['upper']:.2f}{']' if r['upper']==1 else ')'}",r['count'],*[f'{r[k]:.4f}' if r[k] is not None else 'empty' for k in ['mean_confidence','accuracy','gap']]] for r in cal['bins']])
    cases='\n\n'.join(f"### {c['id']}\n\n{c['text']}\n\nReference **{c['gold_label']}**; predicted **{c['predicted_label']}**; confidence **{c['confidence']:.4f}**.\n\nProbabilities: "+', '.join(f"{k}={v:.4f}" for k,v in c['probabilities'].items())+f".\n\n{c['gold_reason']}\n\n{c['failure_hypothesis']}\n\n{c['improvement']}" for c in err['cases'])
    pairs=table(['Gold → prediction','Count','Share of all errors'],[[p['gold_label']+' → '+p['predicted_label'],p['count'],percent(p['fraction_of_all_errors'])] for p in err['confusion_pairs']])
    samples=table(['Real comment ID','Reference','Prediction','Confidence','Correct'],[[d['id'],d['gold_label'],d['predicted_label'],f"{d['confidence']:.4f}",d['correct']] for d in demo])
    readme=f"""# TakeMeter

## Project Overview

I built TakeMeter to classify the depth of support in Hacker News comments as `analysis`, `reasoned_opinion`, or `reaction`. I directed an AI-assisted workflow for collection, annotation, local DistilBERT fine-tuning, a zero-shot Groq comparison, and a working Gradio interface. My final test accuracy is **{percent(f['accuracy'])}** and macro-F1 is **{f['macro_f1']:.4f}**. The comparison is mixed; I do not claim that fine-tuning improved every metric.

I approved the community and starting taxonomy in my project brief. Codex performed the implementation, annotation audits, calculations, and automated interface tests. My later personal reviews are still recorded as pending in [HUMAN_REVIEW.md](HUMAN_REVIEW.md); I have not claimed that I reviewed every row or personally ran every command.

## Community Choice

I chose Hacker News because it is public, text-heavy, technically varied, and relevant to my AI/Computer Engineering interests. It includes detailed explanations, personal experiences, and unsupported reactions. I used the [official Firebase API](https://github.com/HackerNews/API), with source item IDs, story IDs, URLs, and cached raw responses. This is a small collected snapshot, not a representative survey of the whole community.

## Label Taxonomy

{taxonomy}

These examples are synthetic illustrations, kept outside the real dataset:

{examples}

## Hardest Label Boundary

The hardest boundary for me was one meaningful reason versus developed analysis. I use an explicit mechanism, connected reasoning, tradeoff, or evidence tied to a conclusion for analysis. One brief supporting reason or experience is reasoned_opinion. An unsupported judgment, joke, or emotional response is reaction. I classify the author's contribution, not reasoning they quote. Length, technical vocabulary, a link alone, and factual correctness do not determine the label. Pure information-seeking questions and fragments without a fitting discourse function were excluded.

## Dataset

I collected 953 usable candidate comments from 32 stories through top, best, Ask HN, and Show HN feeds. The final CSV contains **300 real comments**, with **100 analysis, 100 reasoned_opinion, and 100 reaction** examples: 33.33% each. It includes **50 hard cases**. I removed dead/deleted comments, cleaned HTML/entities/whitespace, and checked duplicate IDs and normalized text. The collector found no exact duplicates to remove in this run; the final dataset has none.

I used Qwen through Groq for 170 initial annotations and Codex for another 206 after an API limit interrupted annotation. Codex inspected 36 real pilot comments before the full pass and reviewed 86 comments in total, recording 26 label corrections. Of the 300 selected rows, 144 began with Qwen labels and 156 with Codex labels; all 300 are disclosed as AI-assisted. Codex retained 79 reviewed examples and filled each class to 100 with seed-42 sampling. I did not relabel comments merely to fill a quota. [Annotation audit](evidence/annotation_audit.md), [provenance](evidence/annotation_provenance.json), and [full labeled CSV](data/labeled_posts.csv) preserve this process.

My labels are AI-assisted reference labels, not independently established human ground truth. The balanced sample is artificial, and deliberately retaining reviewed cases affects its composition. Personal review is pending. I preserve uncertainty and do not treat the automated audit as human involvement.

The locked stratified seed-42 split is **210 train / 45 validation / 45 test**, with 70/15/15 examples per class. IDs and SHA-256 hashes are in [the manifest](artifacts/split_manifest.json). There is no row overlap, but {splits['shared_train_test_story_count']} stories appear in both train and test, so this evaluates held-out comments rather than unseen-story generalization.

## Difficult Annotation Cases

I used AI assistance to identify and explain these real boundary cases. My own review remains pending.

{chr(10).join(difficult)}

## Fine-Tuning Pipeline

I fine-tuned **distilbert-base-uncased** locally on an Apple Silicon Mac with **8 GB unified memory**, Python 3.12, PyTorch {config['torch_version']}, and **Apple MPS**. I used learning rate **{config['learning_rate']}**, AdamW weight decay **{config['weight_decay']}**, microbatch **{config['batch_size']}**, **{config['gradient_accumulation_steps']}** accumulation steps (effective batch **{config['effective_batch_size']}**), 10% warmup, gradient clipping at 1.0, and a 256-token limit. All model layers were trainable.

I chose a small microbatch with gradient checkpointing to fit this Mac. My first dynamic-padding attempt ran out of MPS memory after three epochs. I preserved it as a failed run and repeated the optimization with fixed padding and cache cleanup. The completed run stopped after **{config['epochs_completed']} epochs** with patience 3; **epoch {config['best_epoch']}** had the best validation macro-F1, **{config['best_validation_macro_f1']:.4f}**. I selected and locked that checkpoint before inspecting test predictions. I did not tune on the test set. {config['truncated_train_examples']} training examples and {f['truncated_examples']} test examples were truncated. [Training configuration](artifacts/training_config.json), [history](artifacts/training_history.json), [selection lock](artifacts/model_selection.json), and [recovery notes](evidence/recovery.md) record the actual run.

The successful run took {config['elapsed_seconds']:.1f} seconds for its training/validation loop. I retained only its best checkpoint, plus the earlier failed-run checkpoint for recovery evidence. The selected model is distributed as a checksum-verified GitHub release asset, not a large Git blob.

## Zero-Shot Baseline

The assignment specified `meta-llama/llama-4-scout-17b-16e-instruct`. I first attempted that exact model through Groq. The account returned **HTTP 404 / model_not_found**. [Sanitized verification](evidence/scout_verification.json) preserves the actual response; [Groq's deprecation documentation](https://console.groq.com/docs/deprecations) lists its July 17, 2026 retirement and replacement. I therefore used **{b['model']}**, not invented Scout results.

My [exact prompt](prompts/baseline_prompt.txt) contains only the taxonomy and strict output instructions, with no examples. I sent comment text without gold labels, used temperature 0 and low reasoning effort, parsed responses strictly, paced requests after a rate limit, and preserved sanitized response evidence. Both systems used the **same 45 locked test IDs in the same order**. See [baseline run](evidence/baseline_run.json).

## Evaluation Results

{metrics}

Fine-tuning changed accuracy by **{score['delta_finetuned_minus_baseline']['accuracy']*100:+.2f} percentage points** and macro-F1 by **{score['delta_finetuned_minus_baseline']['macro_f1']:+.4f}**. DistilBERT got **29/45** correct; the baseline got **30/45**. I improved balance across class F1 scores while losing one correct prediction overall. The baseline rarely selected analysis: its analysis recall was 2/15, versus 12/15 for DistilBERT. These small-sample differences do not establish statistical superiority.

My predeclared accuracy >=0.70, macro-F1 >=0.68, and every-class F1 >=0.55 targets were **not met**. Dataset balance and the confidence-ordering target were met. I report the misses rather than revising the targets or test labels after seeing results. [Full comparison](artifacts/evaluation_results.json).

## Per-Class Metrics

{perclass}

## Confusion Matrix

Rows are reference labels and columns are predictions. Counts sum to 45.

{confusion}

![Fine-tuned confusion matrix](confusion_matrix.png)

## Error Analysis

I used Codex to inspect all **16 real wrong predictions** and draft the following interpretations. These explanations are hypotheses about failure, not measurements of the model's internal causes. [All errors](artifacts/errors.csv) and [detailed report](evidence/error_analysis.md) preserve the complete evidence.

{cases}

## Systematic Error Pattern

The clearest pattern I found in the counts was the middle class: **9/15 reasoned_opinion comments were wrong**, accounting for **9/16 errors (56.25%)**. Five went to reaction and four to analysis. Both directions matter: the model can ignore a brief reason or overestimate its depth. Every wrong prediction crosses a boundary involving reasoned_opinion; there are no direct analysis/reaction confusions in this test set.

{pairs}

The [error report](evidence/error_analysis.json) also quantifies length, quotation, and difficulty groups. These exploratory patterns come from 45 examples and are not causal claims. I would next collect independently reviewed middle-class and quote-heavy examples, then use a new untouched test set for any revised model.

I also found a plausible reference-label issue: `hn_50041348` praises a guide and reports a concrete working 500 MB model, yet its locked label is reaction. Reasoned_opinion is defensible under the personal-example rule. I left the locked labels and reported metrics unchanged and flagged it for human adjudication. This is a limitation of the AI-assisted reference set, not proof that every disagreement is a model error.

## Confidence Calibration

I used five fixed softmax-confidence bins, without fitting a temperature on test data. ECE is **{cal['ece']:.4f}**; mean confidence is **{cal['mean_confidence']:.4f}**, compared with accuracy **{cal['accuracy']:.4f}**. The higher-confidence half scored **{percent(cal['upper_half_accuracy'])}**, versus **{percent(cal['lower_half_accuracy'])}** for the lower half. Confidence has useful ordering here, but bin accuracy is not strictly increasing: the highest bin has only three examples and one is wrong. The small sample cannot establish dependable calibration.

{calibration}

![Reliability plot](calibration_plot.png)

I saved [per-example confidence/correctness](artifacts/calibration_raw.csv), [full probabilities](artifacts/finetuned_predictions.csv), [bins](artifacts/calibration.csv), and [ECE](artifacts/calibration.json). The signed table gap is accuracy minus mean confidence; ECE weights its absolute value by bin count.

## Sample Classifications

I reran these exact real comments using the current selected checkpoint. Full text, source links, reference notes, probabilities, and current-model hashes are in [demo_examples.json](data/demo_examples.json).

{samples}

## What the Model Learned vs What I Intended

My goal was reasoning depth, not sentiment, topic, length, or truth. The confusion matrix suggests the model learned a useful separation between substantial analysis and unsupported reaction, but not a stable middle boundary. The concise historical-evidence error and the quote-heavy overconfident error show why surface form can still interfere. That interpretation remains a hypothesis; I did not run causal attribution experiments. A bigger, independently reviewed dataset and story-disjoint evaluation would provide stronger evidence than optimizing this small test set.

## Deployed Interface

I implemented and locally deployed `app.py` with Gradio. It accepts a new comment and shows the predicted label, softmax confidence, all three probabilities, and a truncation notice. Empty input produces a clear error. The interface classifies wording and does not fact-check it.

Codex launched the real HTTP server, exercised its prediction endpoint on the four current-model demo examples, checked empty-input handling, and stopped it cleanly. [Smoke-test evidence](evidence/interface_smoke_test.json) records the results. **This is a tested local deployment; no persistent public hosted endpoint is claimed.** If the instructor interprets this stretch as requiring public hosting, that additional interpretation is not fulfilled by a local URL.

```bash
cd "/Users/kylewest/Documents/Howard/Courses/Senior Year/AI Course/Project 3/ai201-project3-takemeter"
source .venv/bin/activate
python app.py
```

Open **http://127.0.0.1:7860**. I stop the app with Ctrl+C when finished.

## Inter-Annotator Reliability

**PENDING — real second-person labels required.** I prepared 36 examples and left every `second_annotator_label` blank. I will give the independent person the blind sheet so they cannot copy my reference labels. [Instructions](INTER_ANNOTATOR_INSTRUCTIONS.md) explain the process and `python scripts/compute_agreement.py` computes agreement, Cohen's kappa, and disagreement patterns only when the sample is complete. The primary labels are AI-assisted; I do not claim two independent human annotators.

## AI Usage

I directed the project, approved Hacker News and the taxonomy in my brief, required real source data and test evidence, and asked Codex to recover the storage-interrupted build. Codex wrote substantial code and documentation, ran commands, and performed the automated analysis. I did not personally write all code or manually label all 300 comments.

I used AI in three concrete ways. First, I requested synthetic boundary stress tests and a 36-comment real pilot; the resulting rule distinguishes the author's own reasoning from quotations and excludes pure information requests. Second, I requested annotation assistance: Qwen and Codex supplied initial labels, and Codex's full-text audit changed 26 labels with retained reasons. Third, I requested actual error-pattern analysis; the retained finding is supported by the 9/15 reasoned_opinion failure count, while mechanism explanations stay explicitly tentative. The scripts and provenance distinguish these AI actions from my own later review.

My personal review of representative examples, difficult cases, distribution, results, interpretations, the interface, and final documents is **pending until I actually complete it**. [HUMAN_REVIEW.md](HUMAN_REVIEW.md) makes that review concrete. I will not replace this status with an invented claim that it happened.

## Spec Reflection

The spec helped me separate planning, data, training, and evidence: I committed planning in `b9d7330` before committing the final dataset in `1c1103d`, then locked splits and checkpoint selection before final testing. The numerical confusion matrix and real error requirement kept the report grounded in actual outputs.

My clearest divergence is the unavailable Scout model; I retained the account's real error and used Groq's documented replacement. I also adjusted microbatching and padding after memory failures, while keeping validation-only selection. My results missed the initial quality targets, and independent human review is not complete. I would rather document those limitations than imply the assignment guaranteed a strong classifier.

## Reproduction

For this existing Mac checkout, I can activate `.venv` and run `python app.py`; the selected model is already saved locally. The repository is private, so another machine needs authorized GitHub access.

For a fresh Python 3.12 checkout:

```bash
git clone https://github.com/WestK25/ai201-project3-takemeter.git
cd ai201-project3-takemeter
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
# Authenticate gh with an account that can access this private repository.
python scripts/download_model.py
python scripts/validate_dataset.py
python scripts/create_splits.py
python scripts/evaluate_model.py
python scripts/calibration.py
python scripts/analyze_errors.py
python scripts/prepare_demo.py
python scripts/smoke_test_interface.py
pytest
python scripts/audit_rubric.py
python app.py
```

For a fresh Groq baseline, I put `GROQ_API_KEY` in my ignored `.env`, preserve the committed response cache as evidence, and run `python scripts/probe_groq.py` followed by `python scripts/run_baseline.py`. Existing responses are reused only when model, prompt hash, and test hash match. To make new API calls for the same experiment, I first move `evidence/baseline_responses` to a separate backup outside the working tree. A different available model is a new experiment, not the recorded Scout-fallback result.

To independently repeat training, I use a disposable copy of the checkout, preserve the committed reference artifacts, remove only that copy's `artifacts/model_selection.json`, `artifacts/finetuned_predictions.csv`, `artifacts/training_runs`, and `models/takemeter`, then run:

```bash
python scripts/train.py --run-name reproduced --epochs 10 --batch-size 4 --accumulation-steps 4
python scripts/select_model.py
python scripts/evaluate_model.py
```

That is a replication with fixed hyperparameters, not permission to tune on already published test results. Small numerical differences across hardware and library versions are possible. I do not overwrite the original final run. Core dependencies are pinned in `requirements.txt`; the complete tested environment is in `requirements-lock.txt`. The local `.nosync` layout protects disposable runtime files from iCloud eviction; conventional paths are symlinks on this Mac, and those symlinks are ignored by Git.

## Demo Video

Demo Video: [ADD LINK AFTER RECORDING]

I have not recorded the video. [DEMO_SCRIPT.md](DEMO_SCRIPT.md) provides a 3–5 minute flow with exact inputs and outputs; [DEMO_CHECKLIST.md](DEMO_CHECKLIST.md) lists my recording steps.

## Repository Structure

| Path | Purpose |
|---|---|
| `planning.md` | Pre-data plan, taxonomy, success targets, and pre-implementation stretch plan |
| `data/labeled_posts.csv`, `data/raw/` | Complete real dataset and source snapshots |
| `data/splits/`, `artifacts/split_manifest.json` | Locked train, validation, and test partitions |
| `prompts/` | Annotation and exact zero-shot prompts |
| `scripts/`, `takemeter/` | Reproducible collection, validation, training, evaluation, inference, and audits |
| `artifacts/` | Actual predictions, metrics, calibration, selection, and release checksums |
| `evidence/` | API responses, annotation reviews, recovery, tests, and rubric audit |
| `app.py`, `data/demo_examples.json` | Tested local interface and actual-model examples |
| `tests/` | Data, parsing, leakage, metrics, inference, calibration, agreement, and security checks |
| `models/` (ignored) | Saved checkpoints supplied separately as a release asset |

## Security / Secrets

I keep the Groq key only in ignored `.env` with mode 600 on this Mac. `.env.example` contains a blank variable, not a key. I exclude environments, model weights, caches, recovery placeholders, and local symlinks from Git. The secret scanner checks tracked files and reachable Git-history blobs, including a comparison against the local key without printing it. [Secret-scan evidence](evidence/secret_scan.json), [test results](evidence/pytest_results.json), and [rubric audit](evidence/final_audit.md) record actual checks. I do not upload credentials or virtual environments with the model release.
"""
    (ROOT/'README.md').write_text(readme)
    command=f'cd "{ROOT}"\nsource .venv/bin/activate\npython app.py'
    blocks=[]
    for index,d in enumerate(demo,1):
        explanation=d['reference_note'] if d['correct'] else next(c['gold_reason']+' '+c['failure_hypothesis'] for c in err['cases'] if c['id']==d['id'])
        blocks.append(f"### Example {index}: {d['id']}\n\n```text\n{d['text']}\n```\n\nExpected prediction: **{d['predicted_label']}**. Confidence: **{d['confidence']:.4f}**. Reference: **{d['gold_label']}**. Correct: **{d['correct']}**.\n\nMy explanation: {explanation}")
    script=f"""# My TakeMeter demo script

I aim for 4 minutes. I complete my review in HUMAN_REVIEW.md before recording, and I do not claim the video is already recorded.

## Before recording

```bash
{command}
```

I open **http://127.0.0.1:7860** and keep README.md, artifacts/evaluation_results.json, confusion_matrix.png, and calibration_plot.png ready. These expected outputs came from the current saved checkpoint; small displayed rounding differences are normal.

## 0:00–0:35 — My goal and dataset

“I built TakeMeter to classify reasoning depth in Hacker News comments. I use analysis, reasoned opinion, and reaction. I collected 300 real comments with AI-assisted labels, balanced at 100 each, and locked 210 training, 45 validation, and 45 test examples. I directed the project and used Codex for substantial implementation and analysis.”

## 0:35–2:15 — My live examples

I paste the four inputs below or use their example buttons, then click Classify. I show all class probabilities. I explain a correct example and the final incorrect example using the reference taxonomy, not whether I agree with the comment.

{chr(10).join(blocks)}

## 2:15–3:05 — My real evaluation

“I fine-tuned DistilBERT on Apple MPS and selected epoch {config['best_epoch']} using validation macro-F1. Test accuracy was {percent(f['accuracy'])} with macro-F1 {f['macro_f1']:.4f}. Groq's {b['model']} baseline scored {percent(b['accuracy'])} accuracy and {b['macro_f1']:.4f} macro-F1 on the same test set. Scout returned model_not_found, which I saved. Fine-tuning improved macro-F1 but lost one correct prediction overall. My original quality targets were not met.”

I show the Markdown confusion matrix and PNG. “Nine of the fifteen reasoned-opinion examples were misclassified. The middle boundary is the main weakness.”

## 3:05–3:40 — My confidence and limitations

I show calibration_plot.png. “ECE is {cal['ece']:.4f}. The higher-confidence half was more accurate, but confidence is not a guarantee, and the highest bin contains only three comments. My labels are AI-assisted, and related stories span splits. I prepared 36 examples for another person to label independently; that bonus remains pending.”

## 3:40–4:15 — My workflow and evidence

I show planning.md and evidence/final_audit.md. I explain the preserved planning-before-data Git history, tests, honest AI usage, and recovery from storage and MPS memory failures. I use the actual human-review status; I do not say I reviewed every row or wrote every line myself.

## After recording

I stop Gradio with Ctrl+C, upload the video, replace `Demo Video: [ADD LINK AFTER RECORDING]` in README.md with the actual link, update the demo criterion, and commit/push that small change. I check that the instructor can access both the private repository and video.
"""
    (ROOT/'DEMO_SCRIPT.md').write_text(script)
    (ROOT/'DEMO_CHECKLIST.md').write_text(f"""# My recording checklist

- [ ] I completed the concrete review in HUMAN_REVIEW.md and recorded only reviews I actually performed.
- [ ] I activated `.venv` and ran `python app.py` from the Project 3 repository.
- [ ] I opened http://127.0.0.1:7860 and checked the four examples in data/demo_examples.json.
- [ ] I can explain one correct prediction and the real incorrect historical-voltage example.
- [ ] I have README.md, the confusion matrix, calibration plot, and final audit visible.
- [ ] I describe the baseline as {b['model']} and mention Scout's saved model_not_found response.
- [ ] I report {percent(f['accuracy'])} accuracy and {f['macro_f1']:.4f} macro-F1 without claiming every metric improved.
- [ ] I explain AI-assisted labels, quote handling, middle-class errors, and the pending independent annotation.
- [ ] I record 3–5 minutes using DEMO_SCRIPT.md.
- [ ] I stop Gradio with Ctrl+C when finished.
- [ ] I add the real video link to README.md and verify repository/video access for grading.
- [ ] I commit and push the recording-link update; I do not mark independent annotation complete without actual labels.
""")
    review=f"""# My final human review

I directed the project and approved Hacker News and the initial taxonomy in my brief. The checks below remain **PENDING** until I personally perform them. Codex's automated work does not complete these boxes for me.

- [ ] I reviewed the exact taxonomy and boundary rules in planning.md, including author contribution versus quotation.
- [ ] I reviewed the three real difficult cases in README.md and representative correct examples in data/demo_examples.json.
- [ ] I reviewed the balanced distribution (100/100/100), the 26 corrections, AI-assisted provenance, and limitations in evidence/annotation_audit.md.
- [ ] I reviewed the {percent(f['accuracy'])} versus {percent(b['accuracy'])} accuracy comparison and macro-F1 {f['macro_f1']:.4f} versus {b['macro_f1']:.4f}.
- [ ] I reviewed all four detailed errors, the 9/15 middle-class failure pattern, and whether the proposed explanations are reasonable hypotheses.
- [ ] I adjudicated or documented my disagreement with the plausible reference-label issue in hn_50041348; I did not silently revise the locked test metrics.
- [ ] I tried or reviewed the tested interface and its actual correct and incorrect examples.
- [ ] I reviewed README.md, evidence/final_audit.md, FINAL_STATUS.md, and the demo script before submission.

I can record my actual review, corrections, and date in evidence/human_review.json after completing it. If I disagree with a label or interpretation, I will preserve the original reported experiment and document an erratum or a new evaluation version. I will not fabricate earlier review dates or independent annotations.
"""
    (ROOT/'HUMAN_REVIEW.md').write_text(review)
    print('Rendered README, demo script/checklist, and honest human-review packet from current artifacts.')

if __name__ == '__main__': main()
