"""Quantify all observed errors, with separately authored case interpretations."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import pandas as pd
from takemeter.common import ROOT, LABELS, save_json, sha256


def main():
    frame = pd.read_csv(ROOT/'artifacts/finetuned_predictions.csv')
    reference = pd.read_csv(ROOT/'data/splits/test.csv')
    assert frame.id.tolist() == reference.id.tolist()
    frame['word_count'] = frame.text.str.split().str.len()
    frame['difficulty'] = reference.difficulty
    errors = frame[~frame.correct].copy()
    counts = errors.groupby(['gold_label', 'predicted_label']).size()
    pairs = [{'gold_label': a, 'predicted_label': b, 'count': int(n),
              'fraction_of_all_errors': float(n/len(errors)),
              'fraction_of_gold_class': float(n/(frame.gold_label == a).sum())}
             for (a, b), n in counts.sort_values(ascending=False).items()]
    groups = []
    for name, mask in [('short_30_words_or_fewer', frame.word_count <= 30), ('over_30_words', frame.word_count > 30),
                       ('starts_with_quote', frame.text.str.startswith('>')), ('does_not_start_with_quote', ~frame.text.str.startswith('>')), ('hard_reference_cases', frame.difficulty == 'hard'), ('other_reference_cases', frame.difficulty != 'hard')]:
        part = frame[mask]
        groups.append({'group': name, 'n': len(part), 'errors': int((~part.correct).sum()),
                       'error_rate': float((~part.correct).mean()) if len(part) else None})
    reviews = json.loads((ROOT/'evidence/error_case_interpretations.json').read_text())
    cases = []
    for review in reviews:
        selected = errors[errors.id == review['id']]
        if len(selected) != 1: raise ValueError('Reviewed case must be an actual wrong test prediction')
        row = selected.iloc[0]
        cases.append({'id': row.id, 'text': row.text, 'gold_label': row.gold_label,
                      'predicted_label': row.predicted_label, 'confidence': float(row.confidence),
                      'probabilities': {label: float(row['prob_'+label]) for label in LABELS}, **review})
    if len(cases) < 3: raise ValueError('At least three actual reviewed errors are required')
    report = {'n_test':len(frame), 'n_errors':len(errors), 'confusion_pairs':pairs, 'groups':groups,
              'cases':cases, 'reviewer':'Codex AI; human review recorded separately',
              'predictions_sha256':sha256(ROOT/'artifacts/finetuned_predictions.csv'),
              'limitation':'Post-hoc descriptive patterns from 45 comments. Mechanism explanations are hypotheses; no statistical or causal claim.'}
    save_json(ROOT/'evidence/error_analysis.json', report)
    text = ['# My error analysis', '', 'I used Codex to inspect the actual incorrect predictions and draft these interpretations. They are hypotheses about failure, not measurements, and HUMAN_REVIEW.md records how the work was divided.', '',
            f"The locked test set contains {len(errors)} errors among {len(frame)} comments.", '',
            '| Gold → prediction | Errors | Share of all errors | Share of gold class |', '|---|---:|---:|---:|']
    text += [f"| {p['gold_label']} → {p['predicted_label']} | {p['count']} | {p['fraction_of_all_errors']:.1%} | {p['fraction_of_gold_class']:.1%} |" for p in pairs]
    text += ['', '| Group | Examples | Errors | Error rate |', '|---|---:|---:|---:|']
    text += [f"| {g['group']} | {g['n']} | {g['errors']} | {g['error_rate']:.1%} |" for g in groups if g['n']]
    for c in cases:
        text += ['', f"## {c['id']}", '', c['text'], '', f"Reference: **{c['gold_label']}**; prediction: **{c['predicted_label']}**; confidence: **{c['confidence']:.4f}**.", '',
                 'Probabilities: '+', '.join(f"{k}={v:.4f}" for k,v in c['probabilities'].items()), '',
                 'Why the reference follows the taxonomy: '+c['gold_reason'], '',
                 'AI-drafted interpretation: '+c['failure_hypothesis'], '',
                 'A future improvement: '+c['improvement']]
    text += ['', report['limitation'], '']
    (ROOT/'evidence/error_analysis.md').write_text('\n'.join(text))
    print(f'Analyzed all {len(errors)} errors and {len(cases)} detailed cases.')

if __name__ == '__main__': main()
