"""Second-pass annotation quality audit for the released TakeMeter dataset.

Recomputes every number in evidence/annotation_quality_audit.json from
committed files only:

- data/labeled_posts.csv and data/splits/*.csv (never modified here)
- evidence/annotation_crosscheck/blind_labels.json (blind AI re-label)
- evidence/annotation_crosscheck/adjudication.json (AI adjudication)

The blind re-label is a second AI pass, so the agreement figures measure
AI cross-model consistency with the written rules. They are not human
inter-annotator agreement; that stretch is computed separately by
scripts/compute_agreement.py from a real second person's labels.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import csv
import json
import re
import statistics
from collections import Counter, defaultdict
from takemeter.common import ROOT, LABELS, save_json, sha256

CROSSCHECK = ROOT / 'evidence/annotation_crosscheck'
SPLITS = ('train', 'validation', 'test')
BLIND_LABELS = LABELS + ['exclude']


def _rows(path):
    with open(path, newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def _norm(text):
    text = re.sub(r'[^\w\s]', '', text.lower())
    return re.sub(r'\s+', ' ', text).strip()


def _ngrams(text, k):
    words = _norm(text).split()
    return {' '.join(words[i:i + k]) for i in range(max(0, len(words) - k + 1))}


def _is_quoted(text):
    return text.lstrip().startswith('>') or ' > ' in text


def deterministic_checks(dataset, split_of):
    ids = [row['id'] for row in dataset]
    normalized = Counter(_norm(row['text']) for row in dataset)
    five = {row['id']: _ngrams(row['text'], 5) for row in dataset}
    eight = {row['id']: _ngrams(row['text'], 8) for row in dataset}
    near_duplicates, cross_split_spans = [], []
    for i, first in enumerate(ids):
        for second in ids[i + 1:]:
            a, b = five[first], five[second]
            if a and b and len(a & b) / len(a | b) >= 0.5:
                near_duplicates.append([first, second])
            if split_of[first] != split_of[second] and eight[first] & eight[second]:
                cross_split_spans.append([first, second])
    stories = defaultdict(set)
    for row in dataset:
        stories[row['source_story_id']].add(split_of[row['id']])
    by_label = {label: [row for row in dataset if row['label'] == label] for label in LABELS}
    return {
        'rows': len(dataset),
        'duplicate_ids': len(ids) - len(set(ids)),
        'exact_normalized_text_duplicates': sum(n - 1 for n in normalized.values() if n > 1),
        'near_duplicate_pairs_5gram_jaccard_ge_0_5': near_duplicates,
        'cross_split_pairs_sharing_an_8_word_span': cross_split_spans,
        'label_counts': dict(Counter(row['label'] for row in dataset)),
        'label_counts_by_split': {s: dict(Counter(row['label'] for row in dataset if split_of[row['id']] == s)) for s in SPLITS},
        'stories': len(stories),
        'stories_in_both_train_and_test': sum(1 for parts in stories.values() if {'train', 'test'} <= parts),
        'median_words_by_label': {label: statistics.median(len(r['text'].split()) for r in rows) for label, rows in by_label.items()},
        'quoted_text_rows_by_label': {label: sum(_is_quoted(r['text']) for r in rows) for label, rows in by_label.items()},
        'difficulty_by_label': {label: dict(Counter(r['difficulty'] for r in rows)) for label, rows in by_label.items()},
    }


def crosscheck(dataset, blind):
    reference = {row['id']: row['label'] for row in dataset}
    difficulty = {row['id']: row['difficulty'] for row in dataset}
    pairs = [(reference[i], blind[i]['label']) for i in reference]
    n = len(pairs)
    agree = sum(a == b for a, b in pairs)
    ref_counts = Counter(a for a, _ in pairs)
    blind_counts = Counter(b for _, b in pairs)
    expected = sum(ref_counts[l] * blind_counts[l] for l in BLIND_LABELS) / (n * n)
    observed = agree / n
    order = {'reaction': 0, 'reasoned_opinion': 1, 'analysis': 2}
    two_step = sum(1 for a, b in pairs if b in order and abs(order[a] - order[b]) == 2)
    confusion = {a: {b: sum(1 for x, y in pairs if x == a and y == b) for b in BLIND_LABELS} for a in LABELS}
    return {
        'note': 'AI cross-model consistency (reference AI labels vs a blind second AI pass); not human inter-annotator agreement.',
        'rows': n,
        'agreements': agree,
        'percent_agreement': round(observed, 4),
        'cohens_kappa': round((observed - expected) / (1 - expected), 4),
        'blind_label_counts': dict(blind_counts),
        'confusion_reference_rows_blind_columns': confusion,
        'per_reference_label_agreement': {l: confusion[l][l] for l in LABELS},
        'analysis_reaction_two_step_disagreements': two_step,
        'blind_low_confidence_rows': sum(1 for i in reference if blind[i]['confidence'] == 'low'),
        'agreement_by_reference_difficulty': {
            level: {'agree': sum(1 for i in reference if difficulty[i] == level and reference[i] == blind[i]['label']),
                    'rows': sum(1 for i in reference if difficulty[i] == level)}
            for level in ('easy', 'medium', 'hard')
        },
    }


def adjudication_summary(adjudicated):
    reference_analysis = [r for r in adjudicated if r['reference_label'] == 'analysis']
    clear = [r for r in adjudicated if r['severity'] == 'clear_error']
    return {
        'rows': len(adjudicated),
        'verdicts': dict(Counter(r['verdict'] for r in adjudicated)),
        'severity': dict(Counter(r['severity'] for r in adjudicated)),
        'reference_analysis_rows_adjudicated': len(reference_analysis),
        'best_label_for_reference_analysis_rows': dict(Counter(r['best_label'] for r in reference_analysis)),
        'clear_errors': [{k: r[k] for k in ('id', 'split', 'reference_label', 'best_label', 'verdict')} for r in clear],
        'clear_reference_errors_in_test': sum(1 for r in clear if r['split'] == 'test' and r['verdict'] != 'reference_supported'),
        'blind_exclude_flags_adjudicated': sum(1 for r in adjudicated if r['blind_label'] == 'exclude'),
        'blind_exclude_flags_upheld': sum(1 for r in adjudicated if r['blind_label'] == 'exclude' and r['best_label'] == 'exclude'),
    }


def provenance(dataset):
    """How the released rows relate to the full annotation pass."""
    initial = {r['id']: r for r in _rows(ROOT / 'data/initial_annotations.csv')}
    audited = {r['id']: r for r in _rows(ROOT / 'data/audited_annotations.csv')}
    released = {row['id'] for row in dataset}
    unreleased = [i for i in audited if i not in released]
    return {
        'candidates_collected': len(_rows(ROOT / 'data/candidates.csv')),
        'annotated': len(audited),
        'labels_changed_by_first_audit': sum(initial[i]['label'] != audited[i]['label'] for i in audited),
        'released': len(released),
        'unreleased': len(unreleased),
        'unreleased_label_counts': dict(Counter(audited[i]['label'] for i in unreleased)),
        'released_rows_whose_label_differs_from_audited_source': sum(
            row['label'] != audited[row['id']]['label'] for row in dataset
        ),
    }


def test_sensitivity(blind):
    """How the locked test predictions line up with the blind labels.

    Interpretation only: the reported metrics always use the reference labels.
    """
    finetuned = _rows(ROOT / 'artifacts/finetuned_predictions.csv')
    baseline = {r['id']: r for r in _rows(ROOT / 'artifacts/baseline_predictions.csv')}
    errors = [r for r in finetuned if r['predicted_label'] != r['gold_label']]
    baseline_missed_analysis = [
        r['id'] for r in baseline.values()
        if r['gold_label'] == 'analysis' and r['predicted_label'] != 'analysis'
    ]
    return {
        'note': 'Sensitivity check only; reported metrics use the locked reference labels.',
        'test_rows': len(finetuned),
        'blind_agrees_with_reference_on_test': sum(blind[r['id']]['label'] == r['gold_label'] for r in finetuned),
        'finetuned_agrees_with_reference': sum(r['predicted_label'] == r['gold_label'] for r in finetuned),
        'finetuned_agrees_with_blind': sum(r['predicted_label'] == blind[r['id']]['label'] for r in finetuned),
        'baseline_agrees_with_reference': sum(r['predicted_label'] == r['gold_label'] for r in baseline.values()),
        'baseline_agrees_with_blind': sum(r['predicted_label'] == blind[i]['label'] for i, r in baseline.items()),
        'baseline_missed_reference_analysis': len(baseline_missed_analysis),
        'blind_labels_on_baseline_missed_analysis': dict(Counter(blind[i]['label'] for i in baseline_missed_analysis)),
        'finetuned_errors': len(errors),
        'finetuned_errors_where_blind_matches_prediction': sorted(r['id'] for r in errors if blind[r['id']]['label'] == r['predicted_label']),
        'finetuned_errors_where_blind_matches_reference': sorted(r['id'] for r in errors if blind[r['id']]['label'] == r['gold_label']),
    }


def build_report():
    dataset = _rows(ROOT / 'data/labeled_posts.csv')
    split_of = {row['id']: s for s in SPLITS for row in _rows(ROOT / f'data/splits/{s}.csv')}
    blind = {r['id']: r for r in json.loads((CROSSCHECK / 'blind_labels.json').read_text())['rows']}
    adjudicated = json.loads((CROSSCHECK / 'adjudication.json').read_text())['rows']
    if set(blind) != {row['id'] for row in dataset}:
        raise ValueError('blind labels must cover exactly the released dataset')
    manifest = json.loads((ROOT / 'artifacts/split_manifest.json').read_text())
    source = provenance(dataset)
    return {
        'dataset_sha256': sha256(ROOT / 'data/labeled_posts.csv'),
        'dataset_matches_locked_split_manifest': sha256(ROOT / 'data/labeled_posts.csv') == manifest['dataset_sha256'],
        'reference_labels_changed': source['released_rows_whose_label_differs_from_audited_source'],
        'provenance': source,
        'deterministic_checks': deterministic_checks(dataset, split_of),
        'blind_crosscheck': crosscheck(dataset, blind),
        'adjudication': adjudication_summary(adjudicated),
        'test_sensitivity': test_sensitivity(blind),
    }


def main():
    report = build_report()
    save_json(ROOT / 'evidence/annotation_quality_audit.json', report)
    print(json.dumps({k: report[k] for k in ('dataset_matches_locked_split_manifest', 'blind_crosscheck')}, indent=2)[:1500])


if __name__ == '__main__':
    main()
