"""Require actual independent labels before calculating agreement."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import pandas as pd
from sklearn.metrics import cohen_kappa_score
from takemeter.common import ROOT, LABELS, save_json


def compute(frame):
    required = {'id', 'text', 'primary_label', 'second_annotator_label'}
    if not required <= set(frame): raise ValueError('Missing required columns')
    if frame.id.duplicated().any(): raise ValueError('Duplicate IDs')
    second = frame.second_annotator_label.fillna('').astype(str).str.strip()
    if not set(frame.primary_label) <= set(LABELS): raise ValueError('Invalid primary label')
    if not set(second[second != '']) <= set(LABELS): raise ValueError('Invalid second label')
    completed = int((second != '').sum())
    if completed != len(frame) or completed < 30:
        return {'status': 'PENDING', 'completed': completed, 'required': len(frame),
                'reason': 'A real second person must independently label the entire sample (at least 30 rows).'}
    same = frame.primary_label == second
    disagreements = frame.loc[~same, ['id', 'text', 'primary_label']].copy()
    disagreements['second_annotator_label'] = second[~same]
    pairs = disagreements.groupby(['primary_label', 'second_annotator_label']).size()
    kappa = cohen_kappa_score(frame.primary_label, second, labels=LABELS)
    return {'status': 'PASS', 'n': len(frame), 'agreement_percentage': float(same.mean()*100),
            'cohens_kappa': float(kappa) if pd.notna(kappa) else None,
            'disagreements': disagreements.to_dict(orient='records'),
            'patterns': [{'primary': a, 'second': b, 'count': int(n)} for (a, b), n in pairs.items()],
            'note': 'Agreement compares the AI-assisted reference with independent human labels; primary labels are not an independent human annotator.'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, default=ROOT/'data/inter_annotator_sample.csv')
    args = parser.parse_args()
    result = compute(pd.read_csv(args.input))
    save_json(ROOT/'artifacts/inter_annotator_agreement.json', result)
    print(result['status'], result.get('reason', f"Agreement: {result.get('agreement_percentage')}%"))

if __name__ == '__main__': main()
