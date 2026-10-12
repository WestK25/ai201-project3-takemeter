from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from takemeter.common import ROOT, LABELS

if __name__ == '__main__':
    path = ROOT/'data/inter_annotator_sample.csv'
    if path.exists():
        print('Existing sample preserved; no labels overwritten.')
    else:
        frame = pd.read_csv(ROOT/'data/labeled_posts.csv')
        sample = pd.concat([frame[frame.label == label].sample(12, random_state=42) for label in LABELS])
        sample = sample.sample(frac=1, random_state=42)[['id', 'text', 'label']].rename(columns={'label':'primary_label'})
        sample['second_annotator_label'] = ''
        sample.to_csv(path, index=False)
        sample.drop(columns='primary_label').to_csv(ROOT/'data/inter_annotator_blind.csv', index=False)
        print('Prepared 36 examples, 12 per reference class. Second-person labels remain blank.')
