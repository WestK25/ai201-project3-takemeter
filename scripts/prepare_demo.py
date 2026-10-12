"""Select real examples and rerun them against the current saved checkpoint."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import pandas as pd
from takemeter.common import ROOT, LABELS, save_json, sha256
from takemeter.inference import Predictor


def main():
    frame = pd.read_csv(ROOT/'artifacts/finetuned_predictions.csv')
    reference = pd.read_csv(ROOT/'data/splits/test.csv').set_index('id')
    frame['length'] = frame.text.str.len()
    chosen = []
    for label in LABELS:
        rows = frame[(frame.gold_label==label) & frame.correct].sort_values('length')
        if len(rows): chosen.append(rows.iloc[0])
    reviewed = json.loads((ROOT/'evidence/error_case_interpretations.json').read_text())
    chosen.append(frame[frame.id == reviewed[0]['id']].iloc[0])
    predictor = Predictor(); items = []
    weights_hash = sha256(ROOT/'models/takemeter/model.safetensors')
    for row in chosen:
        output = predictor.predict(row.text)
        assert output['predicted_label'] == row.predicted_label
        items.append({'id':row.id, 'text':row.text, 'gold_label':row.gold_label, **output,
                      'correct':row.gold_label==output['predicted_label'],
                      'reference_note':reference.loc[row.id,'notes'], 'source_url':reference.loc[row.id,'source_url'],
                      'weights_sha256':weights_hash})
    save_json(ROOT/'data/demo_examples.json', items)
    print(f'Reran {len(items)} real demo examples using the selected saved model.')

if __name__ == '__main__': main()
