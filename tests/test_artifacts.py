import re
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from takemeter.common import ROOT, LABELS, metrics, sha256


def load(path): return json.loads((ROOT/path).read_text())

def test_saved_metrics_match_predictions():
    test = pd.read_csv(ROOT/'data/splits/test.csv')
    for name in ['baseline', 'finetuned']:
        frame = pd.read_csv(ROOT/f'artifacts/{name}_predictions.csv')
        stored = load(f'artifacts/{name}_metrics.json')
        assert frame.id.tolist() == test.id.tolist()
        assert frame.gold_label.tolist() == test.label.tolist()
        measured = metrics(frame.gold_label.tolist(), frame.predicted_label.tolist())
        for key in measured: assert measured[key] == stored[key]


def test_baseline_response_cache_provenance():
    from scripts.run_baseline import parse_label
    frame = pd.read_csv(ROOT/'artifacts/baseline_predictions.csv')
    for row in frame.itertuples():
        response = load(f'evidence/baseline_responses/{row.id}.json')
        assert response['test_sha256'] == sha256(ROOT/'data/splits/test.csv')
        assert response['prompt_sha256'] == sha256(ROOT/'prompts/baseline_prompt.txt')
        assert parse_label(response['response']['choices'][0]['message']['content']) == row.predicted_label
        assert response['model'] == row.model


def test_model_selection_precedes_test_and_matches_weights():
    selected = load('artifacts/model_selection.json'); final = load('artifacts/finetuned_metrics.json')
    assert selected['weights_sha256'] == final['weights_sha256'] == sha256(ROOT/'models/takemeter/model.safetensors')
    assert selected['locked_at_utc'] < final['evaluated_at_utc']
    assert selected['test_metrics_seen'] is False
    config = load('artifacts/training_config.json')
    assert config['status'] == 'complete' and config['test_used_for_selection'] is False
    history = load('artifacts/training_history.json')
    assert config['best_validation_macro_f1'] == max(row['validation_metrics']['macro_f1'] for row in history)


def test_plots_are_valid_nonempty_images():
    for name in ['confusion_matrix.png', 'calibration_plot.png']:
        with Image.open(ROOT/name) as image:
            image.verify()
        with Image.open(ROOT/name) as image:
            assert image.width >= 600 and image.height >= 400
            assert np.asarray(image).std() > 5


def test_interface_evidence_matches_demo():
    smoke = load('evidence/interface_smoke_test.json')
    demo = load('data/demo_examples.json')
    assert smoke['status'] == 'PASS' and smoke['process_stopped_cleanly'] and smoke['empty_input_rejected']
    assert smoke['http_status'] == 200
    assert smoke['weights_sha256'] == sha256(ROOT/'models/takemeter/model.safetensors')
    assert [row['id'] for row in smoke['examples']] == [row['id'] for row in demo]
    assert len(demo) >= 4 and any(not row['correct'] for row in demo)


def test_error_cases_are_real_and_pattern_counts_reconcile():
    analysis = load('evidence/error_analysis.json')
    errors = pd.read_csv(ROOT/'artifacts/errors.csv').set_index('id')
    assert analysis['n_errors'] == len(errors) == sum(p['count'] for p in analysis['confusion_pairs'])
    assert len(analysis['cases']) >= 3
    for case in analysis['cases']:
        assert case['text'] == errors.loc[case['id'], 'text']
        assert case['gold_label'] != case['predicted_label']
        assert case['predicted_label'] == errors.loc[case['id'], 'predicted_label']


def test_calibration_matches_all_predictions():
    calibration = load('artifacts/calibration.json')
    frame = pd.read_csv(ROOT/'artifacts/finetuned_predictions.csv')
    assert sum(row['count'] for row in calibration['bins']) == len(frame)
    assert np.isclose(calibration['ece'], sum(row['count']*abs(row['gap']) for row in calibration['bins'] if row['count'])/len(frame))
    assert calibration['predictions_sha256'] == sha256(ROOT/'artifacts/finetuned_predictions.csv')


def test_independent_sample_is_real_and_blind():
    sample = pd.read_csv(ROOT/'data/inter_annotator_sample.csv')
    blind = pd.read_csv(ROOT/'data/inter_annotator_blind.csv')
    reference = pd.read_csv(ROOT/'data/labeled_posts.csv').set_index('id')
    assert len(sample) == 36 and not sample.id.duplicated().any()
    assert 'primary_label' not in blind
    assert blind.id.tolist() == sample.id.tolist()
    for row in sample.itertuples():
        assert row.text == reference.loc[row.id, 'text']
        assert row.primary_label == reference.loc[row.id, 'label']


def test_readme_has_current_metrics_and_no_false_demo_claim():
    readme = (ROOT/'README.md').read_text()
    for name in ['baseline', 'finetuned']:
        score = load(f'artifacts/{name}_metrics.json')
        assert f"{score['accuracy']:.2%}" in readme
        assert f"{score['macro_f1']:.4f}" in readme
    # The recording exists, so the Demo Video section must link to it and the placeholder must be gone.
    demo = readme.split('## Demo Video', 1)[1].split('\n## ', 1)[0]
    assert 'https://drive.google.com/file/d/15D5aXjUnldICBgQcFbAYllkazDtHRWU0/view' in demo
    assert 'ADD LINK AFTER RECORDING' not in readme
    assert '| Gold / predicted | analysis | reasoned_opinion | reaction |' in readme
