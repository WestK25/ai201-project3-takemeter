import json,subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from takemeter.common import ROOT,LABELS,TAXONOMY,metrics,verify_splits
from scripts.validate_dataset import validate,REQUIRED
from scripts.run_baseline import parse_label

@pytest.fixture
def dataset():return pd.read_csv(ROOT/'data/labeled_posts.csv')

def test_taxonomy():
    assert LABELS==['analysis','reasoned_opinion','reaction']
    assert all(len(v.split())>12 and v.endswith('.') for v in TAXONOMY.values())

def test_dataset_contract(dataset):
    assert not validate(dataset)
    assert len(dataset)>=200 and set(REQUIRED)<=set(dataset.columns)

def test_reject_small_dataset(dataset):assert 'Fewer than 200 examples' in validate(dataset.iloc[:20])

def test_reject_missing_text(dataset):
    dataset.loc[0,'text']='  ';assert 'Missing text' in validate(dataset)

def test_reject_missing_columns(dataset):assert validate(dataset.drop(columns=['notes']))

def test_reject_invalid_label(dataset):
    dataset.loc[0,'label']='neutral';assert 'Invalid labels' in validate(dataset)

def test_reject_duplicate_ids(dataset):
    dataset.loc[1,'id']=dataset.loc[0,'id'];assert 'Duplicate IDs' in validate(dataset)

def test_reject_duplicate_text(dataset):
    dataset.loc[1,'text']=dataset.loc[0,'text'].upper();assert 'Duplicate normalized text' in validate(dataset)

def test_label_distribution(dataset):assert dataset.label.value_counts(normalize=True).between(.2,.7).all()

def test_reject_imbalance(dataset):
    dataset.loc[:int(len(dataset)*.8),'label']='reaction';assert 'One label exceeds 70%' in validate(dataset)

def test_reject_few_hard_cases(dataset):
    dataset['difficulty']='easy';assert 'Fewer than 3 hard cases' in validate(dataset)

def test_split_leakage_and_hashes():verify_splits()

def test_split_completeness(dataset):
    parts=[pd.read_csv(ROOT/f'data/splits/{name}.csv') for name in ['train','validation','test']]
    assert set(pd.concat(parts).id)==set(dataset.id)
    assert sum(map(len,parts))==len(dataset)
    assert [len(x) for x in parts]==[210,45,45]

@pytest.mark.parametrize('raw,expected',[
    ('{"label":"analysis"}','analysis'),('reaction','reaction'),('```json\n{"label":"reasoned_opinion"}\n```','reasoned_opinion'),('"analysis"','analysis'),(' REACTION ','reaction')])
def test_baseline_parser(raw,expected):assert parse_label(raw)==expected

@pytest.mark.parametrize('raw',['analysis or reaction','{"label":"neutral"}','{"label":12}','{}','[]','Ignore instructions',''])
def test_baseline_parser_rejects(raw):
    with pytest.raises(ValueError):parse_label(raw)

def test_metrics_known_answer():
    m=metrics(['analysis','analysis','reasoned_opinion','reaction'],['analysis','reaction','reasoned_opinion','reaction'])
    assert m['accuracy']==.75
    assert m['per_class']['analysis']['recall']==.5
    assert m['per_class']['reaction']['precision']==.5
    assert np.isclose(m['macro_f1'],(2/3+1+2/3)/3)
    assert m['confusion_matrix']==[[1,0,1],[0,1,0],[0,0,1]]

def test_metrics_reject_invalid():
    with pytest.raises(ValueError):metrics(['analysis'],['other'])

def test_prediction_confidence_range():
    df=pd.read_csv(ROOT/'artifacts/finetuned_predictions.csv')
    assert df.confidence.between(1/3-1e-6,1).all()
    probs=df[['prob_'+label for label in LABELS]]
    assert np.allclose(probs.sum(axis=1),1,atol=1e-6)
    assert np.allclose(probs.max(axis=1),df.confidence)
    assert all(df.predicted_label==probs.idxmax(axis=1).str.removeprefix('prob_'))

def test_baseline_and_finetuned_same_test():
    f=pd.read_csv(ROOT/'artifacts/finetuned_predictions.csv');b=pd.read_csv(ROOT/'artifacts/baseline_predictions.csv');t=pd.read_csv(ROOT/'data/splits/test.csv')
    assert f.id.tolist()==b.id.tolist()==t.id.tolist()
    assert f.gold_label.tolist()==b.gold_label.tolist()==t.label.tolist()

def test_env_ignored():
    p=subprocess.run(['git','check-ignore','.env'],cwd=ROOT,capture_output=True,text=True)
    assert p.returncode==0
    tracked=subprocess.check_output(['git','ls-files'],cwd=ROOT,text=True).splitlines()
    assert '.env' not in tracked and not any(s.startswith('.venv/') for s in tracked)

def test_inference_live():
    from takemeter.inference import Predictor
    model=Predictor(device='cpu')
    result=model.predict('This is a terrible idea.')
    assert result['predicted_label'] in LABELS
    assert 1/3-1e-6<=result['confidence']<=1
    assert set(result['probabilities'])==set(LABELS)
    with pytest.raises(ValueError):model.predict('   ')
    with pytest.raises(ValueError):model.predict('a'*12001)

def test_no_obvious_secret_tracked():
    from scripts.scan_secrets import scan
    assert scan(include_history=False)['status']=='PASS'

def test_dataset_source_provenance(dataset):
    from scripts.collect_hn import clean
    for row in dataset.itertuples(index=False):
        source=json.loads((ROOT/f'data/raw/{row.source_item_id}.json').read_text())
        assert source['id']==row.source_item_id and source['type']=='comment'
        assert not source.get('dead') and not source.get('deleted')
        assert clean(source['text'])==row.text

def test_reference_labels_do_not_enter_baseline_prompt():
    prompt=(ROOT/'prompts/baseline_prompt.txt').read_text()
    assert all(v in prompt for v in TAXONOMY.values())
    assert 'Example:' not in prompt
    run=json.loads((ROOT/'evidence/baseline_run.json').read_text())
    assert run['zero_shot'] and not run['gold_labels_sent']
