from pathlib import Path
import hashlib, json, random
ROOT=Path(__file__).resolve().parents[1]
TAXONOMY=json.loads((ROOT/'takemeter/taxonomy.json').read_text())
LABELS=list(TAXONOMY)
LABEL2ID={label:i for i,label in enumerate(LABELS)}

def save_json(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')

def sha256(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def metrics(gold,pred):
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
    if len(gold)!=len(pred) or len(gold)==0: raise ValueError('Nonempty equal-length labels required')
    if not set(gold).union(pred)<=set(LABELS): raise ValueError('Unknown label')
    p,r,f,_=precision_recall_fscore_support(gold,pred,labels=LABELS,average='macro',zero_division=0)
    report=classification_report(gold,pred,labels=LABELS,output_dict=True,zero_division=0)
    return {'n':len(gold),'accuracy':accuracy_score(gold,pred),'macro_precision':p,'macro_recall':r,'macro_f1':f,'per_class':{label:report[label] for label in LABELS},'labels':LABELS,'confusion_matrix':confusion_matrix(gold,pred,labels=LABELS).tolist()}

def device_name():
    import torch
    return 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'

def set_seed(seed=42):
    import numpy as np
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def verify_splits():
    import pandas as pd
    m=json.loads((ROOT/'artifacts/split_manifest.json').read_text())
    ids=[]
    for part in ['train','validation','test']:
        path=ROOT/f'data/splits/{part}.csv'
        if sha256(path)!=m['splits'][part]['sha256']: raise ValueError(f'Locked {part} split changed')
        frame=pd.read_csv(path); ids.extend(frame.id.tolist())
        if frame.id.tolist()!=m['splits'][part]['ids']: raise ValueError('ID order mismatch')
    if len(ids)!=len(set(ids)): raise ValueError('Split overlap')
    if sha256(ROOT/'data/labeled_posts.csv')!=m['dataset_sha256']: raise ValueError('Dataset changed after lock')
    return m
