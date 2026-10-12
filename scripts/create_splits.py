from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from collections import Counter
import pandas as pd
from sklearn.model_selection import train_test_split
from takemeter.common import ROOT,save_json,sha256,verify_splits
from scripts.validate_dataset import validate

def main():
    if (ROOT/'artifacts/split_manifest.json').exists():
        verify_splits(); print('Existing locked splits verified; not overwritten.'); return
    path=ROOT/'data/labeled_posts.csv';df=pd.read_csv(path)
    errors=validate(df)
    if errors: raise ValueError(errors)
    heldout=round(len(df)*.15)
    rest,test=train_test_split(df,test_size=heldout,stratify=df.label,random_state=42)
    train,val=train_test_split(rest,test_size=heldout,stratify=rest.label,random_state=42)
    parts={'train':train,'validation':val,'test':test}
    manifest={'random_state':42,'method':'Stratified comment-level 70/15/15; test held out first','dataset_sha256':sha256(path),'splits':{},'warning':'Related stories can span partitions. This measures held-out comments, not unseen-story generalization.'}
    for name,frame in parts.items():
        out=ROOT/f'data/splits/{name}.csv';frame.to_csv(out,index=False)
        manifest['splits'][name]={'n':len(frame),'label_counts':frame.label.value_counts().to_dict(),'ids':frame.id.tolist(),'sha256':sha256(out),'story_ids':sorted(int(x) for x in frame.source_story_id.unique())}
    manifest['shared_train_test_story_count']=len(set(train.source_story_id)&set(test.source_story_id))
    save_json(ROOT/'artifacts/split_manifest.json',manifest)
    verify_splits();print({k:len(v) for k,v in parts.items()})
if __name__=='__main__': main()
