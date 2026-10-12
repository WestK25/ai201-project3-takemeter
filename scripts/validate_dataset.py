from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse,json
import pandas as pd
from takemeter.common import ROOT,LABELS,save_json
REQUIRED=['id','text','label','notes','source_item_id','source_story_id','source_url','ai_assisted','difficulty']
def validate(df):
    errors=[]
    missing=set(REQUIRED)-set(df.columns)
    if missing: return ['Missing columns: '+', '.join(sorted(missing))]
    if len(df)<200: errors.append('Fewer than 200 examples')
    for field in ['id','text','label','notes','source_item_id','source_story_id','source_url','difficulty','ai_assisted']:
        if df[field].isna().any() or df[field].astype(str).str.strip().eq('').any(): errors.append('Missing '+field)
    if not set(df.label)<=set(LABELS): errors.append('Invalid labels')
    if set(df.label)!=set(LABELS): errors.append('Fewer than 3 valid labels')
    if df.id.duplicated().any(): errors.append('Duplicate IDs')
    if df.text.fillna('').str.strip().str.casefold().duplicated().any(): errors.append('Duplicate normalized text')
    if len(df) and df.label.value_counts(normalize=True).max()>0.70: errors.append('One label exceeds 70%')
    if not set(df.difficulty)<=set(['easy','medium','hard']): errors.append('Invalid difficulty')
    if df.difficulty.eq('hard').sum()<3: errors.append('Fewer than 3 hard cases')
    if not df.source_url.astype(str).str.fullmatch(r'https://news\.ycombinator\.com/item\?id=\d+').all(): errors.append('Invalid source URLs')
    if not (df.id=='hn_'+df.source_item_id.astype(str)).all(): errors.append('Source ID mismatch')
    return errors

def main():
    p=argparse.ArgumentParser();p.add_argument('--path',type=Path,default=ROOT/'data/labeled_posts.csv');args=p.parse_args()
    df=pd.read_csv(args.path);errors=validate(df)
    report={'status':'FAIL' if errors else 'PASS','count':len(df),'label_counts':df.label.value_counts().to_dict(),'errors':errors}
    save_json(ROOT/'evidence/dataset_validation.json',report)
    print(json.dumps(report,indent=2));sys.exit(bool(errors))
if __name__=='__main__':main()
