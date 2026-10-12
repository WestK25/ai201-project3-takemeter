"""Rebuild the initial annotation CSV from preserved API responses and Codex labels."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import csv,json
from takemeter.common import ROOT,save_json

def main():
    annotations={}
    for p in sorted((ROOT/'evidence/annotation_responses').glob('*.json')):
        response=json.loads(p.read_text())
        for row in response['parsed']:
            if row['id'] in annotations:raise ValueError('Duplicate annotation')
            annotations[row['id']]={**row,'annotation_model':response['model']}
    for row in csv.DictReader((ROOT/'data/codex_supplemental_labels.tsv').open(),delimiter='\t'):
        if row['id'] in annotations:raise ValueError('Overlapping supplemental annotation')
        annotations[row['id']]={**row,'annotation_model':'Codex'}
    candidates=list(csv.DictReader((ROOT/'data/candidates.csv').open()))
    merged=[]
    for row in candidates:
        if row['id'] in annotations:merged.append({**row,**annotations[row['id']],'ai_assisted':True})
    if len(merged)!=len(annotations):raise ValueError('Annotation without source comment')
    with (ROOT/'data/initial_annotations.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(merged[0]));w.writeheader();w.writerows(merged)
    from collections import Counter
    save_json(ROOT/'evidence/annotation_provenance.json',{'initial_annotated_count':len(merged),'initial_source_counts':dict(Counter(r['annotation_model'] for r in merged)),'codex_review_count':len(json.loads((ROOT/'evidence/codex_review.json').read_text())['items']),'human_annotations_claimed':False,'notes':'Qwen produced 170 cached annotations before a rate-limit failure. Codex directly annotated 206 additional real comments from full text. Codex also reviewed 86 Qwen-annotated comments, including a 36-comment pilot completed before the Qwen pass. All source text comes from the saved HN API collection.'})
    print('Assembled',len(merged),'initial annotations')
if __name__=='__main__':main()
