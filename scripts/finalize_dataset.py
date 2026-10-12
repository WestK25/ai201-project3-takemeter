"""Build a balanced dataset from recorded AI annotations and explicit review corrections."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json,random
import pandas as pd
from takemeter.common import ROOT,LABELS,save_json,sha256
from scripts.validate_dataset import validate,REQUIRED

def main():
    if (ROOT/'artifacts/split_manifest.json').exists():raise RuntimeError('Splits locked; do not edit labels after evaluation')
    initial=pd.read_csv(ROOT/'data/initial_annotations.csv').fillna('')
    reviewed=json.loads((ROOT/'evidence/codex_review.json').read_text())['items']
    corrections=[];corrected=initial.set_index('id',drop=False).copy()
    for item in reviewed:
        id=item['id']
        if id not in corrected.index:raise ValueError('Reviewed ID missing from annotations')
        old=corrected.loc[id,'label']
        if old!=item['label']:corrections.append({'id':id,'initial_label':old,'final_label':item['label'],'reason':item['notes'],'reviewer':'Codex AI'})
        for k in ['label','difficulty','notes']:corrected.loc[id,k]=item[k]
    corrected.reset_index(drop=True).to_csv(ROOT/'data/audited_annotations.csv',index=False)
    keep=[];rng=random.Random(42);reviewed_ids={x['id'] for x in reviewed}
    for label in LABELS:
        pool=corrected[corrected.label.eq(label)]
        if len(pool)<100:raise RuntimeError(f'Need 100 {label} examples; found {len(pool)}. Collect/annotate more, never relabel for balance.')
        # Deliberately retain reviewed examples, then fill the quota randomly.
        forced=pool[pool.id.isin(reviewed_ids)].id.tolist()
        if len(forced)>100:forced=rng.sample(forced,100)
        rest=pool[~pool.id.isin(forced)].id.tolist()
        keep+=forced+rng.sample(rest,100-len(forced))
    rng.shuffle(keep)
    final=corrected.loc[keep,REQUIRED].reset_index(drop=True)
    final['ai_assisted']=True
    errors=validate(final)
    if errors:raise ValueError(errors)
    final.to_csv(ROOT/'data/labeled_posts.csv',index=False)
    coll=json.loads((ROOT/'evidence/collection.json').read_text())
    audit={'status':'PASS','total_examples':len(final),'label_counts':final.label.value_counts().to_dict(),'label_percentages':(final.label.value_counts(normalize=True)*100).to_dict(),'ai_assisted_count':len(final),'human_all_rows_reviewed':False,'human_sample_review_status':json.loads((ROOT/'evidence/human_review.json').read_text())['boundaries_and_examples']['status'],'hard_case_count':int(final.difficulty.eq('hard').sum()),'duplicates_removed_during_collection':coll['duplicates_removed'],'duplicate_ids_final':int(final.id.duplicated().sum()),'duplicate_texts_final':int(final.text.str.casefold().duplicated().sum()),'initial_annotation_model':'qwen/qwen3.8-27b + Codex','initial_source_counts':initial.annotation_model.value_counts().to_dict(),'final_initial_source_counts':corrected.loc[keep,'annotation_model'].value_counts().to_dict(),'initial_annotated_count':len(initial),'initial_label_counts':initial.label.value_counts().to_dict(),'audited_pool_counts':corrected.label.value_counts().to_dict(),'reviewer':'Codex AI','codex_full_text_review_count':len(reviewed),'reviewed_examples_retained':int(final.id.isin(reviewed_ids).sum()),'corrections':corrections,'correction_count':len(corrections),'corrections_retained':int(final.id.isin([x['id'] for x in corrections]).sum()),'excluded_count':int(corrected.label.eq('exclude').sum()),'story_count':int(final.source_story_id.nunique()),'dataset_sha256':sha256(ROOT/'data/labeled_posts.csv'),'selection':'100 examples per label; retain reviewed eligible examples, then seed-42 random fill. Artificially balanced, not community prevalence.','limitations':['AI-assisted reference labels are not independent expert ground truth.','Ambiguous reasoning-depth boundaries remain subjective.','The reviewed sample is deliberately retained, which makes it unrepresentative of HN prevalence.'],'unresolved_consistency_issues':[]}
    save_json(ROOT/'evidence/annotation_audit.json',audit)
    lines=['# My annotation audit','','I used Qwen for 170 initial annotations and Codex for 206 additional initial annotations. Codex also performed a full-text consistency review of 86 Qwen-annotated comments. These are AI reviews; I track my own human review separately.','',f"I retained {len(final)} comments from {audit['story_count']} stories, with 100 examples per label (33.33% each). All {len(final)} labels are AI-assisted. There are {audit['hard_case_count']} hard cases.",'',f"Codex inspected {len(reviewed)} full comments, made {len(corrections)} label corrections in the candidate pool, and retained {audit['reviewed_examples_retained']} inspected examples in the dataset. The initial model was {audit['initial_annotation_model']}; the zero-shot baseline uses a different model family.",'','I checked IDs, missing fields, normalized exact duplicates, source URLs, class balance, and hard-case count. No validation errors remained. I preserve original and corrected labels in separate CSVs.','',f"I removed {coll['duplicates_removed']} normalized exact duplicates during collection. The final CSV has no duplicate IDs or normalized exact text. I have not claimed that fuzzy similarity guarantees independence.",'','## Corrections','']
    for c in corrections:lines.append(f"- {c['id']}: {c['initial_label']} → {c['final_label']}. {c['reason']}")
    lines+=['','## Limits','','I balanced the dataset intentionally, so the label proportions do not estimate real Hacker News prevalence. I evaluate agreement with AI-assisted reference labels, not an objective measure of reasoning quality. Human review and independent inter-annotator agreement must be reported separately.']
    (ROOT/'evidence/annotation_audit.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:audit[k] for k in ['total_examples','label_counts','hard_case_count','story_count','correction_count']},indent=2))
if __name__=='__main__':main()
