"""Disclosed Qwen initial annotations, independent of the baseline model family.
Human review is not implied by this automated annotation pass.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse, csv, json, time
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv
from groq import Groq
from takemeter.common import ROOT,LABELS,save_json,sha256
MODEL='qwen/qwen3.8-27b'

def annotate(batch):
    key='_'.join(r['id'] for r in batch)
    import hashlib
    file=ROOT/'evidence/annotation_responses'/f'{hashlib.sha256(key.encode()).hexdigest()[:16]}.json'
    if file.exists(): return json.loads(file.read_text())['parsed']
    client=Groq(timeout=120,max_retries=5)
    prompt=(ROOT/'prompts/annotation_prompt.txt').read_text()
    for attempt in range(3):
        resp=client.chat.completions.create(model=MODEL,messages=[{'role':'system','content':prompt},{'role':'user','content':json.dumps([{'id':r['id'],'text':r['text']} for r in batch],ensure_ascii=False)}],temperature=0,max_completion_tokens=2048,response_format={'type':'json_object'})
        try:
            parsed=json.loads(resp.choices[0].message.content)['rows']
            assert len(parsed)==len(batch) and {r['id'] for r in parsed}=={r['id'] for r in batch}
            assert all(r['label'] in LABELS+['exclude'] and r['difficulty'] in ['easy','medium','hard'] and r['notes'].strip() for r in parsed)
        except (ValueError,KeyError,AssertionError,TypeError):
            if attempt==2: raise
            continue
        save_json(file,{'model':MODEL,'input_ids':[r['id'] for r in batch],'prompt_sha256':sha256(ROOT/'prompts/annotation_prompt.txt'),'parsed':parsed,'response':resp.model_dump(),'created_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())})
        print(f'Annotated {len(parsed)} comments: {batch[0]["id"]}',flush=True)
        return parsed

def main():
    p=argparse.ArgumentParser(); p.add_argument('--limit',type=int,default=400); args=p.parse_args()
    load_dotenv(ROOT/'.env')
    rows=list(csv.DictReader((ROOT/'data/candidates.csv').open()))[:args.limit]
    batches=[rows[i:i+10] for i in range(0,len(rows),10)]
    with ThreadPoolExecutor(max_workers=2) as pool: annotations=[r for batch in pool.map(annotate,batches) for r in batch]
    byid={r['id']:r for r in annotations}
    merged=[dict(row,**{k:byid[row['id']][k] for k in ['label','difficulty','notes']},ai_assisted=True,annotation_model=MODEL) for row in rows]
    with (ROOT/'data/initial_annotations.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(merged[0]));w.writeheader();w.writerows(merged)
    from collections import Counter
    print(json.dumps(dict(Counter(r['label'] for r in merged)),indent=2))
if __name__=='__main__': main()
