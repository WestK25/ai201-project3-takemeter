"""Zero-shot baseline; sends text only, never gold labels or demonstrations."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json,re,time
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from dotenv import load_dotenv
from groq import Groq, RateLimitError
from takemeter.common import ROOT,LABELS,metrics,save_json,sha256,verify_splits

def parse_label(raw):
    text=raw.strip()
    if text.startswith('```'):
        text=re.sub(r'^```(?:json)?\s*','',text,flags=re.I)
        text=re.sub(r'\s*```$','',text)
    try:
        obj=json.loads(text)
        label=obj.get('label') if isinstance(obj,dict) else obj
    except json.JSONDecodeError:
        label=text
    if not isinstance(label,str) or label.strip().lower() not in LABELS: raise ValueError('Ambiguous or invalid baseline output')
    return label.strip().lower()

def main():
    verify_splits();load_dotenv(ROOT/'.env')
    scout=json.loads((ROOT/'evidence/scout_verification.json').read_text())
    model=scout['selected_model']
    if not model: raise RuntimeError('No verified baseline model')
    prompt=(ROOT/'prompts/baseline_prompt.txt').read_text()
    test=pd.read_csv(ROOT/'data/splits/test.csv')
    cache=ROOT/'evidence/baseline_responses';cache.mkdir(exist_ok=True)
    run={'model':model,'zero_shot':True,'prompt_sha256':sha256(ROOT/'prompts/baseline_prompt.txt'),'test_sha256':sha256(ROOT/'data/splits/test.csv'),'temperature':0,'gold_labels_sent':False,'started_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
    def predict(row):
        path=cache/f'{row.id}.json'
        if path.exists():
            saved=json.loads(path.read_text())
            if saved['model']!=model or saved['prompt_sha256']!=run['prompt_sha256'] or saved['test_sha256']!=run['test_sha256']: raise ValueError('Baseline cache provenance mismatch')
            return saved['predicted_label']
        client=Groq(timeout=90,max_retries=5)
        failures=[]
        for attempt in range(3):
            kwargs={'reasoning_effort':'low'} if model.startswith('openai/') else {}
            for request_attempt in range(8):
                try:
                    resp=client.chat.completions.create(model=model,messages=[{'role':'system','content':prompt},{'role':'user','content':row.text}],temperature=0,max_completion_tokens=2048,**kwargs)
                    break
                except RateLimitError:
                    if request_attempt == 7: raise
                    print('Groq rate limit: pausing before retry.', flush=True)
                    time.sleep(15)
            time.sleep(4)
            try: label=parse_label(resp.choices[0].message.content or '')
            except ValueError:
                failures.append(resp.model_dump());continue
            save_json(path,{**run,'id':row.id,'predicted_label':label,'response':resp.model_dump(),'parse_failures':failures})
            print(f'Completed baseline item {row.id}',flush=True)
            return label
        save_json(path.with_suffix('.failed.json'),{'id':row.id,'responses':failures})
        raise RuntimeError(f'Could not parse baseline for {row.id}')
    with ThreadPoolExecutor(max_workers=1) as pool: predictions=list(pool.map(predict,list(test.itertuples(index=False))))
    out=test[['id','text','label']].rename(columns={'label':'gold_label'})
    out['predicted_label']=predictions;out['correct']=out.gold_label==out.predicted_label;out['model']=model
    out.to_csv(ROOT/'artifacts/baseline_predictions.csv',index=False)
    score=metrics(out.gold_label.tolist(),predictions);score['model']=model
    save_json(ROOT/'artifacts/baseline_metrics.json',score)
    run.update(status='complete',n=len(out),finished_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    save_json(ROOT/'evidence/baseline_run.json',run)
    print('Baseline complete. Metrics saved; inspect only after final training selection.')
if __name__=='__main__':main()
