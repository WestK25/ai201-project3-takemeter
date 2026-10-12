"""Collect public HN comments with provenance, resumable raw cache, and cleaning."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import csv, hashlib, html, json, random, re, time
import requests
from bs4 import BeautifulSoup
ROOT=Path(__file__).resolve().parents[1]
API='https://hacker-news.firebaseio.com/v0/'

def clean(text):
    soup=BeautifulSoup(text or '', 'html.parser')
    for tag in soup(['script','style']): tag.decompose()
    return re.sub(r'\s+', ' ', html.unescape(soup.get_text(' ',strip=True))).strip()

def get_item(item_id):
    path=ROOT/'data/raw'/f'{item_id}.json'
    if path.exists(): return json.loads(path.read_text())
    for attempt in range(4):
        try:
            resp=requests.get(f'{API}item/{item_id}.json',timeout=30)
            resp.raise_for_status()
            obj=resp.json()
            path.write_text(json.dumps(obj,ensure_ascii=False)+'\n')
            return obj
        except requests.RequestException:
            if attempt==3: raise
            time.sleep(2**attempt)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stories',type=int,default=32)
    p.add_argument('--per-story',type=int,default=32)
    args=p.parse_args()
    (ROOT/'data/raw').mkdir(parents=True,exist_ok=True)
    feeds={}
    for feed in ['topstories','beststories','askstories','showstories']:
        res=requests.get(API+feed+'.json',timeout=30); res.raise_for_status()
        feeds[feed]=res.json()[:100]
    (ROOT/'data/raw/feeds.json').write_text(json.dumps(feeds,indent=2)+'\n')
    # Round-robin across feeds, so Ask/Show aren't displaced by top stories.
    ids=list(dict.fromkeys(i for group in zip(*feeds.values()) for i in group))
    stories=[]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for obj in pool.map(get_item,ids[:160]):
            if obj and obj.get('type')=='story' and obj.get('descendants',0)>=12 and not obj.get('dead'):
                stories.append(obj)
            if len(stories)>=args.stories: break
    rows=[]; seen=set(); duplicates=0; excluded=0
    rng=random.Random(42)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for story in stories:
            queue=list(story.get('kids',[])); rng.shuffle(queue)
            accepted=0; visited=set()
            while queue and accepted<args.per_story:
                batch=[i for i in queue[:24] if i not in visited]; queue=queue[24:]
                visited.update(batch)
                for obj in pool.map(get_item,batch):
                    if not obj: continue
                    queue.extend(obj.get('kids',[]))
                    if obj.get('dead') or obj.get('deleted') or obj.get('type')!='comment': excluded+=1; continue
                    text=clean(obj.get('text',''))
                    if not 25<=len(text)<=2000 or len(text.split())<5: excluded+=1; continue
                    norm=text.casefold()
                    if norm in seen: duplicates+=1; continue
                    if accepted>=args.per_story: continue
                    seen.add(norm); accepted+=1
                    rows.append({'id':f"hn_{obj['id']}",'text':text,'source_item_id':obj['id'],'source_story_id':story['id'],'source_url':f"https://news.ycombinator.com/item?id={obj['id']}",'story_title':story.get('title','')})
            print(f"{story['id']}: {accepted} comments; total={len(rows)}",flush=True)
    rng.shuffle(rows)
    with (ROOT/'data/candidates.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    report={'api':API,'stories':[{k:s.get(k) for k in ['id','title','url','time']} for s in stories],'candidate_count':len(rows),'duplicates_removed':duplicates,'excluded_by_cleaning':excluded,'seed':42,'selection':'Round-robin feed stories; shuffled top-level comments followed by replies; 25–2000 characters; >=5 words','collected_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
    (ROOT/'evidence/collection.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__': main()
