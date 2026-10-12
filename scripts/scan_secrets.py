"""Scan tracked files and all reachable Git blobs without printing secret values."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse,os,re,subprocess
from takemeter.common import ROOT,save_json
PATTERNS=[re.compile(rb'gsk_[A-Za-z0-9]{20,}'),re.compile(rb'gh[pousr]_[A-Za-z0-9]{20,}'),re.compile(rb'github_pat_[A-Za-z0-9_]{30,}'),re.compile(rb'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----')]

def scan(include_history=True):
    tracked=subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).split(b'\0')
    names=[n.decode() for n in tracked if n]
    issues=[];known=[]
    env=ROOT/'.env'
    if env.exists():
        for line in env.read_text().splitlines():
            if line.startswith('GROQ_API_KEY='):
                value=line.split('=',1)[1].strip().strip('\"\'')
                if value:known.append(value.encode())
    def check(data,location):
        if any(p.search(data) for p in PATTERNS) or any(value in data for value in known):issues.append({'location':location,'issue':'Credential-shaped content detected; value withheld'})
    for name in names:
        p=ROOT/name
        if name=='.env' or name.startswith(('.venv/','models/','checkpoints/','.cache/')):issues.append({'location':name,'issue':'Ignored/local-only path is tracked'})
        if p.stat().st_size>50_000_000:issues.append({'location':name,'issue':'Tracked file exceeds 50 MB'})
        check(p.read_bytes(),name)
    blobs=0
    if include_history:
        ids=subprocess.check_output(['git','rev-list','--objects','--all'],cwd=ROOT,text=True).splitlines()
        for line in ids:
            oid,_,name=line.partition(' ')
            kind=subprocess.check_output(['git','cat-file','-t',oid],cwd=ROOT,text=True).strip()
            if kind!='blob':continue
            data=subprocess.check_output(['git','cat-file','blob',oid],cwd=ROOT)
            check(data,'history:'+oid+':'+name);blobs+=1
    return {'status':'FAIL' if issues else 'PASS','tracked_files_scanned':len(names),'historical_blobs_scanned':blobs,'known_key_checked':bool(known),'secret_values_printed':False,'issues':issues}

def main():
    p=argparse.ArgumentParser();p.add_argument('--working-tree-only',action='store_true');args=p.parse_args()
    report=scan(not args.working_tree_only);save_json(ROOT/'evidence/secret_scan.json',report)
    import json
    print(json.dumps(report,indent=2));sys.exit(report['status']!='PASS')
if __name__=='__main__':main()
