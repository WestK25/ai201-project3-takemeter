"""Verify exact required Scout availability; never print credentials."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json, time
from dotenv import load_dotenv
from groq import Groq, APIStatusError
from takemeter.common import ROOT, save_json
SCOUT='meta-llama/llama-4-scout-17b-16e-instruct'
REPLACEMENT='openai/gpt-oss-120b'

def main():
    load_dotenv(ROOT/'.env')
    client=Groq(timeout=45,max_retries=2)
    models=[m.id for m in client.models.list().data]
    report={'attempted_model':SCOUT,'checked_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'documentation':'https://console.groq.com/docs/deprecations','documented_retirement_date':'2026-07-17','available_models':models,'request':{'messages':[{'role':'user','content':'Reply with OK.'}],'max_completion_tokens':16}}
    try:
        res=client.chat.completions.create(model=SCOUT,messages=report['request']['messages'],max_completion_tokens=16,temperature=0)
        report.update(status='available',selected_model=SCOUT,response=res.model_dump())
    except APIStatusError as exc:
        # Save response body only: request headers can contain secrets.
        body=exc.body
        report.update(status='unavailable',http_status=exc.status_code,error_body=body)
        code=(body.get('error',body).get('code','') if isinstance(body,dict) else '')
        unavailable=exc.status_code==404 or code in ['model_not_found','model_decommissioned','model_not_active','model_not_available']
        report['genuine_unavailability']=unavailable
        report['selected_model']=REPLACEMENT if unavailable else None
        save_json(ROOT/'evidence/scout_verification.json',report)
        if not unavailable: raise RuntimeError('Scout failed for a reason other than unavailability; not substituting') from None
    save_json(ROOT/'evidence/scout_verification.json',report)
    print(json.dumps({'status':report['status'],'selected_model':report['selected_model'],'available_models':models},indent=2))
if __name__=='__main__': main()
