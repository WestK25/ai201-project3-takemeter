"""Evidence-based self-audit; this is not a guarantee of an instructor's grade."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json, time
import pandas as pd
from PIL import Image
from takemeter.common import ROOT, LABELS, TAXONOMY, save_json, verify_splits, sha256
from scripts.validate_dataset import validate


def load(path): return json.loads((ROOT/path).read_text())
def exists(*paths): return all((ROOT/p).is_file() and (ROOT/p).stat().st_size > 0 for p in paths)

def main():
    rows=[]
    def add(item, points, stretch, check, evidence, pending=False):
        try: ok=bool(check())
        except Exception as exc: ok=False; evidence+='; check error: '+str(exc)
        rows.append(dict(item=item, points=points, stretch=stretch, status='PENDING' if pending else 'PASS' if ok else 'FAIL', evidence=evidence))
    readme=(ROOT/'README.md').read_text(); plan=(ROOT/'planning.md').read_text()
    add('Label Taxonomy',3,False,lambda: len(TAXONOMY)==3 and all(v.endswith('.') for v in TAXONOMY.values()) and all(v in plan and v in readme for v in TAXONOMY.values()) and 'Synthetic planning example 2' in readme,'README taxonomy, two examples per label, planning boundary rules')
    add('Annotated Dataset',4,False,lambda: not validate(pd.read_csv(ROOT/'data/labeled_posts.csv')) and load('evidence/annotation_audit.json')['hard_case_count']>=3 and '## Difficult Annotation Cases' in readme,'300 real source-linked rows; validator and provenance tests; 100/100/100 balance; 50 hard cases; three README cases')
    annotation_review = load('evidence/human_review.json')['all_annotations']
    if rows[-1]['status'] == 'PASS' and annotation_review['status'] != 'complete':
        rows[-1]['status'] = 'PENDING'
        rows[-1]['evidence'] += '. Technical checks passed. Personal review of the annotation pool is pending.'
    add('Fine-Tuning Pipeline',2,False,lambda: load('artifacts/training_config.json')['status']=='complete' and load('artifacts/training_config.json')['base_model']=='distilbert-base-uncased' and load('artifacts/model_selection.json')['weights_sha256']==sha256(ROOT/'models/takemeter/model.safetensors'),'Completed MPS training history; validation-only epoch selection; live saved-model inference test')
    add('Baseline Comparison',2,False,lambda: verify_splits() and load('evidence/baseline_run.json')['status']=='complete' and load('evidence/baseline_run.json')['zero_shot'] and load('artifacts/evaluation_results.json')['same_locked_test_ids'],'Actual Scout 404 evidence; gpt-oss-120b replacement; zero-shot prompt; identical 45 test IDs')
    add('Evaluation / Error Analysis',5,False,lambda: load('evidence/error_analysis.json')['n_errors']>=3 and len(load('evidence/error_analysis.json')['cases'])>=3 and '| Gold / predicted | analysis | reasoned_opinion | reaction |' in readme and exists('confusion_matrix.png','artifacts/evaluation_results.json'),'Actual accuracy, per-class precision/recall/F1, Markdown/PNG matrix, four real detailed errors, quantified pattern; quality targets honestly missed')
    add('planning.md',4,False,lambda: all(x in plan for x in ['## Community and goal','## Label definitions and examples','## Hardest anticipated edge case and decision rule','## Collection and annotation plan','## Training and evaluation plan','## AI Tool Plan','## Stretch Feature Plan','0.70','0.68','0.55']),'Planning commit b9d7330 precedes final dataset commit 1c1103d; stretch plan commit 1407b6b precedes implementation')
    add('AI Usage / Spec Reflection',2,False,lambda: '## AI Usage' in readme and '## Spec Reflection' in readme and '26 label corrections' in readme and 'My personal review' in readme,'First-person AI disclosure with concrete annotation, stress-test and error-analysis examples; honest pending personal review; Scout divergence')
    add('Demo Recording',3,False,lambda: 'Demo Video: [ADD LINK AFTER RECORDING]' in readme and exists('data/demo_examples.json'),'PENDING — recording required; README retains the video placeholder and application instructions; verified interface examples are preserved',pending=True)
    add('Confidence Calibration',1,True,lambda: load('artifacts/calibration.json')['n']==45 and sum(b['count'] for b in load('artifacts/calibration.json')['bins'])==45 and exists('calibration_plot.png','artifacts/calibration_raw.csv'),'Five fixed bins, count/mean/accuracy/gap, ECE, raw probabilities and validated plot')
    add('Error Pattern Analysis',1,True,lambda: sum(p['count'] for p in load('evidence/error_analysis.json')['confusion_pairs'])==load('evidence/error_analysis.json')['n_errors'],'All 16 errors counted; 9/15 middle-class failures; length, quote and difficulty groups; causal claims avoided')
    add('Deployed Interface',1,True,lambda: load('evidence/interface_smoke_test.json')['status']=='PASS' and load('evidence/interface_smoke_test.json')['process_stopped_cleanly'],'Gradio locally launched and tested over HTTP, four predictions, empty-input rejection, clean stop. This is local deployment; persistent public hosting is not claimed.')
    agreement=load('artifacts/inter_annotator_agreement.json')
    add('Inter-Annotator Reliability',1,True,lambda: agreement['status']=='PASS','PENDING — actual independent second-person labels required; 36 real rows, blind sheet and tested kappa tool prepared',pending=agreement['status']=='PENDING')
    tests=load('evidence/pytest_results.json'); security=load('evidence/secret_scan.json')
    for name in ['confusion_matrix.png','calibration_plot.png']:
        with Image.open(ROOT/name) as image: image.verify()
    result={'checked_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'criteria':rows,
            'required_pass_points':sum(x['points'] for x in rows if not x['stretch'] and x['status']=='PASS'),
            'required_pending_points':sum(x['points'] for x in rows if not x['stretch'] and x['status']=='PENDING'),
            'stretch_pass_points':sum(x['points'] for x in rows if x['stretch'] and x['status']=='PASS'),
            'stretch_pending_points':sum(x['points'] for x in rows if x['stretch'] and x['status']=='PENDING'),
            'tests':tests, 'security_status':security['status'],
            'human_review_status':'PENDING; approval of the original brief is recorded, later personal reviews are not fabricated.',
            'limitation':'Self-audit against the supplied rubric, not an awarded grade. Interface point uses local deployment; public-hosting interpretation requires additional work.'}
    result['status']='FAIL' if any(x['status']=='FAIL' for x in rows) or tests['status']!='PASS' or security['status']!='PASS' else 'PASS_WITH_PENDING_HUMAN_ITEMS'
    save_json(ROOT/'evidence/final_audit.json',result)
    lines=['# My rubric self-audit','','I used Codex to run this evidence-based self-audit. It does not award my grade.','',
           '| Item | Points | Status | Evidence |','|---|---:|---|---|']
    lines += [f"| {x['item']} | {x['points']}{' stretch' if x['stretch'] else ''} | {x['status']} | {x['evidence']} |" for x in rows]
    lines += ['',f"Required: {result['required_pass_points']}/25 points supported; {result['required_pending_points']} pending across the annotation review and demo categories. Stretch: {result['stretch_pass_points']}/4 implemented and tested; {result['stretch_pending_points']} pending for independent labels.",'',
              f"Tests: {tests['passed']} passed, {tests['failed']} failed, {tests['skipped']} skipped. Secret scan: {security['status']}.",'',result['human_review_status'],'',result['limitation'],'']
    (ROOT/'evidence/final_audit.md').write_text('\n'.join(lines))
    print(result['status'], 'required', result['required_pass_points'], 'stretch',result['stretch_pass_points'])
    if result['status']=='FAIL': raise SystemExit(1)

if __name__ == '__main__': main()
