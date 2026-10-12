"""Lock the highest-validation-F1 run before any test evaluation."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json,shutil,time
from takemeter.common import ROOT,save_json,sha256

def main():
    if (ROOT/'artifacts/finetuned_predictions.csv').exists():raise RuntimeError('Test already evaluated; cannot reselect')
    if (ROOT/'artifacts/model_selection.json').exists():raise RuntimeError('Selection already locked')
    runs=[json.loads(p.read_text()) for p in sorted((ROOT/'artifacts/training_runs').glob('*/config.json'))]
    excluded=[r['run_name'] for r in runs if r.get('status')=='failed']
    runs=[r for r in runs if r.get('status')!='failed']
    if not runs or any(r.get('status')!='complete' for r in runs):raise RuntimeError('Incomplete training run')
    best=max(runs,key=lambda r:r['best_validation_macro_f1'])
    target=ROOT/'models/takemeter'
    target.symlink_to(Path(best['model_path']).name, target_is_directory=True)
    selection={'excluded_failed_runs':excluded,'selected_run':best['run_name'],'criterion':'highest validation macro-F1; sorted run-name tie-break','runs':[{k:r[k] for k in ['run_name','learning_rate','epochs_completed','best_epoch','best_validation_macro_f1']} for r in runs],'test_metrics_seen':False,'locked_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'weights_sha256':sha256(target/'model.safetensors')}
    save_json(ROOT/'artifacts/model_selection.json',selection)
    save_json(ROOT/'artifacts/training_config.json',best)
    shutil.copy2(ROOT/'artifacts/training_runs'/best['run_name']/'history.json',ROOT/'artifacts/training_history.json')
    print(json.dumps(selection,indent=2))
if __name__=='__main__':main()
