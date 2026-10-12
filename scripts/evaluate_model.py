from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json,time
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from takemeter.common import ROOT,LABELS,metrics,save_json,verify_splits,sha256
from takemeter.inference import Predictor

def main():
    verify_splits()
    selected=json.loads((ROOT/'artifacts/model_selection.json').read_text())
    if sha256(ROOT/'models/takemeter/model.safetensors')!=selected['weights_sha256']:raise ValueError('Selected model weights changed')
    frame=pd.read_csv(ROOT/'data/splits/test.csv')
    predictor=Predictor();results=predictor.predict_many(frame.text.tolist())
    out=frame[['id','text','label']].rename(columns={'label':'gold_label'}).copy()
    out['predicted_label']=[v['predicted_label'] for v in results]
    for label in LABELS:out['prob_'+label]=[v['probabilities'][label] for v in results]
    out['confidence']=[v['confidence'] for v in results]
    out['correct']=out.gold_label==out.predicted_label
    out['truncated']=[v['truncated'] for v in results]
    out.to_csv(ROOT/'artifacts/finetuned_predictions.csv',index=False)
    score=metrics(out.gold_label.tolist(),out.predicted_label.tolist())
    score.update(model='distilbert-base-uncased fine-tuned for TakeMeter',device=predictor.device,weights_sha256=selected['weights_sha256'],test_sha256=sha256(ROOT/'data/splits/test.csv'),truncated_examples=int(out.truncated.sum()),evaluated_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    save_json(ROOT/'artifacts/finetuned_metrics.json',score)
    out[~out.correct].to_csv(ROOT/'artifacts/errors.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,6));ConfusionMatrixDisplay.from_predictions(out.gold_label,out.predicted_label,labels=LABELS,display_labels=LABELS,cmap='Blues',colorbar=False,ax=ax)
    ax.set_title('TakeMeter · locked test set');fig.tight_layout();fig.savefig(ROOT/'confusion_matrix.png',dpi=180);plt.close(fig)
    if (ROOT/'artifacts/baseline_metrics.json').exists():
        baseline=pd.read_csv(ROOT/'artifacts/baseline_predictions.csv')
        if baseline.id.tolist()!=out.id.tolist() or baseline.gold_label.tolist()!=out.gold_label.tolist():raise ValueError('Baseline/fine-tuned test mismatch')
        bm=json.loads((ROOT/'artifacts/baseline_metrics.json').read_text())
        save_json(ROOT/'artifacts/evaluation_results.json',{'test_size':len(out),'test_sha256':score['test_sha256'],'same_locked_test_ids':True,'actual_baseline_model':bm['model'],'fine_tuned_model':score['model'],'fine_tuned':score,'baseline':bm,'delta_finetuned_minus_baseline':{k:score[k]-bm[k] for k in ['accuracy','macro_precision','macro_recall','macro_f1']}})
    print(json.dumps(score,indent=2))
if __name__=='__main__':main()
