"""Saved-model inference shared by evaluation, CLI, and Gradio."""
from pathlib import Path
import torch
from transformers import AutoTokenizer,AutoModelForSequenceClassification
from takemeter.common import ROOT,LABELS,device_name
class Predictor:
    def __init__(self,model_dir=None,device=None):
        path=Path(model_dir or ROOT/'models/takemeter')
        if not (path/'model.safetensors').exists():raise FileNotFoundError('Saved TakeMeter model is missing. Run python scripts/download_model.py or reproduce training first.')
        self.device=device or device_name()
        torch.set_num_threads(4)
        self.tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
        self.model=AutoModelForSequenceClassification.from_pretrained(path,local_files_only=True,use_safetensors=True).to(self.device).eval()
        if [self.model.config.id2label[i] for i in range(3)]!=LABELS:raise ValueError('Saved model label mapping does not match taxonomy')
    def predict_many(self,texts,batch_size=16):
        if not texts:return []
        if any(not isinstance(t,str) or not t.strip() for t in texts):raise ValueError('Please enter a nonempty comment.')
        if any(len(t)>12000 for t in texts):raise ValueError('Please keep each comment under 12,000 characters.')
        results=[]
        for i in range(0,len(texts),batch_size):
            batch=texts[i:i+batch_size]
            inputs=self.tokenizer(batch,truncation=True,max_length=256,padding=True,return_tensors='pt').to(self.device)
            with torch.inference_mode(): probs=self.model(**inputs).logits.softmax(-1).cpu().numpy()
            for text,row in zip(batch,probs):
                values={label:float(row[j]) for j,label in enumerate(LABELS)}
                label=max(values,key=values.get)
                results.append({'predicted_label':label,'confidence':values[label],'probabilities':values,'truncated':len(self.tokenizer(text,truncation=False)['input_ids'])>256})
        return results
    def predict(self,text):return self.predict_many([text],batch_size=1)[0]
