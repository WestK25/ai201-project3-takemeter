"""Reproducible local DistilBERT fine-tuning; validation-only selection."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse, json, time, shutil, platform, os, math
os.environ.setdefault("HF_HOME",str(Path(__file__).resolve().parents[1]/".cache/huggingface"))
os.environ.setdefault('HF_HUB_DISABLE_XET','1')
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset,DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification,DataCollatorWithPadding,get_linear_schedule_with_warmup
from takemeter.common import ROOT,LABELS,LABEL2ID,save_json,sha256,metrics,set_seed,device_name,verify_splits
BASE='distilbert-base-uncased'
class TextDataset(Dataset):
    def __init__(self,frame,tokenizer):
        self.enc=tokenizer(frame.text.tolist(),truncation=True,max_length=256)
        self.y=[LABEL2ID[x] for x in frame.label]
    def __len__(self):return len(self.y)
    def __getitem__(self,i):return {**{k:v[i] for k,v in self.enc.items()},'labels':self.y[i]}

def main():
    p=argparse.ArgumentParser();p.add_argument('--run-name',default='initial');p.add_argument('--epochs',type=int,default=3);p.add_argument('--learning-rate',type=float,default=2e-5);p.add_argument('--batch-size',type=int,default=16);p.add_argument('--accumulation-steps',type=int,default=4);p.add_argument('--patience',type=int,default=3);args=p.parse_args()
    if (ROOT/'artifacts/model_selection.json').exists(): raise RuntimeError('Model selection already locked. Do not tune after test evaluation.')
    out=ROOT/'artifacts/training_runs'/args.run_name
    if out.exists():raise RuntimeError('Run exists; use a new name to preserve history')
    out.mkdir(parents=True);set_seed(42);torch.set_num_threads(4)
    manifest=verify_splits();device=device_name()
    train=pd.read_csv(ROOT/'data/splits/train.csv');val=pd.read_csv(ROOT/'data/splits/validation.csv')
    tokenizer=AutoTokenizer.from_pretrained(BASE)
    model=AutoModelForSequenceClassification.from_pretrained(BASE,num_labels=len(LABELS),id2label=dict(enumerate(LABELS)),label2id=LABEL2ID,use_safetensors=True).to(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    config={'run_name':args.run_name,'base_model':BASE,'base_revision':model.config._commit_hash,'device':device,'platform':platform.platform(),'torch_version':torch.__version__,'seed':42,'learning_rate':args.learning_rate,'epochs_requested':args.epochs,'batch_size':args.batch_size,'gradient_accumulation_steps':args.accumulation_steps,'effective_batch_size':args.batch_size*args.accumulation_steps,'gradient_checkpointing':True,'weight_decay':.01,'max_length':256,'warmup_ratio':.1,'patience':args.patience,'selection_metric':'validation_macro_f1','test_used_for_selection':False,'padding':'max_length','status':'running','train_sha256':manifest['splits']['train']['sha256'],'validation_sha256':manifest['splits']['validation']['sha256'],'started_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'truncated_train_examples':sum(len(x)>256 for x in tokenizer(train.text.tolist(),truncation=False)['input_ids']),'truncated_validation_examples':sum(len(x)>256 for x in tokenizer(val.text.tolist(),truncation=False)['input_ids'])}
    save_json(out/'config.json',config)
    collator=DataCollatorWithPadding(tokenizer=tokenizer,padding="max_length",max_length=256)
    generator=torch.Generator().manual_seed(42)
    train_loader=DataLoader(TextDataset(train,tokenizer),batch_size=args.batch_size,shuffle=True,collate_fn=collator,generator=generator)
    val_loader=DataLoader(TextDataset(val,tokenizer),batch_size=args.batch_size,collate_fn=collator)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.learning_rate,weight_decay=.01,foreach=False)
    total=math.ceil(len(train_loader)/args.accumulation_steps)*args.epochs
    scheduler=get_linear_schedule_with_warmup(optimizer,num_warmup_steps=int(total*.1),num_training_steps=total)
    history=[];best=-1;stale=0;start=time.monotonic();model_path=ROOT/'models'/args.run_name
    for epoch in range(1,args.epochs+1):
        model.train();train_loss=0;optimizer.zero_grad(set_to_none=True)
        for step,batch in enumerate(train_loader,1):
            batch={k:v.to(device) for k,v in batch.items()}
            loss=model(**batch).loss
            train_loss+=loss.item()*batch['labels'].shape[0]
            group_size=min(args.accumulation_steps,len(train_loader)-((step-1)//args.accumulation_steps)*args.accumulation_steps)
            (loss/group_size).backward()
            if step%args.accumulation_steps==0 or step==len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                optimizer.step();scheduler.step();optimizer.zero_grad(set_to_none=True)
        model.eval();gold=[];pred=[];val_loss=0
        with torch.inference_mode():
            for batch in val_loader:
                batch={k:v.to(device) for k,v in batch.items()};result=model(**batch)
                val_loss+=result.loss.item()*batch['labels'].shape[0]
                gold.extend(batch['labels'].cpu().tolist());pred.extend(result.logits.argmax(-1).cpu().tolist())
        score=metrics([LABELS[i] for i in gold],[LABELS[i] for i in pred])
        record={'epoch':epoch,'train_loss':train_loss/len(train),'validation_loss':val_loss/len(val),'validation_metrics':score,'elapsed_seconds':time.monotonic()-start}
        history.append(record);save_json(out/'history.json',history)
        print(json.dumps({'epoch':epoch,'train_loss':record['train_loss'],'validation_accuracy':score['accuracy'],'validation_macro_f1':score['macro_f1'],'elapsed_seconds':record['elapsed_seconds']}),flush=True)
        if score['macro_f1']>best+1e-8:
            best=score['macro_f1'];stale=0;config['best_epoch']=epoch;config['best_validation_macro_f1']=best
            model.save_pretrained(model_path,safe_serialization=True);tokenizer.save_pretrained(model_path)
        else: stale+=1
        save_json(out/'config.json',config)
        if device=='mps': torch.mps.empty_cache()
        if stale>=args.patience:break
    config.update(status='complete',epochs_completed=len(history),elapsed_seconds=time.monotonic()-start,model_path=str(model_path.relative_to(ROOT)),finished_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    save_json(out/'config.json',config)
    print('Training finished; checkpoint selected using validation only.',flush=True)
if __name__=='__main__':main()
