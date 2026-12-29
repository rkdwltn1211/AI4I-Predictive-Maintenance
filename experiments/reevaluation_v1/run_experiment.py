import os, time
for var in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[var]='1'
import json, sys, platform, subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from joblib import Parallel, delayed
from sklearn import metrics as m

base=Path(__file__).resolve().parent
cfg=json.loads((base/'config.json').read_text())
seed=cfg['seed']
out=base/'results'
def save(path,obj):
    path.write_text(json.dumps(obj,indent=2,default=lambda v:v.item()),encoding='utf8')

def inputs():
    subprocess.run([sys.executable,'-B',str(base/'preflight.py')],check=True)
    raw=pd.read_csv(base.parents[1]/'data/ai4i2020.csv',index_col='UDI')
    y=raw['Machine failure']
    x=raw.iloc[:,1:7].copy()
    x.columns=['Type','Air','Process','RPM','Torque','Wear']
    assert not x.isna().any().any() and not x.duplicated().any()
    dev,test=train_test_split(x.index,test_size=.2,stratify=y,random_state=seed)
    tr,va=train_test_split(dev,test_size=.25,stratify=y.loc[dev],random_state=seed)
    assignment=pd.read_csv(base/'splits/split_assignments.csv',index_col='UDI')
    for name,idx in zip(['train','validation','test'],[tr,va,test]):
        assert np.array_equal(idx,assignment.index[assignment.split==name])
    folds=[]
    for k,(a,b) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(tr,y.loc[tr])):
        assert (assignment.loc[tr[b],'fold']==k).all()
        folds.append((tr[a],tr[b]))
    A=list(x)
    x['Temp_diff']=x.Process-x.Air
    x['Power']=x.Torque*x.RPM*(2*np.pi/60)
    x['Torque_Wear']=x.Torque*x.Wear
    sets=dict(A=A,B=list(x),C=['Type','Wear','Temp_diff','Power','Torque_Wear'])
    return x,y,tr,va,test,folds,sets

def pipeline(name,params,cols,labels):
    p=params.copy()
    if p.get('scale_pos_weight')=='balanced':
        p['scale_pos_weight']=(labels==0).sum()/labels.sum()
    cls,extra={'LR':(LogisticRegression,dict(max_iter=2000)),
               'RF':(RandomForestClassifier,dict(n_jobs=1)),
               'XGB':(XGBClassifier,dict(n_jobs=1,eval_metric='logloss')),
               'LGBM':(LGBMClassifier,dict(n_jobs=1,verbosity=-1,deterministic=True,force_col_wise=True))}[name]
    prep=ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['Type']),
        ('num',StandardScaler() if name=='LR' else 'passthrough',cols[1:])]).set_output(transform='pandas')
    return make_pipeline(prep,cls(random_state=seed,**extra,**p))

def metrics(y,s,t):
    pred=s>=t
    tn,fp,fn,tp=map(int,m.confusion_matrix(y,pred,labels=[0,1]).ravel())
    return dict(t=t,tn=tn,fp=fp,fn=fn,tp=tp,accuracy=(tp+tn)/len(y),precision=tp/max(tp+fp,1),
                recall=tp/(tp+fn),f1=2*tp/(2*tp+fp+fn),f2=5*tp/(5*tp+4*fn+fp),
                fpr=fp/(fp+tn),fnr=fn/(fn+tp),positive_rate=(tp+fp)/len(y))

def ranking(y,s):
    p,r,_=m.precision_recall_curve(y,s)
    return dict(ap=m.average_precision_score(y,s),pr_auc=m.auc(r,p),roc_auc=m.roc_auc_score(y,s))

def evaluate(name,group,j,x,y,folds):
    rows=[]
    for k,(a,b) in enumerate(folds):
        pipe=pipeline(name,cfg['models'][name][j],list(x),y.loc[a])
        pipe.fit(x.loc[a],y.loc[a])
        s=pipe.predict_proba(x.loc[b])[:,1]
        rows.append(dict(model=name,group=group,candidate=j,fold=k,**ranking(y.loc[b],s),**metrics(y.loc[b],s,.5)))
    return rows

def main():
    start=time.perf_counter()
    x,y,tr,va,test,folds,sets=inputs()
    out.mkdir(exist_ok=True)
    assert not (out/'final_test_metrics.json').exists(), 'Use a new output directory for a fresh run'
    (base/'requirements-lock.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
    save(out/'data_summary.json',dict(python=sys.version,platform=platform.platform(),features=sets,
          fold_positives=[int(y.loc[b].sum()) for a,b in folds],split_verified=True))
    groups=[(name,g,j) for j in range(20) for name in cfg['models'] for g in sets]
    batches=Parallel(n_jobs=cfg['workers'],verbose=10,return_as='generator_unordered')(
        delayed(evaluate)(name,g,j,x.loc[tr,sets[g]],y.loc[tr],folds) for name,g,j in groups)
    rows=[]
    for batch in batches:
        rows.extend(batch)
        if len(rows)%120==0:
            pd.DataFrame(rows).to_csv(out/'cv_results.csv',index=False)
    keys=['model','group','candidate']
    cv=pd.DataFrame(rows).sort_values(keys+['fold'])
    assert len(cv)==1200 and not cv.duplicated(keys+['fold']).any()
    cv.to_csv(out/'cv_results.csv',index=False)
    summary=cv.groupby(keys).mean(numeric_only=True).drop(columns='fold')
    summary['sd']=cv.groupby(keys).ap.std()
    summary=summary.reset_index()
    summary['width']=summary.group.map({g:len(v) for g,v in sets.items()})
    summary['order']=summary.model.map({v:i for i,v in enumerate(cfg['models'])})
    best=summary.sort_values(['ap','sd','width','order','candidate'],ascending=[False,True,True,True,True]).drop_duplicates(['model','group'])
    best.to_csv(out/'model_comparison.csv',index=False)
    paired=cv.pivot(index=['model','candidate','fold'],columns='group',values='ap')
    paired['B_minus_A']=paired.B-paired.A
    paired['C_minus_B']=paired.C-paired.B
    paired.to_csv(out/'feature_comparison.csv')
    choice=best.iloc[0]
    name,g=choice.model,choice.group
    cols=sets[g]
    pipe=pipeline(name,cfg['models'][name][int(choice.candidate)],cols,y.loc[tr])
    pipe.fit(x.loc[tr,cols],y.loc[tr])
    from finish import finish
    finish(pipe,x[cols],y,va,test,choice.to_dict(),start)

if __name__=='__main__':
    main()
