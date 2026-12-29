import time, math, hashlib, joblib
from run_experiment import base,out,save,metrics,ranking,np,pd,m

def wilson(k,n):
    if not n: return None
    z=1.959964
    mid=k+z*z/2
    half=z*math.sqrt(k*(1-k/n)+z*z/4)
    return [(mid-half)/(n+z*z),(mid+half)/(n+z*z)]

def finish(pipe,x,y,va,test,choice,start):
    v=pipe.predict_proba(x.loc[va])[:,1]
    table=pd.DataFrame([metrics(y.loc[va],v,t) for t in np.unique(np.r_[v,.5,.7])])
    table.to_csv(out/'threshold_analysis.csv',index=False)
    def best(df,key):
        return df.sort_values([key,'recall','precision','t'],ascending=False).iloc[0].to_dict()
    distinct=table[table.t.isin(v)]
    ref={'default':metrics(y.loc[va],v,.5),'old':metrics(y.loc[va],v,.7),
         'max_F1':best(distinct,'f1'),'max_F2':best(distinct,'f2'),
         'recall80':best(distinct[distinct.recall>=.8],'precision')}
    save(out/'validation.json',ref)
    t=ref['max_F2']['t']
    dest=base/'models'
    dest.mkdir(exist_ok=True)
    file=dest/'final_pipeline.joblib'
    joblib.dump(pipe,file)
    loaded=joblib.load(file)
    np.testing.assert_array_equal(v,loaded.predict_proba(x.loc[va])[:,1])
    save(dest/'model_metadata.json',dict(selection_cv=choice,threshold=t,features=list(x),
         params=pipe[-1].get_params(),sha256=hashlib.sha256(file.read_bytes()).hexdigest(),reload_verified=True))
    s=loaded.predict_proba(x.loc[test])[:,1]
    actual=y.loc[test]
    res={**metrics(actual,s,t),**ranking(actual,s)}
    pred=s>=t
    np.testing.assert_allclose([res[k] for k in ['accuracy','precision','recall','f1','f2']],
       [m.accuracy_score(actual,pred),m.precision_score(actual,pred,zero_division=0),m.recall_score(actual,pred),
        m.f1_score(actual,pred),m.fbeta_score(actual,pred,beta=2)])
    for key,err in [('recall','fn'),('precision','fp')]:
        res[key+'_ci']=wilson(res['tp'],res['tp']+res[err])
    save(out/'final_test_metrics.json',res)
    pd.DataFrame(dict(actual=actual,score=s,predicted=pred.astype(int))).to_csv(out/'test_predictions.csv')
    pd.DataFrame(m.confusion_matrix(actual,pred),index=['actual0','actual1'],columns=['pred0','pred1']).to_csv(out/'confusion_matrix.csv')
    tp=round(17*res['recall'])
    fp=round(483*res['fpr'])
    scenarios=[]
    for success in [.5,.75,1.]:
        cost=1300*(17-tp*success)+50*(tp+fp)
        scenarios.append(dict(success=success,tp=tp,fp=fp,fn=17-tp,before=22100,after=cost,
                              saved=22100-cost,rate=1-cost/22100,annual=12*(22100-cost)))
    pd.DataFrame(scenarios).to_csv(out/'business_simulation.csv',index=False)
    save(out/'runtime.json',dict(through_test_seconds=time.perf_counter()-start))
    print(choice,res,flush=True)
    import shap
    z=loaded[0].transform(x.loc[test])
    if choice['model']=='LR':
        sv=shap.LinearExplainer(loaded[-1],loaded[0].transform(x.loc[va])).shap_values(z)
    else:
        sv=shap.TreeExplainer(loaded[-1]).shap_values(z)
    if isinstance(sv,list): sv=sv[1]
    if sv.ndim==3: sv=sv[:,:,1]
    df=pd.DataFrame(sv,index=test,columns=z.columns)
    df.to_csv(out/'shap_values.csv')
    df.abs().mean().sort_values(ascending=False).rename('mean_abs').to_csv(out/'shap_importance.csv')
    save(out/'runtime.json',dict(total_seconds=time.perf_counter()-start))
