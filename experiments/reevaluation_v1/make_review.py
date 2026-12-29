"""Build a read-only notebook and check saved results without retraining."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn import metrics as m
base=Path(__file__).resolve().parent
out=base/'results'
def read(name):
    return json.loads((out/(name+'.json')).read_text())
cv=pd.read_csv(out/'cv_results.csv')
assert len(cv)==1200 and cv.groupby(['model','group','candidate']).fold.nunique().eq(5).all()
best=pd.read_csv(out/'model_comparison.csv')
assert len(best)==12
for r in best.itertuples():
    a=cv[(cv.model==r.model)&(cv.group==r.group)]
    assert np.isclose(a.groupby('candidate').ap.mean().max(),r.ap)
p=pd.read_csv(out/'test_predictions.csv',float_precision='round_trip')
ids=pd.read_csv(base/'splits/split_assignments.csv')
assert p.UDI.tolist()==ids.loc[ids.split=='test','UDI'].tolist()
ref=read('final_test_metrics')
assert np.array_equal(p.score>=ref['t'],p.predicted)
joined=p.merge(pd.read_csv(base.parents[1]/'data/ai4i2020.csv'),on='UDI',validate='one_to_one')
assert len(joined)==2000 and (joined.actual==joined['Machine failure']).all()
joined[joined.actual!=joined.predicted].to_csv(out/'errors.csv',index=False)
assert np.isclose(ref['ap'],m.average_precision_score(p.actual,p.score))
assert np.isclose(ref['roc_auc'],m.roc_auc_score(p.actual,p.score))
assert np.array_equal(m.confusion_matrix(p.actual,p.predicted).ravel(),[ref[k] for k in ['tn','fp','fn','tp']])
sv=pd.read_csv(out/'shap_values.csv',index_col=0)
assert np.array_equal(sv.index,p.UDI) and np.isfinite(sv.values).all()
scale=sv.sum(axis=1).to_numpy()
if best.model.iloc[0]!='RF':
    scale=np.log(p.score/(1-p.score)).to_numpy()-scale
else:
    scale=p.score.to_numpy()-scale
print('base range',scale.min(),scale.max())
assert np.ptp(scale)<1e-5
print(best[['model','group','candidate','ap','sd','roc_auc','pr_auc','recall','precision','f1']].round(5).to_string(index=False))
print(pd.read_csv(out/'feature_comparison.csv').groupby('model').B_minus_A.mean())
print(read('runtime'))
cells=[]
def cell(kind,content):
    obj=dict(cell_type=kind,id='review'+str(len(cells)),metadata={},source=content.splitlines(True))
    if kind=='code': obj.update(outputs=[],execution_count=None)
    cells.append(obj)
cell('markdown','# AI4I 내부 재평가 v1\n저장된 결과만 조회합니다. 학습과 Test 재평가는 실행하지 않습니다. 재현 절차는 reports/evaluation_report.md에 있습니다.')
cell('code',"""import json
from pathlib import Path
import pandas as pd
r=Path('results')
def load(name):
    return json.loads((r/(name+'.json')).read_text())
load('data_summary')""")
cell('markdown','## Train 내부 탐색\nAP는 후보 선정에 사용한 평균값입니다. 임계값 지표는 0.50 기준입니다.')
cell('code',"""display(pd.read_csv(r/'model_comparison.csv'))
display(pd.read_csv(r/'feature_comparison.csv').groupby('model').B_minus_A.mean())""")
cell('markdown','## Validation 임계값과 최종 Test\n점수는 보정되지 않은 분류 점수입니다.')
cell('code',"""display(pd.DataFrame(load('validation')).T)
display(load('final_test_metrics'))
display(pd.read_csv(r/'confusion_matrix.csv',index_col=0))""")
cell('markdown','## SHAP과 가상 비용\n기여도는 인과관계가 아닙니다. 비용 단위는 만원입니다.')
cell('code',"""display(pd.read_csv(r/'shap_importance.csv'))
display(pd.read_csv(r/'business_simulation.csv'))""")
(base/'evaluation.ipynb').write_text(json.dumps(dict(nbformat=4,nbformat_minor=5,metadata={},cells=cells),ensure_ascii=False,indent=1),encoding='utf8')
