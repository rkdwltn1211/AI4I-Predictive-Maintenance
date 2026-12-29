import itertools, random, json
from pathlib import Path

def sample(name, **grid):
    pool = [dict(zip(grid,values)) for values in itertools.product(*grid.values())]
    if name=='LGBM':
        pool = [p for p in pool if p['num_leaves']<=2**p['max_depth']]
    return [{}]+random.Random(2026).sample(pool,19)

weight = [None,'balanced']
common = dict(learning_rate=[.01,.03,.05,.1],max_depth=[3,4,5,6])
models = dict(
    LR=sample('LR',C=[10**(-3+i/20) for i in range(101)],class_weight=weight),
    RF=sample('RF',n_estimators=[200,400,600],max_depth=[5,10,20,None],
              min_samples_leaf=[1,2,5,10],max_features=['sqrt',.7,1.],class_weight=weight),
    XGB=sample('XGB',n_estimators=[100,200,400],min_child_weight=[1,3,5],
               subsample=[.8,1.],colsample_bytree=[.8,1.],scale_pos_weight=[1,'balanced'],**common),
    LGBM=sample('LGBM',n_estimators=[100,143,200,400],num_leaves=[7,15,31,63],
                min_child_samples=[10,20,30,50],class_weight=weight,**common))
if __name__=='__main__':
    config=dict(seed=2026,workers=6,models=models,selection='mean AP descending, sample SD ascending, width ascending, model order, candidate id',
                threshold='max validation F2, recall, precision, threshold',folds=5)
    Path(__file__).with_name('config.json').write_text(json.dumps(config,indent=2))
