import json
from time import perf_counter
import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .classical_models import NAMES,candidates
from .data_loader import DATA, ART, WINDOWS
from .evaluation import predictions
from .feature_engineering import GROUPS


def fit_one(data, w, task, group, name, trials):
    cols = GROUPS[group]
    tagged = data[(data.window==w) & data[task].notna()]
    train = tagged[tagged.split=='train']
    def estimator(trial):
        steps = make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),
                              StandardScaler(), candidates(name,trial))
        if task=='life' and name!='median':
            return TransformedTargetRegressor(regressor=steps,func=np.log,inverse_func=np.exp)
        return steps
    start = perf_counter()
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=23))
    def objective(trial):
        return -cross_val_score(estimator(trial), train[cols],train[task],groups=train.cell,cv=GroupKFold(4),
                                scoring='neg_mean_absolute_error',error_score='raise').mean()
    study.optimize(objective,n_trials=1 if name in ['median','linear'] else trials)
    model = estimator(study.best_trial).fit(train[cols],train[task])
    key = f'{name}-{w}-{group}-{task}'
    info = dict(key=key,params=study.best_params,training_s=perf_counter()-start,cv_mae=study.best_value,
                columns=cols,minimum=train[cols].min().to_dict(),maximum=train[cols].max().to_dict())
    joblib.dump(model,ART/f'models/{key}.joblib',compress=3)
    (ART/f'models/{key}.json').write_text(json.dumps(info,indent=2))
    test = tagged[tagged.split!='train']
    start = perf_counter()
    p = model.predict(test[cols])
    return predictions(test,p,name,w,group,task,perf_counter()-start)


def train(trials=3):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    data = pd.read_parquet(DATA/'features.parquet')
    for w in WINDOWS:
        result = []
        for task in ['life','capacity_50','capacity_100','capacity_200']:
            for name in NAMES:
                result.append(fit_one(data,w,task,'all',name,trials))
        for group in GROUPS.keys()-{'all'}:
            result.append(fit_one(data,w,'life',group,'ridge',trials))
        pd.concat(result).to_csv(ART/f'predictions/run-classical-{w}.csv',index=False)
        print('Classical window complete',w,flush=True)


if __name__ == '__main__':
    train()
