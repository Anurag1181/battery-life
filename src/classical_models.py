from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge, ElasticNet
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor


def candidates(name, trial):
    def choice(key, vals):
        return trial.suggest_categorical(key, vals)
    if name == 'median':
        return DummyRegressor(strategy='median')
    if name == 'linear':
        return LinearRegression()
    if name == 'ridge':
        return Ridge(alpha=choice('alpha',[0.1,1.,10.,100.]))
    if name == 'elastic':
        return ElasticNet(alpha=choice('alpha',[0.0005,0.005,0.05]),l1_ratio=0.5,max_iter=15000)
    if name == 'svr':
        return SVR(C=choice('C',[0.1,1.,10.]),epsilon=choice('epsilon',[0.005,0.05]))
    if name == 'forest':
        return RandomForestRegressor(n_estimators=80,max_features=choice('max_features',[0.5,1.]),
                                     min_samples_leaf=choice('min_samples_leaf',[1,3]),random_state=23,n_jobs=1)
    if name == 'boost':
        return GradientBoostingRegressor(n_estimators=60,max_depth=choice('max_depth',[1,2,3]),random_state=23)
    if name == 'xgb':
        return XGBRegressor(n_estimators=80,max_depth=choice('max_depth',[1,2,3]),
                            learning_rate=0.05,n_jobs=1,random_state=23)
    raise ValueError(name)


NAMES = ['median','linear','ridge','elastic','svr','forest','boost','xgb']
