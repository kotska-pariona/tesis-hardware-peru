
"""
OE2 v8 — Estimación cross-seccional de precio por modelo/serie/tipo
Filtros: excluir hw_type='otro' + límites mínimos por hw_type
Features: brand_norm, model_norm, hw_type, cond_n, source_rol
          + stats OOF por fine_key y fine_cond_key (sin fuga)
"""
import pandas as pd, numpy as np, json, os
from sklearn.metrics import r2_score
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import KFold
import lightgbm as lgb

CFG = {
    'train_path' : 'data/processed/train.csv',
    'val_path'   : 'data/processed/val.csv',
    'test_path'  : 'data/processed/test.csv',
    'model_out'  : 'models/pe2_lgbm/lgbm_pe2_v8.txt',
    'metrics_out': 'results/pe2_lgbm_metrics_v8.json',
    'preds_out'  : 'results/test_predictions_v8.csv',
    'seed'       : 42,
    'n_folds_oof': 5,
}
EXCLUIR_HWT = {'otro'}
PRICE_MIN   = {
    'laptop':300.0,'gpu':150.0,'cpu':50.0,'monitor':50.0,
    'ram':15.0,'ssd':15.0,'motherboard':30.0,
    'psu':30.0,'case':30.0,'cooler':10.0,
}
COND_MAP = {
    'new':'new','brand new':'new','nuovo':'new','neu':'new','neuf':'new',
    'opened - never used':'new','aperto - mai usato':'new',
    'used':'used','gebraucht':'used','usato':'used',"d'occasion":'used',
    'als ersatzteil / defekt':'used','for parts or not working':'used',
    'per parti di ricambio o non funzionante':'used',
    'open box':'refurbished','excellent - refurbished':'refurbished',
    'certified - refurbished':'refurbished','very good - refurbished':'refurbished',
    'good - refurbished':'refurbished','certified refurbished':'refurbished',
    'sehr gut - refurbished':'refurbished','unknown':'unknown',
}
LGBM_PARAMS = {
    'objective'        : 'regression_l1',
    'metric'           : 'mae',
    'learning_rate'    : 0.05,
    'num_leaves'       : 127,
    'min_child_samples': 20,
    'feature_fraction' : 0.8,
    'bagging_fraction' : 0.8,
    'bagging_freq'     : 5,
    'lambda_l1'        : 0.1,
    'lambda_l2'        : 0.1,
    'verbose'          : -1,
    'seed'             : 42,
    'n_jobs'           : -1,
}

def apply_filters(df):
    df = df[~df['hw_type'].isin(EXCLUIR_HWT)].copy()
    for ht, minp in PRICE_MIN.items():
        df = df[~((df['hw_type']==ht) & (df['price_usd'] < minp))]
    df['cond_n'] = (df['condition'].fillna('unknown')
                    .str.lower().str.strip()
                    .map(COND_MAP).fillna('unknown'))
    for c in ['brand_norm','model_norm','hw_type','source_rol','source']:
        df[c] = df[c].fillna('unknown').astype(str).str.strip()
    df['group_key'] = df['group_key'].fillna('unknown').astype(str).str.strip()
    df['fine_key']  = df['brand_norm'] + '|' + df['model_norm'] + '|' + df['hw_type']
    df['fine_cond'] = df['fine_key']   + '|' + df['cond_n']
    return df

def wmape(pred, y):
    m = (y > 0) & np.isfinite(y) & np.isfinite(pred)
    return np.sum(np.abs(pred[m]-y[m])) / np.sum(y[m]) * 100

def eval_split(pred, y, label):
    m = (y > 0) & np.isfinite(y) & np.isfinite(pred)
    w = wmape(pred, y)
    r = r2_score(y[m], pred[m])
    print(f'  [{label}] WMAPE={w:.4f}%  R2={r:.6f}  n={m.sum():,}')
    return w, r

print('Cargando datos...')
train = apply_filters(pd.read_csv(CFG['train_path']))
val   = apply_filters(pd.read_csv(CFG['val_path']))
test  = apply_filters(pd.read_csv(CFG['test_path']))

p_low  = float(train['price_usd'].quantile(0.001))
p_high = float(train['price_usd'].quantile(0.999))
for df in [train, val, test]:
    df['price_usd'] = df['price_usd'].clip(p_low, p_high)
print(f'Clipping: [{p_low:.2f}, {p_high:.2f}]')
print(f'Train: {len(train):,} | Val: {len(val):,} | Test: {len(test):,}')

print(f'Calculando OOF stats ({CFG["n_folds_oof"]} folds)...')
kf = KFold(n_splits=CFG['n_folds_oof'], shuffle=True, random_state=CFG['seed'])
train = train.reset_index(drop=True)

for col in ['oof_fk_median','oof_fk_mean','oof_fkc_median']:
    train[col] = np.nan

for fold, (idx_tr, idx_val) in enumerate(kf.split(train)):
    fold_tr = train.iloc[idx_tr]
    fk_med  = fold_tr.groupby('fine_key') ['price_usd'].median()
    fk_mean = fold_tr.groupby('fine_key') ['price_usd'].mean()
    fkc_med = fold_tr.groupby('fine_cond')['price_usd'].median()
    print(f'  fold {fold+1}/{CFG["n_folds_oof"]}  val_size={len(idx_val):,}')
    for i in idx_val:
        fk  = train.at[i, 'fine_key']
        fkc = train.at[i, 'fine_cond']
        train.at[i, 'oof_fk_median']  = fk_med.get(fk,   np.nan)
        train.at[i, 'oof_fk_mean']    = fk_mean.get(fk,  np.nan)
        train.at[i, 'oof_fkc_median'] = fkc_med.get(fkc, np.nan)

fk_stats  = train.groupby('fine_key') ['price_usd'].agg(fk_median='median', fk_mean='mean').reset_index()
fkc_stats = train.groupby('fine_cond')['price_usd'].agg(fkc_median='median').reset_index()
gk_stats  = train.groupby('group_key')['price_usd'].agg(gk_median='median').reset_index()
ht_stats  = train.groupby('hw_type')  ['price_usd'].agg(ht_median='median').reset_index()
gm = float(train['price_usd'].median())
print(f'Mediana global train: {gm:.2f}')

def add_stats(df, is_train=False):
    if is_train:
        df = df.copy()
        df['fk_median']  = df['oof_fk_median']
        df['fk_mean']    = df['oof_fk_mean']
        df['fkc_median'] = df['oof_fkc_median']
    else:
        df = df.merge(fk_stats,  on='fine_key',  how='left')
        df = df.merge(fkc_stats, on='fine_cond', how='left')
    df = df.merge(gk_stats, on='group_key', how='left')
    df = df.merge(ht_stats, on='hw_type',   how='left')
    for col in ['fk_median','fk_mean','fkc_median']:
        df[col] = (df[col]
                   .combine_first(df['gk_median'])
                   .combine_first(df['ht_median'])
                   .fillna(gm))
    df['gk_median'] = df['gk_median'].fillna(df['ht_median']).fillna(gm)
    df['ht_median'] = df['ht_median'].fillna(gm)
    return df

train = add_stats(train, is_train=True)
val   = add_stats(val,   is_train=False)
test  = add_stats(test,  is_train=False)

CAT_COLS = ['brand_norm','model_norm','hw_type','cond_n','source_rol','source']
encoders = {}
for c in CAT_COLS:
    le = LabelEncoder()
    all_vals = pd.concat([train[c], val[c], test[c]]).astype(str)
    le.fit(all_vals)
    for df in [train, val, test]:
        df[c+'_enc'] = le.transform(df[c].astype(str))
    encoders[c] = le

FEAT_COLS = (
    [c+'_enc' for c in CAT_COLS] +
    ['fkc_median','fk_median','fk_mean','gk_median','ht_median']
)
print(f'Features ({len(FEAT_COLS)}): {FEAT_COLS}')

X_tr  = train[FEAT_COLS].values
y_tr  = np.log1p(train['price_usd'].values)
X_val = val[FEAT_COLS].values
y_val = np.log1p(val['price_usd'].values)
X_te  = test[FEAT_COLS].values
y_te  = test['price_usd'].values

print('Entrenando LightGBM...')
dtrain = lgb.Dataset(X_tr,  label=y_tr,  feature_name=FEAT_COLS)
dval   = lgb.Dataset(X_val, label=y_val, reference=dtrain)

model = lgb.train(
    LGBM_PARAMS,
    dtrain,
    num_boost_round=3000,
    valid_sets=[dtrain, dval],
    valid_names=['train','val'],
    callbacks=[
        lgb.early_stopping(stopping_rounds=100, verbose=True),
        lgb.log_evaluation(period=200),
    ],
)

print('\n=== RESULTADOS ===')
pred_val = np.expm1(model.predict(X_val))
pred_te  = np.clip(np.expm1(model.predict(X_te)), p_low, p_high)

w_val, r_val = eval_split(pred_val, val['price_usd'].values, 'VAL')
w_te,  r_te  = eval_split(pred_te,  y_te,                    'TEST')

print('\nPOR hw_type (TEST):')
for ht in ['cpu','gpu','ram','motherboard','ssd','psu','monitor','laptop','case','cooler']:
    m = (test['hw_type']==ht).values & (y_te>0) & np.isfinite(y_te)
    if m.sum()<5: continue
    w2 = wmape(pred_te[m], y_te[m])
    r2 = r2_score(y_te[m], pred_te[m])
    print(f'  {ht:<12} n={m.sum():>5,}  WMAPE={w2:.2f}%  R2={r2:.4f}')

print('\nPOR RANGO (TEST):')
for lo,hi,lbl in [(0,150,'<$150'),(150,500,'$150-500'),(500,1500,'$500-1500'),(1500,5000,'$1500-5000'),(5000,99999,'>$5000')]:
    m = (y_te>=lo)&(y_te<hi)&(y_te>0)&np.isfinite(y_te)
    if m.sum()<5: continue
    w2 = wmape(pred_te[m], y_te[m])
    r2 = r2_score(y_te[m], pred_te[m])
    print(f'  {lbl:<15} n={m.sum():>6,}  WMAPE={w2:.2f}%  R2={r2:.4f}')

print('\nFEATURE IMPORTANCE (gain):')
imp = pd.Series(model.feature_importance(importance_type='gain'),
                index=FEAT_COLS).sort_values(ascending=False)
for f, v in imp.items():
    print(f'  {f:<25} {v:.1f}')

os.makedirs('models/pe2_lgbm', exist_ok=True)
os.makedirs('results', exist_ok=True)
model.save_model(CFG['model_out'])

metrics = {
    'version': 'v8',
    'filters': {'excluir_hwtypes': list(EXCLUIR_HWT), 'price_min': PRICE_MIN},
    'clipping': [p_low, p_high],
    'n_train': len(train), 'n_val': len(val), 'n_test': len(test),
    'val':  {'wmape': round(w_val,4), 'r2': round(r_val,6)},
    'test': {'wmape': round(w_te,4),  'r2': round(r_te,6)},
    'baseline_hier': {'wmape': 33.12, 'r2': 0.6311},
}
with open(CFG['metrics_out'], 'w') as f:
    json.dump(metrics, f, indent=2)

test['pred_price_usd'] = pred_te
test[['sku','source','hw_type','brand_norm','model_norm',
      'cond_n','price_usd','pred_price_usd']].to_csv(CFG['preds_out'], index=False)

print(f'\nModelo:      {CFG["model_out"]}')
print(f'Metricas:    {CFG["metrics_out"]}')
print(f'Predicciones:{CFG["preds_out"]}')
