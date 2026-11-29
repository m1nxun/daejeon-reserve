import numpy as np, pandas as pd, json, sys
sys.path.insert(0, '.')
from calendar_data import month_calendar

raw = pd.read_csv('kepco_daejeon_ilban_raw.csv')
# 2020년 대덕구 10월·11월: 11월이 -915,395로 공개되어 10월에 정정분이 합쳐진 것으로 보고 두 달 합을 반씩 나눔
m = (raw.year == 2020) & (raw.gu == '대덕구')
tot = raw.loc[m, 'm10'].iloc[0] + raw.loc[m, 'm11'].iloc[0]
raw.loc[m, 'm10'] = tot / 2
raw.loc[m, 'm11'] = tot / 2

long = raw.melt(id_vars=['year', 'gu'], var_name='mm', value_name='kwh').dropna()
long['month'] = long.mm.str[1:].astype(int)
U = long.groupby(['year', 'month']).kwh.sum().reset_index()
U = U[U.kwh > 0]
U['ym'] = U.apply(lambda r: f"{int(r.year)}-{int(r.month):02d}", axis=1)

dd = pd.read_csv('daejeon_degree_days.csv')
df = U.merge(dd, on='ym')
cal = df.apply(lambda r: month_calendar(int(r.year), int(r.month)), axis=1, result_type='expand')
df[['days_c', 'workdays', 'holiday', 'covid']] = cal
df['trend'] = (df.year - 2015) + (df.month - 1) / 12
df = df.sort_values(['year', 'month']).reset_index(drop=True)
# 검침 시차: 한전 판매량은 요금 청구월 기준이라 전월 사용분이 섞임 → 당월과 전월 도일의 평균도 비교
for b in (16, 18, 20):
    for k in ('cdd', 'hdd'):
        df[f'{k}{b}_lag'] = (df[f'{k}{b}'] + df[f'{k}{b}'].shift(1)) / 2
df = df.dropna().reset_index(drop=True)  # 2015-01 은 전월 기온이 없어 제외
df['U'] = df.kwh / 1e6  # 백만 kWh = GWh
df.to_csv('dataset.csv', index=False)

train = df[df.year <= 2022]
val = df[(df.year >= 2023) & (df.year <= 2024)]
test = df[df.year >= 2025]

def fit(X, y):
    X1 = np.c_[np.ones(len(X)), X]
    return np.linalg.solve(X1.T @ X1, X1.T @ y)

def pred(beta, X):
    return np.c_[np.ones(len(X)), X] @ beta

def mape(y, p):
    return float(np.mean(np.abs(y - p) / y) * 100)

def r2(y, p):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - np.mean(y)) ** 2))

res = {'n_train': len(train), 'n_val': len(val), 'n_test': len(test),
       'period': [df.ym.iloc[0], df.ym.iloc[-1]]}

# 실험 1: 기준온도와 검침 시차
exp1 = {}
for b in (16, 18, 20):
    for lag in ('', '_lag'):
        cols = [f'cdd{b}{lag}', f'hdd{b}{lag}', 'workdays', 'holiday', 'covid', 'trend']
        beta = fit(train[cols].values, train.U.values)
        exp1[f'{b}{lag}'] = round(mape(val.U.values, pred(beta, val[cols].values)), 2)
res['exp1_val_mape'] = exp1
best = min(exp1, key=exp1.get)
b = int(best[:2]); lag = best[2:]
res['best'] = best
cols = [f'cdd{b}{lag}', f'hdd{b}{lag}', 'workdays', 'holiday', 'covid', 'trend']
res['cols'] = cols

# 실험 2: 전진 선택 - 냉난방도일에서 시작해 검증 MAPE를 가장 많이 줄이는 변수를 하나씩 추가, 줄지 않으면 멈춤
cur = cols[:2]; cand = cols[2:]
best_m = mape(val.U.values, pred(fit(train[cur].values, train.U.values), val[cur].values))
steps = [['냉방도일+난방도일', round(best_m, 2)]]
while cand:
    sc = {c: mape(val.U.values, pred(fit(train[cur + [c]].values, train.U.values), val[cur + [c]].values)) for c in cand}
    c = min(sc, key=sc.get)
    steps.append(['+' + c, round(sc[c], 2), 'kept' if sc[c] < best_m else 'dropped'])
    if sc[c] < best_m:
        cur = cur + [c]; cand.remove(c); best_m = sc[c]
    else:
        break
res['exp2_forward'] = steps
cols = cur
res['cols'] = cols

# 최종: 학습+검증으로 다시 학습 후 평가 연도 성능
trval = pd.concat([train, val])
beta = fit(trval[cols].values, trval.U.values)
res['beta'] = dict(zip(['b0'] + cols, [round(float(v), 4) for v in beta]))
p_test = pred(beta, test[cols].values)
res['multi'] = {'mape': round(mape(test.U.values, p_test), 2), 'r2': round(r2(test.U.values, p_test), 3)}

# 실험 3: 같은 계수가 경사하강법으로도 나오는지 (표준화 후)
X = trval[cols].values; y = trval.U.values
mu, sd = X.mean(0), X.std(0)
Z = np.c_[np.ones(len(X)), (X - mu) / sd]
w = np.zeros(Z.shape[1]); eta = 0.1
for it in range(20000):
    g = 2 / len(y) * Z.T @ (Z @ w - y)
    w -= eta * g
    if np.max(np.abs(g)) < 1e-8:
        break
beta_gd = np.r_[w[0] - np.sum(w[1:] * mu / sd), w[1:] / sd]
res['gd'] = {'iters': it + 1, 'max_abs_diff': float(np.max(np.abs(beta_gd - beta))),
             'mse': float(np.mean((Z @ w - y) ** 2))}

# 기준선: 작년 같은 달
prev = df.set_index(['year', 'month']).U
p_base = np.array([prev.get((r.year - 1, r.month), np.nan) for r in test.itertuples()])
res['baseline'] = {'mape': round(mape(test.U.values, p_base), 2), 'r2': round(r2(test.U.values, p_base), 3)}
# 단순회귀: 월평균기온
bs = fit(trval[['tmean']].values, y)
p_s = pred(bs, test[['tmean']].values)
res['simple'] = {'mape': round(mape(test.U.values, p_s), 2), 'r2': round(r2(test.U.values, p_s), 3),
                 'beta': [round(float(v), 4) for v in bs]}

# 강건성: 코로나 시기 제외 학습
nc = trval[trval.covid == 0]
cols_nc = [c for c in cols if c != 'covid']
beta_nc = fit(nc[cols_nc].values, nc.U.values)
res['no_covid'] = {'mape': round(mape(test.U.values, pred(beta_nc, test[cols_nc].values)), 2),
                   'beta': dict(zip(['b0'] + cols_nc, [round(float(v), 4) for v in beta_nc]))}

# 피크 달
test_df = test.assign(pred=p_test)
res['test_table'] = test_df[['ym', 'U', 'pred']].round(2).values.tolist()
yr = df[df.year == 2025]
res['peak_2025_actual'] = [int(yr.month.iloc[yr.U.argmax()]), round(float(yr.U.max() / yr.U.mean()), 3)]
res['peak_2025_pred'] = int(test_df[test_df.year == 2025].month.iloc[test_df[test_df.year == 2025].pred.argmax()])

json.dump(res, open('step1.json', 'w'), ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in res.items() if k != 'test_table'}, ensure_ascii=False, indent=1))
