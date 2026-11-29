"""학습 결과를 웹에서 쓸 model.json으로 저장
- 회귀 계수 β, 로지스틱 계수 w와 표준화 값, 회귀 잔차
- 월별 평년 냉방도일·난방도일(기온 시나리오 ΔT별), 과거 연도별 편차(몬테카를로용)
- 2026~2029년 달력(영업일수, 명절 달, 최저임금)
"""
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, '.')
from calendar_data import month_calendar, MIN_WAGE

A = ''
s1 = json.load(open(A + 'step1.json'))
cols = s1['cols']                     # ['cdd16_lag','hdd16_lag','trend','covid','workdays']
beta = list(s1['beta'].values())

# 로지스틱: step2와 같은 방식으로 다시 학습해 표준화 값까지 저장
exec(open(A + 'step2_classify_save.py').read().split("res['logit'] =")[0])
w, mu, sd, hist_loss = model

df_all = pd.read_csv(A + 'dataset_full.csv')
resid = (df_all[df_all.year <= 2024].U - df_all[df_all.year <= 2024].Uhat).round(3).tolist()

# 일평균기온 → ΔT별 월 냉·난방도일 (기준 16℃, 2015~2025 평균)
d = json.load(open('daily_temp.json'))   # Open-Meteo ERA5 일평균기온 (start부터 하루 간격)
t = pd.DataFrame({'date': pd.date_range(d['start'], periods=len(d['temperature_2m_mean']), freq='D'), 'T': d['temperature_2m_mean']})
t['y'] = t.date.dt.year; t['m'] = t.date.dt.month
t = t[(t.y >= 2015) & (t.y <= 2025)]
steps = [round(x, 1) for x in np.arange(-3, 3.01, 0.5)]
clim = {'dT': steps, 'cdd': [], 'hdd': []}
for dT in steps:
    T = t['T'] + dT
    c = (T - 16).clip(lower=0).groupby([t.y, t.m]).sum().groupby(level=1).mean()
    h = (16 - T).clip(lower=0).groupby([t.y, t.m]).sum().groupby(level=1).mean()
    clim['cdd'].append([round(float(c[m]), 2) for m in range(1, 13)])
    clim['hdd'].append([round(float(h[m]), 2) for m in range(1, 13)])

# 과거 연도별 월 도일(당월값) – 평년과의 편차로 몬테카를로에 사용
c_y = (t['T'] - 16).clip(lower=0).groupby([t.y, t.m]).sum()
h_y = (16 - t['T']).clip(lower=0).groupby([t.y, t.m]).sum()
years = list(range(2015, 2026))
hist = {'years': years,
        'cdd': [[round(float(c_y[(y, m)]), 2) for m in range(1, 13)] for y in years],
        'hdd': [[round(float(h_y[(y, m)]), 2) for m in range(1, 13)] for y in years]}

cal = {}
for y in range(2026, 2030):
    for m in range(1, 13):
        days, work, hol, _ = month_calendar(y, m)
        cal[f'{y}-{m:02d}'] = [work, hol, MIN_WAGE.get(y, MIN_WAGE[2027])]

out = dict(
    note='대전 일반용 전력판매량(한전, 2015.1~2026.9)과 ERA5 일평균기온으로 학습',
    reg=dict(cols=cols, beta=[round(float(b), 5) for b in beta]),
    logit=dict(features=fcols, w=[round(float(v), 5) for v in w],
               mu=[round(float(v), 5) for v in mu], sd=[round(float(v), 5) for v in sd], tau=0.3),
    resid=resid, clim=clim, hist=hist, cal=cal,
    tariff=dict(basic=6160, summer=132.4, springfall=91.9, winter=119.0, extra=14, tax=round(1.1 * 1.027, 4)),
    loss=dict(r=0.025 / 12, lam=(0.07 / 12) / 200),
)
json.dump(out, open('../model.json', 'w'), ensure_ascii=False, separators=(',', ':'))
print('ok', len(json.dumps(out)), 'bytes; hist loss', round(hist_loss[-1], 4))
