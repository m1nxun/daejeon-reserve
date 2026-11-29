import numpy as np, pandas as pd, json, sys
sys.path.insert(0, '.')
from calendar_data import month_calendar, MIN_WAGE

df = pd.read_csv('dataset.csv')
s1 = json.load(open('step1.json'))
cols = s1['cols']
beta = np.array(list(s1['beta'].values()))
predU = lambda X: np.c_[np.ones(len(X)), X] @ beta
df['Uhat'] = predU(df[cols].values)

# ---------------- 예시 가게 가정값 ----------------
STORE = dict(kw=25, base_kwh=4000, staff=1, bonus=200_000,
             vat_half=1_000_000, income_tax=1_000_000)
import os
STORE.update(json.loads(os.environ.get('STORE_JSON', '{}')))
OUT = os.environ.get('OUT', 'step2')
RATE = {'summer': 132.4, 'springfall': 91.9, 'winter': 119.0}   # 일반용(갑)Ⅰ 저압, 원/kWh
BASIC = 6160          # 원/kW
EXTRA = 9 + 5         # 기후환경요금 + 연료비조정요금, 원/kWh
TAX = 1.10 * 1.027    # 부가가치세 10%, 전력산업기반기금 2.7%

def season(m):
    return 'summer' if m in (6, 7, 8) else ('winter' if m in (11, 12, 1, 2) else 'springfall')

def bill(kwh, m):
    return (BASIC * STORE['kw'] + kwh * (RATE[season(m)] + EXTRA)) * TAX

def tax(m):
    t = STORE['vat_half'] if m in (1, 4, 7, 10) else 0          # 부가세: 1·7월 확정, 4·10월 예정고지
    t += STORE['income_tax'] / 2 if m in (5, 11) else 0       # 종합소득세: 5월 신고, 11월 중간예납
    return t

def wage(y, m, holiday):
    return STORE['staff'] * (MIN_WAGE[y] * 209 + STORE['bonus'] * holiday)

def store_kwh(U, months):
    """대전 일반용 사용량의 계절 모양을 가게에 적용: 봄·가을(4,5,10월) 평균을 base_kwh로 맞춤"""
    U = np.asarray(U); months = np.asarray(months)
    ref = U[np.isin(months, [4, 5, 10])].mean()
    return STORE['base_kwh'] * U / ref

# 실제 사용량으로 만든 가게 전기요금(정답)과 예측 사용량으로 만든 전기요금
rows = []
for y, g in df.groupby('year'):
    if not set([4, 5, 10]).issubset(g.month):  # 2026년은 10월 자료가 없어 4·5월만 사용
        ref_m = [4, 5]
    else:
        ref_m = [4, 5, 10]
    refA = g[g.month.isin(ref_m)].U.mean(); refP = g[g.month.isin(ref_m)].Uhat.mean()
    for r in g.itertuples():
        kA = STORE['base_kwh'] * r.U / refA; kP = STORE['base_kwh'] * r.Uhat / refP
        rows.append(dict(ym=r.ym, year=r.year, month=r.month, kwhA=kA, kwhP=kP,
                         billA=bill(kA, r.month), billP=bill(kP, r.month)))
B = pd.DataFrame(rows)
df = df.merge(B, on=['ym', 'year', 'month'])

res = {'store': STORE}

# ---------------- 5장: 급증 월 라벨과 로지스틱 회귀 ----------------
# 세금·상여는 날짜가 정해져 규칙으로 처리, 날씨로 달라지는 전기요금의 급증 월을 분류
def labels(d, k):
    return (d.billA >= k * d.groupby('year').billA.transform('mean')).astype(int)

df['hi_season'] = df.month.isin([6, 7, 8, 11, 12, 1, 2]).astype(int)
fcols = [cols[0], cols[1], 'workdays', 'holiday', 'covid', 'hi_season']

train = df[df.year <= 2022]; val = df[(df.year >= 2023) & (df.year <= 2024)]; test = df[df.year >= 2025]
sig = lambda z: 1 / (1 + np.exp(-z))

def train_logit(X, y, eta=0.1, iters=5000):
    mu, sd = X.mean(0), X.std(0); sd[sd == 0] = 1
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]
    w = np.zeros(Z.shape[1]); hist = []
    for it in range(iters):
        p = sig(Z @ w)
        loss = -np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))
        hist.append(loss)
        g = Z.T @ (p - y) / len(y)
        w -= eta * g
        if it > 10 and abs(hist[-2] - hist[-1]) < 1e-7:
            break
    return w, mu, sd, hist

def proba(model, X):
    w, mu, sd, _ = model
    return sig(np.c_[np.ones(len(X)), (X - mu) / sd] @ w)

def cm(y, p, tau):
    yh = (p >= tau).astype(int)
    TP = int(((yh == 1) & (y == 1)).sum()); FP = int(((yh == 1) & (y == 0)).sum())
    FN = int(((yh == 0) & (y == 1)).sum()); TN = int(((yh == 0) & (y == 0)).sum())
    rec = TP / (TP + FN) if TP + FN else 0; pre = TP / (TP + FP) if TP + FP else 0
    f1 = 2 * pre * rec / (pre + rec) if pre + rec else 0
    return dict(TP=TP, FP=FP, FN=FN, TN=TN, recall=round(rec * 100, 1), precision=round(pre * 100, 1),
                f1=round(f1, 3), acc=round((TP + TN) / len(y) * 100, 1))

C_FN, C_FP = 7.0, 2.5   # 대출 금리 연 7% : 예금 금리 연 2.5% (가정값)
def cost(c): return round((C_FN * c['FN'] + C_FP * c['FP']) / C_FP, 2)

K = 1.2
for d in (train, val, test):
    pass
df['y'] = labels(df, K)
train = df[df.year <= 2022]; val = df[(df.year >= 2023) & (df.year <= 2024)]; test = df[df.year >= 2025]
res['spike_per_year'] = round(float(df[df.year <= 2025].groupby('year').y.sum().mean()), 2)
res['spike_months_by_year'] = {int(y): g[g.y == 1].month.tolist() for y, g in df.groupby('year')}

model = train_logit(train[fcols].values, train.y.values, eta=1.0, iters=20000)
res['logit'] = {'iters': len(model[3]), 'final_loss': round(model[3][-1], 4), 'eta': 1.0, 'start_loss': round(model[3][0], 4),
                'w': [round(float(v), 3) for v in model[0]], 'features': fcols}
# 학습률 비교
res['logit_eta'] = {}
for eta in (0.01, 0.1, 1.0, 5.0):
    m_ = train_logit(train[fcols].values, train.y.values, eta=eta, iters=20000)
    res['logit_eta'][eta] = [len(m_[3]), round(m_[3][-1], 4)]

pv = proba(model, val[fcols].values); pt = proba(model, test[fcols].values)
res['val_cm'] = {t: dict(cm(val.y.values, pv, t), C=cost(cm(val.y.values, pv, t))) for t in (0.3, 0.5, 0.7)}
tau = min(res['val_cm'], key=lambda t: (res['val_cm'][t]['C'], -t))
res['tau'] = tau
res['test_cm'] = {t: dict(cm(test.y.values, pt, t), C=cost(cm(test.y.values, pt, t))) for t in (0.3, 0.5, 0.7)}
res['test_n'] = len(test); res['test_pos'] = int(test.y.sum())
res['test_all_normal_acc'] = round((1 - test.y.mean()) * 100, 1)
res['test_detail'] = [[r.ym, int(r.y), round(float(p), 3)] for r, p in zip(test.itertuples(), pt)]

# k 강건성
res['k_robust'] = {}
for k in (1.1, 1.2, 1.3):
    yk = labels(df, k)
    tr = df.year <= 2022; te = df.year >= 2025
    m_ = train_logit(df.loc[tr, fcols].values, yk[tr].values, eta=1.0, iters=20000)
    c_ = cm(yk[te].values, proba(m_, df.loc[te, fcols].values), tau)
    res['k_robust'][k] = dict(per_year=round(float(yk[df.year <= 2025].groupby(df.year).sum().mean()), 2),
                              recall=c_['recall'], f1=c_['f1'])

# ---------------- 8.1 외부 대조 ----------------
d26 = df[df.year == 2026].set_index('month')
res['jun_may_ratio_pred'] = round(float(d26.billP[6] / d26.billP[5]), 3)
res['jun_may_ratio_actual'] = round(float(d26.billA[6] / d26.billA[5]), 3)
res['jun_may_kwh_ratio_actual'] = round(float(d26.kwhA[6] / d26.kwhA[5]), 3)
res['bill_2026'] = {int(m): [round(float(d26.billA[m])), round(float(d26.billP[m]))] for m in d26.index}

# ---------------- 6장: 2027년 적립 계획 ----------------
# 기온은 2015~2025년 같은 달 평균(평년값 대용), 주기는 2027년 2월~2028년 1월 (1월 부가세 납부 직후 시작)
hist = df[df.year <= 2025]
clim = hist.groupby('month')[[cols[0], cols[1]]].mean()
plan = []
for i in range(12):
    y = 2027 + (i + 1) // 12; m = (i + 1) % 12 + 1
    days, work, hol, cov = month_calendar(y, m)
    row = {cols[0]: clim.loc[m, cols[0]], cols[1]: clim.loc[m, cols[1]], 'trend': (y - 2015) + (m - 1) / 12,
           'covid': 0, 'workdays': work, 'holiday': hol}
    plan.append(dict(y=y, m=m, hol=hol, **row))
P = pd.DataFrame(plan)
P['U'] = predU(P[cols].values)
ref = P[P.m.isin([4, 5, 10])].U.mean()
P['kwh'] = STORE['base_kwh'] * P.U / ref
P['bill'] = [bill(k, m) for k, m in zip(P.kwh, P.m)]
P['tax'] = [tax(m) for m in P.m]
P['wage'] = [wage(y, m, h) for y, m, h in zip(P.y, P.m, P.hol)]
P['E'] = P.bill + P.tax + P.wage
bill_spike = P.bill >= K * P.bill.mean()
cal_spike = (P.tax > 0) | (P.hol == 1)
P['spike'] = (bill_spike | cal_spike).astype(int)
E_norm = P[P.spike == 0].E.mean()
P['x'] = np.maximum(0, P.E - E_norm)
res['plan_E_norm'] = round(float(E_norm))
res['plan_table'] = P[['y', 'm', 'kwh', 'bill', 'tax', 'wage', 'E', 'spike', 'x']].round(0).values.tolist()
res['peak_ratio_total'] = round(float(P.E.max() / P.E.mean()), 3)
res['peak_month_total'] = int(P.m[P.E.idxmax()])
res['peak_ratio_bill'] = round(float(P.bill.max() / P.bill.mean()), 3)
res['bill_peak_month'] = int(P.m[P.bill.idxmax()])
res['bill_summer_over_norm'] = round(float(P.bill.max() / P[P.m.isin([4, 5, 10])].bill.mean()), 3)

norm = P.spike == 0
res['excess_parts'] = dict(tax=round(float(P.tax.sum())),
    bill=round(float(np.maximum(0, P.bill - P.bill[norm].mean()).sum())),
    bonus=round(float(STORE['staff'] * STORE['bonus'] * P.hol.sum())))
x = P.x.values / 1e4   # 만원 단위
t = np.arange(1, 13)
R = 0.025 / 12; LAM = (0.07 / 12) / (2 * 100)   # r: 월 예금금리, λ: 부족 100만원일 때 한계벌점 = 월 대출금리

def sim(a, x, B0=0.0):
    a = np.broadcast_to(np.asarray(a, float), (12,)) if np.ndim(a) == 0 else np.asarray(a, float)
    Bt = B0 + np.cumsum(a) - np.cumsum(x)
    return Bt

def loss(a, x, lam=LAM, r=R):
    Bt = sim(a, x); s = np.maximum(0, -Bt)
    return lam * np.sum(s ** 2) + r * np.sum(np.maximum(0, Bt))

def grad(a, x, lam=LAM, r=R):
    Bt = sim(a, x); s = np.maximum(0, -Bt)
    return -2 * lam * np.sum(t[Bt < 0] * s[Bt < 0]) + r * np.sum(t[Bt > 0])

def gd(x, eta, lam=LAM, r=R, a0=0.0, iters=20000, tol=1e-3):
    """경사하강법. 손실이 꺾이는 점에서 기울기 부호가 바뀌면 학습률을 절반으로 줄임"""
    a = a0; g_prev = None
    for it in range(iters):
        g = grad(a, x, lam, r)
        if g_prev is not None and np.sign(g) != np.sign(g_prev):
            eta /= 2
        a_new = a - eta * g
        if not np.isfinite(a_new) or abs(a_new) > 1e6:
            return a_new, it + 1, False
        if abs(a_new - a) < tol:
            return a_new, it + 1, True
        a, g_prev = a_new, g
    return a, iters, False

grid = np.arange(0, 400.01, 0.1)    # 0원부터 1,000원 단위
L = np.array([loss(a, x) for a in grid])
a_grid = float(grid[L.argmin()])
a_gd, it_gd, ok = gd(x, eta=50)
res['save'] = dict(lam=LAM, r=R, a_grid=round(a_grid * 1e4), a_gd=round(a_gd * 1e4),
                   diff=round(abs(a_grid - a_gd) * 1e4), iters=it_gd,
                   short_before=int((sim(0, x) < -1e-3).sum()), short_after=int((sim(a_gd, x) < -1e-3).sum()),
                   total_excess=round(float(x.sum() * 1e4)), loss=round(float(loss(a_gd, x)), 4),
                   balance=[round(float(v * 1e4)) for v in sim(a_gd, x)])
res['save_eta'] = {}
for eta in (5, 50, 500, 5000, 50000):
    a_, it_, ok_ = gd(x, eta=eta)
    res['save_eta'][eta] = [round(float(a_ * 1e4)) if np.isfinite(a_) else None, it_, bool(ok_)]
res['save_lam'] = {}
for f in (0.5, 1, 2, 4):
    a_, _, _ = gd(x, eta=50 / f, lam=LAM * f)
    res['save_lam'][f] = [round(float(a_ * 1e4)), int((sim(a_, x) < -1e-3).sum())]

# 월별 a1~a12 (경사하강법, 12변수)
A = np.full(12, a_gd)
for it in range(200000):
    Bt = sim(A, x); s = np.maximum(0, -Bt)
    dB = -2 * LAM * s * (Bt < 0) + R * (Bt > 0)          # dL/dB_t
    g = np.array([dB[j:].sum() for j in range(12)])      # dB_t/da_j = 1 (j<=t)
    A2 = np.maximum(0, A - 20 * g)
    if np.max(np.abs(A2 - A)) < 1e-5:
        break
    A = A2
res['save_monthly'] = dict(x=[round(float(v * 1e4)) for v in x], a=[round(float(v * 1e4)) for v in A], loss=round(float(loss(A, x)), 4),
                           loss_fixed=round(float(loss(a_gd, x)), 4), iters=it + 1,
                           short=int((sim(A, x) < -1e-3).sum()))

# ---------------- 몬테카를로 ----------------
rng = np.random.default_rng(2027)
resid = (df[df.year <= 2024].U - df[df.year <= 2024].Uhat).values
years = sorted(hist.year.unique())
H = hist.set_index(['year', 'month'])
NS = 1000
X_sims = np.zeros((NS, 12))
for k in range(NS):
    Ps = P.copy()
    for i, m in enumerate(Ps.m):
        yy = rng.choice([y for y in years if (y, m) in H.index])
        Ps.loc[i, cols[0]] = H.loc[(yy, m), cols[0]]; Ps.loc[i, cols[1]] = H.loc[(yy, m), cols[1]]
    U_s = predU(Ps[cols].values) + rng.choice(resid, 12)
    kwh_s = STORE['base_kwh'] * U_s / ref
    E_s = np.array([bill(kk, m) for kk, m in zip(kwh_s, Ps.m)]) + P.tax.values + P.wage.values
    X_sims[k] = np.maximum(0, E_s - E_norm) / 1e4

def p_safe(a):
    Bt = a * t[None, :] - np.cumsum(X_sims, axis=1)
    return float(np.mean((Bt >= 0).all(axis=1)))

a_safe = next(a for a in np.arange(0, 500, 0.1) if p_safe(a) >= 0.95)
res['mc'] = dict(n=NS, a_safe=round(a_safe * 1e4), p_at_opt=round(p_safe(a_gd), 3),
                 p_at_safe=round(p_safe(a_safe), 3),
                 short_after_safe=int((sim(a_safe, x) < -1e-3).sum()))

json.dump(res, open(f'{OUT}.json', 'w'), ensure_ascii=False, indent=1)
P.to_csv(f'{OUT}_plan.csv', index=False)
pd.DataFrame(df).to_csv('dataset_full.csv', index=False)
for k, v in res.items():
    if k not in ('test_detail', 'plan_table'):
        print(k, v)
