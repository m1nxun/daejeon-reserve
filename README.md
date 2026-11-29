# 대전 소상공인 비상자금 계획

다중회귀와 경사하강법을 활용한 대전 소상공인 월별 지출 급증 시기 예측 및 비상자금 적립 계획 최적화
(대전대신고 2학년 20803 권민준, 2026 인공지능 수학 프로젝트)

- 웹: https://m1nxun.github.io/daejeon-reserve/
- 저장소: https://github.com/m1nxun/daejeon-reserve

## 파일 구성

| 파일 | 내용 |
| --- | --- |
| index.html | 웹 페이지. 학습 결과(model.json)가 안에 들어 있어 이 파일 하나로 동작 |
| model.json | 회귀 계수 β, 로지스틱 계수 w와 표준화 값, 평년 냉·난방도일(기온 차별), 과거 기온 편차, 회귀 잔차, 2026~2029 달력 |
| template.html | 웹 원본. `__MODEL__` 자리에 model.json이 들어감 |
| build.py | template.html + model.json → index.html |
| python/kepco_daejeon_ilban_raw.csv | 한전 시군구별 전력판매량(계약종별) 대전 5개 구 일반용, 2015.1~2026.9, kWh |
| python/daily_temp.json | Open-Meteo ERA5 대전 일평균기온, 2015.1.1부터 하루 간격 (2026.10.31까지) |
| python/daejeon_degree_days.csv | 월별 냉방도일·난방도일 (기준 16·18·20℃) |
| python/calendar_data.py | 공휴일, 설·추석, 부처님 오신 날, 최저임금 직접 입력값 |
| python/step1_regression.py | 다중회귀: 기준온도·검침 시차 비교, 전진 선택, 정규방정식과 경사하강법 비교, 평가 |
| python/step2_classify_save.py | 로지스틱 회귀, 혼동행렬, 적립 경사하강법, 몬테카를로 |
| python/export_model.py | model.json 만들기 |
| python/step1.json, step2.json, step2_plan.csv | 위 코드의 실행 결과 (dataset.csv, dataset_full.csv는 실행하면 생성) |

## 다시 실행하기

```
cd python
python step1_regression.py
python step2_classify_save.py
python export_model.py
cd ..
python build.py
```

필요한 라이브러리: numpy, pandas

## 자료 출처
- 한국전력공사 시군구별 전력판매량 정보제공 (kepco.co.kr 자료실 > 전력통계 > 전력판매량), 2026-11-28 수집
- Open-Meteo Historical Weather API (ECMWF ERA5 재분석), 북위 36.37°, 동경 127.37°
- 한전 전기요금표 일반용전력(갑)Ⅰ 저압 (2023.5.16 시행)
