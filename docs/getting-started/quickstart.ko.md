---
lang: ko
---

# 빠른 시작

**Language / 언어:** [English](quickstart.md) | **한국어**

5분 안에 infer-ci를 설치하고 사용해 봅니다.

## 설치

```bash
pip install -U infer-ci
```

infer-ci는 Python 3.10부터 3.13까지 지원합니다. 가상환경 설정과 다른 설치 방법은 [설치](installation.ko.md) 문서를 참고하세요.

## 첫 번째 평가

`MetricEvaluator.evaluate()`는 정답값과 모델 예측값을 입력받아, 지표값과 그 신뢰구간(CI)을 함께 반환합니다.

### 입력값

| 인자 | 설명 |
|---|---|
| `y_true` | 정답값. 1차원 NumPy 배열 또는 리스트입니다. 이진 분류에서는 `0`/`1` 레이블을 사용합니다(`1`/`2` 같은 다른 레이블은 `precision`처럼 이진 분류 전용 지표에서 거부됩니다). 회귀에서는 숫자를 사용합니다. |
| `y_pred` | 모델 예측값. `y_true`와 같은 순서, 같은 길이여야 합니다. 분류에서는 확률이 아닌 예측 **레이블**을 사용합니다. |
| `task` | 문제 유형: `'classification'`, `'regression'`, `'detection'` 중 하나입니다. |
| `metric` | 계산할 지표. 예: `'accuracy'`, `'mae'`. [사용 가능한 지표](#available-metrics)를 참고하세요. |

!!! warning
    예측 확률(예: `0.8`)을 `y_pred`에 넣어도 `accuracy`는 오류를 내지 않습니다. 확률을 레이블과 숫자로 그대로 비교하기 때문에 결과가 틀립니다(대개 `0.0`). 먼저 확률을 레이블로 바꾸세요. 예: `(proba >= 0.5).astype(int)`.

`accuracy`와 `f1`은 다중 클래스 레이블(`0`, `1`, `2`, ...)에도 사용할 수 있습니다. `precision`, `recall`, `specificity`, `npv`, `fpr`은 이진 레이블에서만 동작합니다. 다중 클래스 데이터는 [다중 클래스 분류](#3-multi-class-classification)를 참고하세요.

### 주요 옵션 {#main-options}

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `method` | `'bootstrap_bca'` | 신뢰구간 계산 방법입니다. `'wilson'` 같은 분석적 방법은 실행할 때마다 같은 결과를 냅니다. Bootstrap 방법(`'bootstrap_*'`)은 데이터를 무작위로 다시 뽑습니다. [사용 가능한 신뢰구간 방법](#available-ci-methods)을 참고하세요. |
| `confidence_level` | `0.95` | 신뢰수준입니다. `0.95`이면 95% 신뢰구간, `0.90`이면 90% 신뢰구간을 계산합니다. |
| `n_resamples` | `9999` | Bootstrap 재표집 횟수입니다. Bootstrap 방법에서만 사용합니다. `2000`처럼 작은 값을 쓰면 더 빨리 실행됩니다. |
| `random_state` | `None` | Bootstrap 방법의 난수 시드입니다. 값을 지정하면(예: `random_state=42`) 같은 데이터와 라이브러리 버전에서 신뢰구간을 재현할 수 있습니다. |
| `compute_ci` | `True` | `False`로 지정하면 신뢰구간을 계산하지 않고 지표값만 반환합니다. |
| `plot` | `False` | `True`로 지정하고 Bootstrap 방법을 사용하면, Bootstrap 결과의 히스토그램을 현재 디렉터리의 `results/` 폴더에 PNG 파일로 저장합니다. 분석적 방법과 `jackknife`에서는 무시됩니다. |

위 기본값은 `MetricEvaluator.evaluate()` 기준입니다. 지표 함수를 직접 호출할 때도([함수 직접 호출](#alternative-direct-function-calls) 참고) 같은 옵션을 사용할 수 있지만, `method`의 기본값은 함수마다 다를 수 있습니다. 예를 들어 `accuracy_score()`는 `'wilson'`, `mae()`는 `'bootstrap_bca'`를 사용합니다.

### 반환값

분류와 회귀에서 반환값은 옵션에 따라 달라집니다.

| 옵션 | 반환값 |
|---|---|
| 기본값(`compute_ci=True`) | `value, (lower, upper)` |
| `compute_ci=False` | `value`만 |
| Bootstrap 방법과 `plot=True` | `value, (lower, upper), plot_path` |

```python
value, (lower, upper) = evaluator.evaluate(...)
```

- `value`: 입력 데이터로 계산한 지표값(숫자 하나)
- `(lower, upper)`: 신뢰구간의 하한과 상한
- `plot_path`: 저장된 히스토그램 경로. 예: `results/mae_bootstrap_bca_20250101_120000.png`

아래 예제에서는 신뢰구간을 `ci`로 받아 `ci[0]`(하한)과 `ci[1]`(상한)로 읽습니다. `task='detection'`의 반환값은 다르므로 [객체 탐지 가이드](../object-detection-metrics-usage.md)를 참고하세요.

### 분류 예제

```python
from infer_ci import MetricEvaluator
import numpy as np

# Sample binary classification data
y_true = np.array([0, 1, 1, 0, 1, 1, 0, 0, 1, 1])
y_pred = np.array([0, 1, 1, 0, 0, 1, 0, 0, 1, 1])

# Initialize evaluator
evaluator = MetricEvaluator()

# Compute accuracy with Wilson interval
accuracy, ci = evaluator.evaluate(
    y_true=y_true,
    y_pred=y_pred,
    task='classification',
    metric='accuracy',
    method='wilson'
)

print(f"Accuracy: {accuracy:.3f}")
print(f"95% CI: [{ci[0]:.3f}, {ci[1]:.3f}]")
```

**출력:**
```
Accuracy: 0.900
95% CI: [0.596, 0.982]
```

Wilson 구간은 공식으로 계산하므로, 이 예제는 실행할 때마다 같은 결과를 출력합니다.

### 회귀 예제

```python
from infer_ci import MetricEvaluator
import numpy as np

# Sample regression data
y_true = np.array([3.0, -0.5, 2.0, 7.0, 5.0])
y_pred = np.array([2.5, 0.0, 2.0, 8.0, 4.5])

# Initialize evaluator
evaluator = MetricEvaluator()

# Compute MAE with bootstrap
mae, ci = evaluator.evaluate(
    y_true=y_true,
    y_pred=y_pred,
    task='regression',
    metric='mae',
    method='bootstrap_bca',
    n_resamples=2000,
    random_state=42
)

print(f"MAE: {mae:.3f}")
print(f"95% CI: [{ci[0]:.3f}, {ci[1]:.3f}]")
```

**출력:**
```
MAE: 0.500
95% CI: [0.200, 0.800]
```

Bootstrap 방법은 데이터를 무작위로 다시 뽑습니다. `random_state=42`를 지정하면 같은 데이터와 라이브러리 버전에서 신뢰구간을 재현할 수 있습니다. `random_state`를 지정하지 않으면 MAE 값은 같지만 신뢰구간은 실행마다 조금씩 달라질 수 있습니다.

Bootstrap이 실행되는 동안 `Bootstrap CI (BCA): 100%|...| 2006/2006` 같은 진행 표시줄도 함께 출력됩니다. BCa 방법은 구간을 보정하기 위한 계산을 추가로 수행하므로, 전체 횟수는 `n_resamples + 표본 수 + 1`(여기서는 2000 + 5 + 1)입니다.

## 다른 방법: 함수 직접 호출 {#alternative-direct-function-calls}

지표 함수를 직접 호출할 수도 있습니다.

```python
from infer_ci import accuracy_score, mae
import numpy as np

# Classification
y_true = np.array([0, 1, 1, 0, 1])
y_pred = np.array([0, 1, 1, 0, 0])

acc, ci = accuracy_score(y_true, y_pred, method='wilson')
print(f"Accuracy: {acc:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]")

# Regression
y_true = np.array([3.0, -0.5, 2.0, 7.0])
y_pred = np.array([2.5, 0.0, 2.0, 8.0])

mae_val, ci = mae(y_true, y_pred, random_state=42)
print(f"MAE: {mae_val:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]")
```

**출력:**
```
Accuracy: 0.800 [0.376, 0.964]
MAE: 0.500 [0.125, 0.875]
```

`accuracy_score()`의 기본 방법은 Wilson 구간이고 `mae()`의 기본 방법은 Bootstrap BCa이므로, MAE 신뢰구간을 재현할 수 있도록 `random_state=42`를 지정했습니다.

## 자주 쓰는 작업 흐름

### 1. 여러 지표 평가하기 {#1-evaluating-multiple-metrics}

```python
from infer_ci import MetricEvaluator
import numpy as np

y_true = np.array([0, 1, 1, 0, 1, 1, 0, 0, 1, 1])
y_pred = np.array([0, 1, 1, 0, 0, 1, 0, 0, 1, 1])

evaluator = MetricEvaluator()

metrics = ['accuracy', 'precision', 'recall', 'f1']

for metric in metrics:
    value, ci = evaluator.evaluate(
        y_true=y_true,
        y_pred=y_pred,
        task='classification',
        metric=metric,
        method='wilson'
    )
    print(f"{metric.capitalize():12s}: {value:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]")
```

**출력:**
```
Accuracy    : 0.900 [0.596, 0.982]
Precision   : 1.000 [0.566, 1.000]
Recall      : 0.833 [0.436, 0.970]
F1          : 0.909 [0.732, 1.000]
```

`0`/`1` 레이블에서 `f1`은 클래스 `1`의 이진 F1 점수를 반환합니다. 다중 클래스 레이블에서는 기본적으로 micro-F1을 반환하며, 모든 클래스에 같은 가중치를 주려면 `f1_score()`에 `average='macro'`를 지정하세요.

이진 F1의 신뢰구간은 델타 방법(delta method)으로 계산하므로 `method='wilson'`이 적용되지 않습니다. 그래서 이 예제는 `UserWarning: method='wilson' is ignored for binary F1 ...` 경고도 함께 출력합니다. F1에 Bootstrap을 쓰려면 `method='bootstrap_bca'` 같은 Bootstrap 방법을 지정하세요.

!!! note "PyPI의 infer-ci 0.2.1"
    PyPI의 0.2.1에서는 `f1`이 모든 레이블에 micro 평균을 사용하므로, 이 예제는 `F1 : 0.900 [0.714, 1.086]`을 출력합니다(단일 레이블 데이터에서 micro-F1은 정확도와 같습니다). 또한 Takahashi F1 신뢰구간의 상한이 `1.0`을 넘을 수 있습니다. 0.2.1에서 이진 F1 점수를 얻으려면 `f1_score()`에 `average='binary'`를 지정하세요.

### 2. 신뢰구간 방법 비교하기

```python
from infer_ci import accuracy_score
import numpy as np

y_true = np.array([0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1])
y_pred = np.array([0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1])

methods = ['wilson', 'normal', 'bootstrap_bca']

for method in methods:
    acc, ci = accuracy_score(y_true, y_pred, method=method, n_resamples=2000, random_state=42)
    width = ci[1] - ci[0]
    print(f"{method:15s}: [{ci[0]:.3f}, {ci[1]:.3f}] (width: {width:.3f})")
```

**출력:**
```
wilson         : [0.621, 0.963] (width: 0.341)
normal         : [0.695, 1.000] (width: 0.305)
bootstrap_bca  : [0.600, 1.000] (width: 0.400)
```

같은 데이터라도 방법마다 신뢰구간이 다릅니다. 표본이 15개뿐이라 구간이 넓습니다(약 0.3~0.4). `n_resamples`와 `random_state`는 `bootstrap_bca`에서만 사용하며, 분석적 방법은 이 값을 무시합니다.

### 3. 다중 클래스 분류 {#3-multi-class-classification}

```python
from infer_ci import classification_report_with_ci
import numpy as np

y_true = [0, 1, 2, 2, 2, 1, 1, 1, 0, 2, 2, 1, 0, 2, 2, 1, 2, 2, 1, 1]
y_pred = [0, 1, 0, 0, 2, 1, 1, 1, 0, 2, 2, 1, 0, 1, 2, 1, 2, 2, 1, 1]

report = classification_report_with_ci(y_true, y_pred)  # returns a pandas DataFrame
print(report.to_string())
```

**출력:**
```
     Class  Precision  Recall  F1-Score    Precision CI       Recall CI   F1-Score CI  Support
0  Class 0      0.600   1.000     0.750  (0.231, 0.882)    (0.439, 1.0)  (0.415, 1.0)        3
1  Class 1      0.889   1.000     0.941   (0.565, 0.98)    (0.676, 1.0)  (0.826, 1.0)        8
2  Class 2      1.000   0.667     0.800     (0.61, 1.0)  (0.354, 0.879)  (0.578, 1.0)        9
3    micro      0.850   0.850     0.850    (0.694, 1.0)    (0.694, 1.0)  (0.694, 1.0)       20
4    macro      0.830   0.889     0.830  (0.671, 0.988)  (0.786, 0.992)  (0.656, 1.0)       20
```

클래스마다 일대다(one-vs-rest) 방식으로 평가합니다. 정밀도와 재현율의 신뢰구간은 Wilson 구간을, 클래스별 F1은 이진 F1 구간(델타 방법)을, `micro`/`macro` 행은 Takahashi 방법을 사용합니다. 상한은 `1.0`을 넘지 않도록 잘립니다(PyPI의 0.2.1에서는 `1.0`을 넘을 수 있습니다).

## 사용 가능한 지표 {#available-metrics}

```python
from infer_ci import MetricEvaluator

evaluator = MetricEvaluator()

for task in ['classification', 'regression', 'detection']:
    print(f"{task}: {evaluator.get_available_metrics(task)}")
```

**출력:**
```
classification: ['accuracy', 'precision', 'recall', 'specificity', 'npv', 'fpr', 'f1', 'precision_takahashi', 'recall_takahashi', 'auc', 'jaccard']
regression: ['mae', 'mse', 'rmse', 'r2', 'mape', 'iou', 'med_abs_err', 'mean_bia_dev', 'huber_loss', 'exp_var_score', 'sym_mean_abs_per_error', 'rmse_log', 'adjusted_r2_score']
detection: ['map', 'map50', 'precision', 'recall']
```

### 분류 지표

- `accuracy` - 정확도: 맞게 예측한 비율(이진·다중 클래스)
- `precision` - 정밀도(양성 예측도, Positive Predictive Value, 이진 전용)
- `recall` - 재현율(참양성률, True Positive Rate, 민감도, 이진 전용)
- `specificity` - 특이도(참음성률, True Negative Rate, 이진 전용)
- `npv` - 음성 예측도(Negative Predictive Value, 이진 전용)
- `fpr` - 위양성률(False Positive Rate, 이진 전용)
- `f1` - F1 점수. 기본적으로 `0`/`1` 레이블에서는 이진 F1(델타 방법 구간), 다중 클래스 레이블에서는 micro-F1(Takahashi 방법)
- `precision_takahashi`, `recall_takahashi` - Takahashi 방법으로 계산한 정밀도와 재현율(이진·다중 클래스)
- `auc` - ROC AUC. 현재 `evaluate(metric='auc')`는 어떤 방법을 써도 오류가 나므로, `roc_auc_score(y_true, y_score)`를 직접 호출하세요. 레이블이 아닌 예측 점수나 확률을 입력받고, 기본적으로 DeLong 방법을 사용합니다.
- `jaccard` - 양성 클래스의 Jaccard 지수(IoU, 이진 전용)

### 회귀 지표

- `mae` - 평균 절대 오차(Mean Absolute Error)
- `mse` - 평균 제곱 오차(Mean Squared Error)
- `rmse` - 평균 제곱 오차의 제곱근(Root Mean Squared Error)
- `r2` - 결정계수(R² Score)
- `mape` - 평균 절대 백분율 오차(Mean Absolute Percentage Error)
- `iou` - IoU(Intersection over Union)
- `med_abs_err` - 중앙 절대 오차(Median Absolute Error)
- `mean_bia_dev` - 평균 편향 편차(Mean Bias Deviation)
- `huber_loss` - Huber 손실(`delta=...` 지정)
- `exp_var_score` - 설명 분산 점수(Explained Variance Score)
- `sym_mean_abs_per_error` - 대칭 평균 절대 백분율 오차(Symmetric MAPE)
- `rmse_log` - 로그 평균 제곱 오차의 제곱근(Root Mean Squared Logarithmic Error)
- `adjusted_r2_score` - 조정 결정계수(Adjusted R², `num_features=...` 필요)

!!! note "PyPI의 infer-ci 0.2.1"
    PyPI의 0.2.1에는 앞의 회귀 지표 6개(`mae`~`iou`)만 있고 `jaccard`는 없습니다. 나머지 지표를 사용하려면 개발 버전을 설치하세요(`pip install git+https://github.com/humblebeeai/infer-ci.git`).

### 객체 탐지 지표

- `map` - mAP @0.5:0.95(mean Average Precision)
- `map50` - mAP @0.5
- `precision` - 탐지 정밀도
- `recall` - 탐지 재현율

## 사용 가능한 신뢰구간 방법 {#available-ci-methods}

```python
from infer_ci import MetricEvaluator

evaluator = MetricEvaluator()

for task in ['classification', 'regression', 'detection']:
    print(f"{task}: {evaluator.get_available_methods(task)}")
```

**출력:**
```
classification: ['wilson', 'normal', 'agresti_coull', 'beta', 'jeffreys', 'binom_test', 'bootstrap_bca', 'bootstrap_percentile', 'bootstrap_basic']
regression: ['bootstrap_bca', 'bootstrap_percentile', 'bootstrap_basic', 'jackknife']
detection: ['bootstrap_bca', 'bootstrap_percentile', 'bootstrap_basic']
```

### 분류

**분석적 방법**(실행할 때마다 같은 결과):

- `wilson` - Wilson 점수 구간(정확도, 정밀도, 재현율 같은 비율에 권장)
- `normal` - 정규 근사(Wald)
- `agresti_coull` - Agresti-Coull 구간
- `beta` - Clopper-Pearson(정확) 구간
- `jeffreys` - Jeffreys 구간
- `binom_test` - 이항 검정 기반 구간

**Bootstrap 방법**(데이터를 다시 뽑음, 재현하려면 `random_state` 지정):

- `bootstrap_bca` - BCa(편향 보정 가속, `evaluate()`의 기본값)
- `bootstrap_percentile` - 백분위수(Percentile)
- `bootstrap_basic` - 기본(Basic)

!!! note
    - `f1`에는 분석적 방법 이름이 사용되지 않습니다. `0`/`1` 레이블에서는 델타 방법으로 구간을 계산하고 방법이 무시된다는 `UserWarning`이 출력됩니다. 다중 클래스 레이블에서는 어떤 분석적 방법 이름을 지정해도 같은 Takahashi 구간을 반환합니다. Bootstrap 방법은 두 경우 모두 사용할 수 있습니다.
    - PyPI의 0.2.1에서는 `precision_takahashi`와 `recall_takahashi`도 마찬가지이며, `evaluate()`에서 Bootstrap 방법을 지정하면 오류가 납니다.
    - `evaluate()`에서 분류의 `method`로 `jackknife`와 `takahashi`는 사용할 수 없습니다.

### 회귀

- `bootstrap_bca` - Bootstrap BCa(기본값)
- `bootstrap_percentile` - Bootstrap 백분위수
- `bootstrap_basic` - Bootstrap 기본(Basic)
- `jackknife` - Jackknife 재표집(실행할 때마다 같은 결과)

모든 회귀 지표에서 네 가지 방법을 모두 사용할 수 있습니다.

## 실전 예제

### scikit-learn 모델 평가하기

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from infer_ci import MetricEvaluator
import numpy as np

# Load data
iris = load_iris()
X, y = iris.data, iris.target

# Binary classification (class 0 vs rest)
y_binary = (y == 0).astype(int)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y_binary, test_size=0.3, random_state=42
)

# Train model
clf = RandomForestClassifier(random_state=42)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

# Evaluate with confidence intervals
evaluator = MetricEvaluator()

for metric in ['accuracy', 'precision', 'recall', 'f1']:
    value, ci = evaluator.evaluate(
        y_true=y_test,
        y_pred=y_pred,
        task='classification',
        metric=metric,
        method='wilson'
    )
    print(f"{metric.capitalize():12s}: {value:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]")
```

**출력:**
```
Accuracy    : 1.000 [0.921, 1.000]
Precision   : 1.000 [0.832, 1.000]
Recall      : 1.000 [0.832, 1.000]
F1          : 1.000 [1.000, 1.000]
```

모델이 테스트 표본 45개를 모두 맞혔습니다. 그래도 Wilson 구간을 보면, 표본이 45개일 때 실제 정확도는 약 0.92까지 낮을 수 있습니다. F1 신뢰구간의 폭이 0인 이유는 오류가 하나도 없으면 델타 방법 구간이 불확실성을 나타내지 못하기 때문입니다. 이 예제도 F1에 `method='wilson'`을 썼기 때문에 `UserWarning`을 출력합니다([여러 지표 평가하기](#1-evaluating-multiple-metrics) 참고).

## 다음 단계

- [예제](examples.md)
- [객체 탐지 가이드](../object-detection-metrics-usage.md)
- [MetricEvaluator API](../api-docs/MetricEvaluator.md)
- [API 레퍼런스](../api-docs/index.md)

## 공통 매개변수

`MetricEvaluator.evaluate()`와 지표 함수는 다음 매개변수를 받습니다(자세한 내용은 [주요 옵션](#main-options) 참고).

- `method` - 신뢰구간 계산 방법. `evaluate()`의 기본값은 `'bootstrap_bca'`입니다. 지표 함수를 직접 호출할 때는 함수마다 기본값이 다릅니다. 예를 들어 `accuracy_score()`는 `'wilson'`, `mae()`는 `'bootstrap_bca'`를 사용합니다.
- `confidence_level` - 신뢰수준(기본값: 0.95)
- `n_resamples` - Bootstrap 재표집 횟수(기본값: 9999, Bootstrap 방법 전용)
- `random_state` - Bootstrap 방법의 난수 시드(기본값: None)
- `compute_ci` - 신뢰구간 계산 여부(기본값: True)
- `plot` - Bootstrap 결과의 히스토그램을 `results/` 폴더에 저장(기본값: False, Bootstrap 방법 전용)

## 팁

1. 이진 분류 지표에는 **Wilson 방법**을 권장합니다.
2. **Bootstrap BCa**는 `evaluate()`의 기본 방법이며 대부분의 경우에 잘 맞습니다.
3. 결과를 재현하려면 `random_state`를 사용하세요.
4. 기본값 `n_resamples=9999`로 안정적인 신뢰구간을 얻을 수 있습니다. 더 빠르게 실행하려면 작은 값(예: 2000)을 사용하세요.
5. Bootstrap 방법에서 `plot=True`를 사용하면 분포를 시각화할 수 있습니다.
6. 모든 예측이 맞으면 Bootstrap 방법은 불확실성을 나타낼 수 없습니다. `bootstrap_percentile`은 `[1.000, 1.000]`처럼 폭이 0인 신뢰구간을, `bootstrap_bca`는 SciPy `DegenerateDataWarning`과 함께 `nan` 경계를 반환합니다. 이 경우에는 `wilson` 같은 분석적 방법을 사용하세요.

## 도움 받기

- 📖 [전체 문서](https://humblebeeai.github.io/infer-ci/)
- 🌐 [프로젝트 웹사이트와 온라인 데모](https://infer.humblebee.ai)
- 🐛 [질문과 버그 제보(GitHub Issues)](https://github.com/humblebeeai/infer-ci/issues)
