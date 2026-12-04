# KoCoSa 한국어 비꼼 탐지

한국어 대화의 마지막 응답이 비꼼인지 분류한다. 마지막 응답만 사용하는 모델과 앞선 대화를 함께 사용하는 모델을 비교해, 맥락이 분류에 어떤 영향을 주는지 살펴본다.

## 데이터와 전처리

KoCoSa의 공식 분할을 사용했다. 학습 10,466건, 검증 1,321건, 테스트 1,037건이다. [KoCoSa 데이터셋](https://huggingface.co/datasets/YuminKim/KoCoSa)

- `Context`는 앞선 대화, `Response`는 분류할 마지막 응답이다. 정답에는 `Sarcasm_Label`을 사용하고, `Sarcasm_Explanation`은 모델 입력에서 제외했다.
- 빈 맥락과 응답, 정확히 일치하는 중복을 검사했다. 화자 표시인 `A:`와 `B:`를 제거하고, 정규식으로 한국어, 숫자, 문장부호 등을 토큰화했다.
- 학습 데이터에서 2번 이상 등장한 토큰으로 어휘를 만들었다. `<UNK>`를 포함해 총 23,206개이며, 검증 데이터의 미등록어 비율은 맥락 9.98%, 응답 11.72%였다.
- IDF는 학습 대화에서 계산했다. 맥락과 응답을 각각 TF-IDF 희소 벡터로 변환하고 L2 정규화했다.

## 비교 실험

| 모델 | 입력과 분류 방법 |
| --- | --- |
| A | 학습 데이터에서 가장 많은 라벨인 `Sarcasm`을 항상 예측 |
| B | 응답 TF-IDF 벡터와 맥락 위치의 0 벡터를 입력으로 쓰는 로지스틱 회귀 |
| C | 응답 TF-IDF 벡터와 실제 맥락 TF-IDF 벡터를 입력으로 쓰는 로지스틱 회귀 |

B와 C는 같은 어휘, IDF, 분류 방법, 입력 차원을 사용한다. 검증 데이터에서 두 모델의 평균 Macro-F1이 가장 높은 공통 L2 규제 강도 `0.0001`을 선택했다. 예측 임계값은 `0.5`로 고정했으며, 모델과 설정을 저장한 뒤 테스트를 평가했다.

## 평가 결과

| 모델 | 검증 Accuracy | 검증 Macro-F1 | 테스트 Accuracy | 테스트 Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| A | 60.64% | 37.75% | 54.97% | 35.47% |
| B | 72.67% | 68.90% | 72.23% | **70.06%** |
| C | 73.28% | 69.73% | 71.26% | 69.19% |

검증에서는 C의 Macro-F1이 더 높았고, 테스트에서는 B가 C보다 0.87%p 높았다. 테스트에서 C는 B가 틀린 42건을 맞혔고, B가 맞힌 52건을 틀렸다. 이 TF-IDF 구성에서는 맥락을 추가했을 때 일부 예측은 개선됐지만 전체 테스트 성능은 낮아졌다.

- [테스트 지표와 혼동 행렬](results/test_metrics.json)
- [테스트 오류 사례 10건과 해석](results/error_analysis.md)
- [새 대화 5건의 예측 결과](results/demo_predictions.json)

Codex로 작성한 새 대화 5건을 확정 모델로 예측했다. 상자를 옮기는 두 대화에서 B의 비꼼 점수는 모두 78.82%였다. C는 84.53%와 85.66%로 두 건 모두 비꼼을 예측했다. 안내문 대화 두 건에서 B는 모두 52.03%로 비꼼을 예측했다. C는 46.11%와 53.15%로 달라져 일반 응답과 비꼼을 각각 맞혔다. 배송지 수정 사례에서는 B와 C가 모두 일반 응답을 예측했다.

## 실행 방법

Windows PowerShell에서 저장소 폴더를 열고 실행한다. 실험 환경은 Python 3.13.17이다.

### 1. 가상환경과 패키지 설치

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
```

### 2. 학습·검증 데이터 다운로드

```powershell
New-Item -ItemType Directory -Path '.\data\raw' -Force
$revision = 'd6d570a423ea083e79c16f42bddb25bd6493c2b6'
$datasetUrl = "https://huggingface.co/datasets/YuminKim/KoCoSa/resolve/$revision/KoCoSa_dataset"
Invoke-WebRequest -UseBasicParsing -Uri "$datasetUrl/KoCoSa_train.json" -OutFile '.\data\raw\KoCoSa_train.json'
Invoke-WebRequest -UseBasicParsing -Uri "$datasetUrl/KoCoSa_dev.json" -OutFile '.\data\raw\KoCoSa_dev.json'
```

### 3. 어휘 생성, 검증, 모델 저장

`artifacts/frozen_settings.json`이 없는 작업 폴더에서 아래 명령을 순서대로 실행한다. 모델과 설정이 이미 저장된 작업 폴더에서는 4단계로 진행한다.

```powershell
.\.venv\Scripts\python.exe .\inspect_kocosa.py
.\.venv\Scripts\python.exe .\build_vocab.py
.\.venv\Scripts\python.exe .\check_vocab.py
.\.venv\Scripts\python.exe .\baseline_a.py
.\.venv\Scripts\python.exe .\compare_bc.py
.\.venv\Scripts\python.exe .\save_models.py
```

`compare_bc.py`는 검증 결과를 `validation_selection.json`에 저장한다. `save_models.py`는 학습 데이터로 모델을 학습한 뒤 IDF, 모델, 확정 설정을 `artifacts/`에 저장하고 모델을 불러왔을 때 예측이 일치하는지 확인한다.

### 4. 테스트 평가와 오류 사례 선택

모델과 설정을 확정한 뒤, 같은 PowerShell 창에서 실행한다.

```powershell
Invoke-WebRequest -UseBasicParsing -Uri "$datasetUrl/KoCoSa_test.json" -OutFile '.\data\raw\KoCoSa_test.json'
.\.venv\Scripts\python.exe .\evaluate_test.py
.\.venv\Scripts\python.exe .\analyze_errors.py
```

평가 결과는 `results/test_metrics.json`과 `results/test_predictions.csv`에 저장된다. 오류 사례 선택에는 시드 `42`를 사용하며, 선택한 사례 ID는 `results/error_cases.json`에 기록된다.

### 5. 새 대화 예측

`demo_inputs.json`의 대화 5건을 저장된 모델로 분류한다.

```powershell
.\.venv\Scripts\python.exe .\predict_demo.py
```

예측 라벨과 비꼼 점수는 `results/demo_predictions.json`에 저장된다.
