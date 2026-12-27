# TorchClinic

[English](README.md)

PyTorch 순전파에서 시간이 오래 걸리는 모듈을 찾고, 오프라인 보고서로 다음에 검증할 작업을 정하세요.

![TorchClinic · ImageClassifier · CPU](docs/assets/report.png)

[동작 GIF](docs/assets/walkthrough.gif) · [예제 코드](examples/diagnose.py) · [측정 JSON](docs/assets/demo.json) · [HTML 파일](docs/demo.html) · [기존 ResNet-18 보고서](https://homesweetlove.github.io/torchclinic.html)

## 0.2 후보판 설치

먼저 [사용할 장치에 맞는 PyTorch](https://pytorch.org/get-started/locally/)를 준비하세요. Git이 설치된 환경에서 다음 명령을 실행합니다.

```bash
python -m pip install "git+https://github.com/homesweetlove/torchclinic.git@feature/clinic-quickstart"
```

저장소를 내려받았다면 `python -m pip install .`을 실행하세요. 프로세스 메모리까지 보려면 `python -m pip install ".[rss]"`를 사용합니다. 필수 의존성은 torch와 numpy입니다. **PyPI 미배포 상태입니다.** 관리자가 공식 배포를 확인한 뒤에만 `pip install torchclinic`을 사용하세요.

## 30초 빠른 시작

```python
import torch
from torch import nn
import torchclinic

model = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, 10))
sample_input = torch.randn(32, 128)
report = torchclinic.diagnose(model, sample_input)
report.show()
report.save("report.html")
report.save("report.json")
```

로컬에서 report.html을 여세요. 모델과 입력을 실제 사용 중인 것으로 교체하면 됩니다. 튜플과 리스트는 위치 인자로, 딕셔너리는 키워드 인자로 전달됩니다. 실제 사용을 대표하는 배치를 준비하세요. 실행 시간은 장치와 모델 규모에 따라 달라집니다.
진단이 오래 걸릴 때는 `diagnose`에 `verbose=True`를 전달하면 단계별 진행 상황을 볼 수 있습니다.

먼저 `torchclinic.diagnose(model, sample_input, fast=True)`를 실행하거나 CLI에서 모델과 입력 크기를 지정하고 `torchclinic analyze --fast`를 사용하세요. 빠른 모드는 추론 전용이며 **측정 단계마다** 준비 3회와 본 측정 10회를 실행합니다. Python 기본 진단은 단계마다 30회 측정합니다. 직접 지정한 횟수가 우선합니다. 모듈 순위와 상위 백분위 지연 시간은 기본 모드로 다시 확인하세요.

Hook 오버헤드는 Hook을 적용한 루트 모듈 시간과 미적용 지연 시간의 중앙값을 비교합니다. 두 시계열에서 각각 연속된 구간을 독립적으로 재표집해 95% 신뢰구간을 구합니다. 각 단계에 유효한 측정값 10개 이상과 재표집 100회 이상이 필요합니다. 실행 간 변동은 반영하지 않으며 음수만으로 가속 효과를 입증할 수 없습니다. 근거가 부족하면 JSON의 제거율은 `null`로 저장합니다. 원시 관측값은 `report.data`에 보존됩니다.

### 적응형 순위 측정

`torchclinic.diagnose(model, sample_input, adaptive=True)` 또는 CLI `--adaptive`를 사용하세요. 빠른 모드나 반복 횟수 지정과 함께 쓸 수 없습니다. 지연 시간은 10회 측정합니다. 모듈별 시간은 먼저 10회 측정하고 선두 후보가 하나로 좁혀지지 않으면 20회를 한 번 더 측정합니다. 첫 10회도 결과에 포함합니다. 실제 횟수는 `report["adaptive"]`에서 확인하세요. 측정 결과에 따라 횟수를 조정하므로 신뢰구간은 탐색용입니다.

모든 모드에서 `bottlenecks.rank_candidates`에 선두와 평균 시간 비중이 선두의 95% 이상인 모듈을 담습니다. 같은 표본에서 계산한 선두와의 비중 차이의 부트스트랩 하위 2.5백분위수가 0 이하인 모듈도 포함합니다. 비중이 0인 모듈과 자식이 실행된 루트는 제외합니다. 후보 목록은 경고 판정에 영향을 주지 않습니다. Hook 신뢰구간 폭이 50%p 이상이면 경고합니다. 두 기준은 경험적으로 정했으므로 고정 횟수로 재확인하세요.

## 결과 읽기

화면은 [CNN 예제](examples/diagnose.py)를 시드 42, 배치 8로 CPU에서 30회 측정한 결과입니다. 위의 작은 MLP를 실행하면 다른 값이 나옵니다.

```text
latency (batch 8): p50 13.176 ms  p95 25.988  p99 30.356
features.1   72.6% [71.9,73.4]   9.4324 ms   hypothesis=compute   FLAG evidence=strong
```

해당 합성곱의 비중은 후크를 붙인 순전파 시간의 72.6%입니다. torch.profiler로 이 연산부터 확인하세요. 구간은 시간 비중의 불확실성을 보여 주며, 최적화로 단축할 수 있는 시간은 따로 검증해야 합니다.

## 핵심 기능

- 후크 없는 지연시간과 후크를 붙인 모듈별 자체 시간을 구분하고, 부트스트랩 구간과 후크 비용 추정치를 제공합니다.
- 텐서 크기, 선택적 RSS, 가능한 경우 CUDA 할당기 통계, 활성화 분포와 미지원 연산을 보여 줍니다.
- 권고사항을 근거와 위험도에 따라 정렬합니다. 간편 진단은 역전파, 채널 상관관계, 모델 복제 실험을 생략합니다. HTML·JSON·CSV 저장을 지원합니다.
- 기존 `Doctor`로 데이터셋 분석, 학습 모니터링, 모델 복제 실험을 실행할 수 있습니다. `torchclinic env`로 실행 환경을 확인하세요.

## 도구 선택

| 도구 | 적합한 용도 |
|---|---|
| [PyTorch Profiler](https://docs.pytorch.org/docs/stable/profiler.html) | 연산자 추적, 장치 활동과 메모리 할당 이벤트 |
| [torchinfo](https://github.com/TylerYep/torchinfo) | 모델 구조, 텐서 모양과 파라미터 요약 |
| [DeepSpeed Flops Profiler](https://deepspeed.readthedocs.io/en/latest/flops-profiler.html) | 모듈별 FLOPs, MACs, 파라미터와 지연시간 |
| TorchClinic | 반복 추론 측정, 시간 비중의 불확실성과 점검 우선순위 |

## 벤치마크

Linux CPU에서 모델 10종을 시드 3개로 실행했습니다. 별도 합성 실험 27건에서 주입한 지연 18건을 모두 찾았고 오탐은 10건에서 0건으로 줄었습니다. 실제 모델의 탐지 정확도는 검증되지 않았습니다. 최초 MLP 진단 시간은 35.94 → 44.77ms로 증가했습니다. 단일 배치의 상관관계 계산을 제외한 후속 측정에서는 33.71 → 17.48ms였으나 후크 비용 추정치는 높아졌습니다. ViT의 1위 모듈은 시드마다 달랐습니다. [평가 기준, 원시 결과 및 성능 저하 사례](benchmarks/README.md).

기존 EXP-000~017의 GPU 실험은 GB10 한 대에서 진행했습니다. EXP-003에서 메모리 트래픽 기준선 대비 F1 우위를 입증하지 못했고 EXP-017에서는 그래디언트 클리핑을 과도하게 권했습니다. [기존 결과](EXPERIMENTS.md) · [원본 데이터](https://github.com/homesweetlove/torchclinic/releases/tag/v0.1.0).

## 호환성과 한계

선언한 최소 버전은 Python 3.10, PyTorch 2.2, NumPy 1.24입니다. 이번 실행 환경은 Linux x86-64, Python 3.12.16, PyTorch 2.16.0+cpu입니다. Windows와 macOS는 CI 검증 대상으로 설정했습니다. 이번 실행에서 CUDA와 최소 버전 조합은 검증하지 않았습니다.

신뢰하는 단일 CPU 또는 CUDA 장치의 eager 모델을 사용하세요. 후크가 Transformer의 융합 경로를 비활성화할 수 있고 함수형 연산은 부모 모듈에 귀속될 수 있습니다. 근거 등급은 반복 안정성을 나타내며 원인 분류는 가설입니다. 단일 배치로 죽은 뉴런을 확정할 수 없습니다. CPU 할당기 피크는 측정되지 않으며 RSS는 다른 할당량과 겹칩니다. CUDA 피크 카운터는 분석 중 초기화됩니다. 모델 코드는 반복 실행되며 부작용이 있을 수 있습니다.

## 기술 문서와 기여

[API 가이드](docs/guide.md) · [알고리즘](docs/algorithms.md) · [연구 보고서](docs/technical_report.ko.md) · [재현 방법](REPRODUCIBILITY.md) · [로드맵](docs/roadmap.md)

[기여 안내](CONTRIBUTING.md)에 따라 최소 재현 코드, 테스트, 측정 조건을 함께 제출하세요. [보안](SECURITY.md) · [행동 강령](CODE_OF_CONDUCT.md)

## 라이선스

코드는 [MIT](LICENSE), 기존 원시 데이터 압축파일은 CC BY 4.0을 따릅니다.
