# TorchClinic

[English](README.md)

[ResNet-18 CPU 실행 보고서 보기](https://homesweetlove.github.io/torchclinic.html) · [예제 코드](examples/quickstart.py)

TorchClinic는 PyTorch 모델을 측정해서 진단하는 라이브러리입니다.

시간과 메모리가 **어디에** 쓰이는지, **왜** 그런지, 그 판단을 얼마나 믿을 수
있는지, **다음에 무엇을 해 볼지** 알려 줍니다. 모든 진단에는 근거 수준이
붙고, 근거가 부족한 항목에는 *검증 필요* 표시가 붙습니다.

> **[v0.1.0 · 첫 공개 버전](https://github.com/homesweetlove/torchclinic/releases/tag/v0.1.0)**
>
> 개발 당시 이름은 *ModelDoctor*였습니다. 실험(EXP-000~EXP-017)은 NVIDIA GB10
> (통합 메모리) 한 대에서 세 차례에 걸쳐 실행했고, 2·3차는 코드를 고정한 뒤
> 사전등록하고 돌렸습니다. 지지되지 **않은** 가설을 포함한 전체 결과는
> [docs/technical_report.md](docs/technical_report.md)에 있습니다.
>
> 요약하면 다음과 같습니다.
>
> * 실제 모델 8종(ResNet-50, ConvNeXt-T, MobileNetV3, EfficientNet, Swin-T, ViT-B/16, Transformer, UNet)에 심은 문제 중 실행 시간을 10% 이상 잡아먹는 것의 90%를 찾았고, 무해한 197건은 하나도 잘못 잡지 않았으며, 찾은 것의 종류는 모두 맞혔습니다. FLOPs나 파라미터 수 순위로는 하나도 찾지 못했습니다.
> * 병목 종류(연산/메모리/복사/전송/오버헤드)는 물리적으로 애매하지 않은 합성 병목의 99%에서 맞았습니다.
> * 직접 시험 실행으로 확인한 추천은 150건 중 148건에서 효과가 있었습니다. 규칙만으로 낸 추천은 체크포인팅·데이터 이동에서는 정확했지만, 그래디언트 클리핑 추천은 너무 자주 나옵니다.
> * 알려진 약점: 고정 10% 기준 때문에 블록 수가 적은 모델에서 정상 블록을 병목으로 잡습니다. hook을 붙이면 PyTorch Transformer의 융합 경로가 꺼져 그 경로는 측정하지 못합니다. 활성화 hook은 1.9~6.4배 느려집니다.
>
> 다른 하드웨어에서는 검증하지 않았습니다.

![EXP-011 병목 탐지 방법별 비교](results/figures/exp011_mmbd_vs_baselines.png)

[실험 조건과 한계](docs/technical_report.md) · [결과 그림 모음](results/figures/)

## 측정 항목

| 영역 | 내용 |
|---|---|
| 구조 | 모듈별 파라미터(자체/전체, 학습 가능, 공유)와 FLOPs/MACs(연산자 센서스, `2 FLOPs = 1 MAC`)를 셉니다. 실행 순서, 데이터 흐름, 반복 블록도 보여 줍니다. 지원하지 않는 연산은 따로 표시합니다. |
| 시간 | 모듈별 forward(선택하면 backward) 시간을 **exclusive와 inclusive로 나눠** 측정합니다. 여러 반복에서 P50/P95/P99/CV를 구합니다. CUDA 이벤트는 반복당 한 번만 동기화하고, host(디스패치) 시간도 함께 기록합니다. |
| 메모리 | 파라미터, 그래디언트, 옵티마이저 상태, 저장된 활성값을 봅니다. 추론·학습 피크, 반복에 따른 증가, 배치 크기에 따른 변화도 측정합니다. 통합 메모리 장치(예: GB10)는 자동으로 감지해 표시합니다. 값마다 *measured / estimated / unavailable*을 구분합니다. |
| 활용도 | 죽은 유닛, 상수 유닛, 중복 유닛을 여러 배치의 통계로 판정합니다. 판정에는 rule of three를 씁니다. 이때 표본 수는 설계효과(design effect)로 보정한 유효 표본 수를 씁니다. 데이터가 부족하거나 서로 상관돼 있으면 *근거 부족*으로 판정합니다. |
| 학습 안정성 | 그래디언트 폭발·소실, NaN/Inf, 비정상적인 업데이트 비율, 손실 급등, 정체를 감지합니다. 고정 임계값과 적응형(robust baseline) 탐지를 **함께** 씁니다. |
| 진단 | 병목 위치를 부트스트랩 신뢰구간으로 찾습니다. 병목 유형(compute/memory/copy/transfer/overhead)은 *실측한* 장치 성능을 기준으로 판정합니다. |
| 권고 | 문제, 원인, 근거, 조치, 기대 효과, 위험, 근거 수준, 검증 필요 여부를 담습니다. 가중합 점수 없이 파레토 순서로 정렬합니다. AMP, channels_last, 배치×2 같은 what-if 시험은 모델의 깊은 복사본에서 실행합니다. |
| 보고서 | JSON, CSV, 그리고 자체 완결형 HTML 파일 하나(인라인 SVG, 네트워크 불필요)로 내보냅니다. |

자체 알고리즘 4종은 [docs/algorithms.md](docs/algorithms.md)에 정리돼 있습니다.

* MMBD: 다중 지표 병목 탐지
* CEA: 연산 효율 분석
* DCE: 진단 신뢰도 추정
* OPR: 최적화 우선순위

## 설치

```bash
git clone https://github.com/homesweetlove/torchclinic.git && cd torchclinic   # 먼저 저장소를 받습니다
python -m pip install -e ".[examples]"  # 아래 ResNet-18 예제와 CLI용 torchvision 포함
pip install -e ".[monitor]"      # psutil / NVML 자원 샘플링
pip install -e ".[dev]"          # 테스트, 린트, 빌드
```

Python 3.10 이상, PyTorch 2.2 이상이 필요합니다. CUDA는 없어도 되며, CPU에서는 host 타이머로 측정합니다.

직접 만든 모델만 분석한다면 `python -m pip install -e .`로 핵심 패키지만 설치해도 됩니다.

### GPU 환경에서 CUDA 검사

개발 의존성과 CUDA용 PyTorch가 설치된 환경에서 저장소 루트로 이동해 실행하세요. 전체 진단, LSTM 역전파, 장치 간 전송을 검사합니다. CUDA를 사용할 수 없으면 오류로 종료합니다.

```sh
python -m pytest -q -m cuda --require-cuda
```

## 사용 예

아래 명령으로 CPU에서 실행한 뒤 `reports/resnet18/report.html`을 브라우저로 여세요. [CI](https://github.com/homesweetlove/torchclinic/actions/workflows/ci.yml)의 `resnet18-cpu-example`에도 예시 보고서가 포함됩니다. 무작위 가중치와 입력을 사용하므로 실행 환경에 따라 측정값이 달라집니다.

```bash
python examples/quickstart.py --device cpu --out reports/resnet18
```

### Python에서 사용하기

```python
import torch, torchvision
from torchclinic import Doctor, AnalysisConfig

model = torchvision.models.resnet18()
x = torch.randn(8, 3, 224, 224)
doctor = Doctor(model, AnalysisConfig(mode="standard", iterations=50))
result = doctor.analyze(x, extra_batches=[torch.randn(8, 3, 224, 224) for _ in range(8)])
result.summary()
result.recommendations()
result.export_all("report")   # report.json / report.csv / report.html
```

분석이 끝나면 모델은 분석 전 상태로 그대로 돌아옵니다. 가중치, train/eval 모드,
`requires_grad`, `.grad`, hook이 모두 복원됩니다. 분석 단계는 서로 독립적이라
한 단계가 실패해도 나머지 보고서는 만들어집니다. 실패한 단계는
`result["errors"]`에 기록됩니다.

학습 중 모니터링은 다음과 같이 합니다.

```python
with doctor.monitor_training(loss):
    loss.backward()
    optimizer.step()
doctor.training_report().recommendations()
```

## CLI

```bash
torchclinic analyze --model torchvision:resnet18 --input-shape 8,3,224,224 --out reports/r18
torchclinic env
```

## 측정상의 한계

* 모듈 시간은 forward hook 경계에서 잽니다. 그래서 모듈 경계 밖에서 일어나는 연산은 부모 모듈의 exclusive 시간에 들어갑니다.
* 커스텀 CUDA 확장과 컴파일된 그래프는 FLOP 센서스가 안을 들여다볼 수 없습니다. 이런 연산은 `unsupported_ops`에 표시됩니다.
* hook 오버헤드는 직접 측정해 `result["hook_overhead"]`로 보고합니다(EXP-008).
* 추론 모드에서 forward hook을 붙이면 PyTorch가 `nn.TransformerEncoderLayer`의 융합 경로를 끕니다. 그래서 이런 모델은 융합되지 않은 경로를 측정하게 됩니다.
* 학습 모니터의 그래디언트 폭주 경고는 너무 쉽게 나옵니다(EXP-017). 짧게 시험해 보고 판단하세요.
* 통합 메모리 장치에서는 GPU 메모리와 시스템 메모리가 같은 풀을 씁니다. 그래서 전용 GPU 메모리 한도를 따로 주장하지 않습니다.
* 근거 수준은 **확률이 아닙니다**. 재표본추출을 했을 때 결과가 얼마나 안정적인지를 요약한 값입니다.
* 활용도가 낮다는 것만으로 "불필요"하다고 판정하지 않습니다. 가지치기 권고에는 항상 위험도와 *검증 필요* 표시가 붙습니다.

## 실험 재현

[REPRODUCIBILITY.md](REPRODUCIBILITY.md)와 [EXPERIMENTS.md](EXPERIMENTS.md)를 참고하세요.

본 실험은 모두 GNU Screen 세션 `pm` 안에서 실행합니다(`scripts/start_screen.sh`).
`screen -x pm`으로 접속하면 실행 중인 명령과 로그를 실시간으로 볼 수 있습니다.

### 원본 데이터
모든 실험(EXP-000~EXP-017)의 원본 측정값(42MB, CC BY 4.0)은
[v0.1.0 릴리스](https://github.com/homesweetlove/torchclinic/releases/tag/v0.1.0)에
`torchclinic-rawdata-20261215.tar.gz`로 첨부되어 있습니다. 압축을 저장소 최상위에서
`tar xzf torchclinic-rawdata-20261215.tar.gz --strip-components=1`로 푼 다음,
다음 명령으로 결과표를 다시 만들 수 있습니다.

```bash
python -m pip install -e ".[experiments]"
python -m experiments.analysis.make_results
python -m experiments.analysis.make_results_v2
python -m experiments.analysis.make_results_v3
```

원본 파일의 서버 경로와 계정명은
가려져 있으며, 자세한 내용은 압축 안의 `DATA_README.md`에 있습니다.

## 라이선스

MIT ([LICENSE](LICENSE))
