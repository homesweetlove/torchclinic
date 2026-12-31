<p align="center">
  <a href="./README.md">English</a> |
  <strong>한국어</strong> |
  <a href="./README.ja.md">日本語</a> |
  <a href="./README.zh-CN.md">简体中文</a> |
  <a href="./README.es.md">Español</a> |
  <a href="./README.de.md">Deutsch</a> |
  <a href="./README.fr.md">Français</a>
</p>

# TorchClinic

[ResNet-18 CPU 보고서 열기](https://homesweetlove.github.io/torchclinic.html) · [예제 소스](examples/quickstart.py)

TorchClinic는 PyTorch 모델에 대해 측정 기반 진단을 수행합니다.

시간과 메모리가 **어디에** 쓰이는지, **왜** 그런지, 그 판단을 얼마나 믿을 수 있는지,
**다음에 무엇을 해 볼지** 알려 줍니다. 모든 진단에는 근거 수준이 붙고, 근거가
충분하지 않은 항목에는 *needs verification* 표시가 붙습니다.

> **[v0.1.0 · 첫 공개 버전](https://github.com/homesweetlove/torchclinic/releases/tag/v0.1.0)**. 이전에는 *ModelDoctor*라는 이름으로 개발했습니다. 실험
> 세 차례(EXP-000~EXP-017)는 NVIDIA GB10(통합 메모리) 한 대에서 실행했고, 2·3차는
> 코드를 고정한 뒤 사전등록했습니다. 지지되지 **않은** 가설을 포함한 전체 결과는
> [docs/technical_report.md](docs/technical_report.md)에 있습니다. 요약하면 다음과 같습니다.
>
> * 실제 아키텍처 8종(ResNet-50, ConvNeXt-T, MobileNetV3, EfficientNet,
>   Swin-T, ViT-B/16, Transformer, UNet)에서 병목 탐지기는 실행 시간의 ≥ 10 %를
>   차지하는 주입 문제의 90 %를 찾았고, 무해한 197건은 하나도 표시하지 않았으며,
>   탐지한 항목의 종류는 모두 맞혔습니다. FLOPs나 파라미터 수 순위로는
>   하나도 찾지 못했습니다.
> * 병목 유형(compute / memory / copy / transfer / overhead)은 물리적으로
>   애매하지 않은 합성 병목의 99 %에서 맞았습니다.
> * 도구가 직접 측정한 시험에 근거한 추천은 148/150건에서 효과가 있었습니다.
>   규칙만으로 낸 조언은 activation checkpointing과 데이터 이동에서는 신뢰할 수
>   있지만, gradient-clipping 규칙은 너무 자주 발동합니다.
> * 알려진 약점: 고정 10 % 기준 때문에 작은 네트워크에서 블록을 과도하게
>   표시합니다. hook을 붙이면 PyTorch의 융합 Transformer 경로가 꺼지므로 그
>   경로는 프로파일링되지 않습니다. activation hook은 1.9–6.4x의 비용이
>   듭니다. 다른 하드웨어에서의 결과는 검증하지 않았습니다.

![EXP-011에서 비교한 병목 탐지 방법](results/figures/exp011_mmbd_vs_baselines.png)

[실험 조건과 한계](docs/technical_report.md) · [모든 그림](results/figures/)

## 측정 항목

| 영역 | 제공 내용 |
|---|---|
| 구조 | 모듈별 파라미터(자체/전체, 학습 가능, 공유), FLOPs와 MACs(연산자 센서스, `2 FLOPs = 1 MAC`), 실행 순서, 데이터 흐름 간선, 반복 블록, 지원하지 않는 연산의 명시적 목록 |
| 시간 | 모듈별 forward(선택하면 backward) 시간, **exclusive와 inclusive**, 여러 반복에 걸친 P50/P95/P99/CV. 반복당 한 번 동기화하는 CUDA 이벤트를 사용하고, host(디스패치) 시간도 기록합니다 |
| 메모리 | 파라미터, 그래디언트, 옵티마이저 상태, 저장된 활성값, 추론·학습 피크, 반복에 따른 증가, 배치 크기 스케일링. 통합 메모리 장치(예: GB10)는 감지해 표시합니다. 각 값은 *measured*, *estimated* 또는 *unavailable*로 표시됩니다 |
| 활용도 | 죽은 뉴런/채널, 상수 뉴런/채널, 중복 뉴런/채널을 여러 배치에 걸친 통계로 판정합니다. 설계효과로 보정한 유효 표본 수에 rule of three를 적용하고, 데이터가 너무 적거나 상관돼 있으면 *insufficient evidence*를 반환합니다 |
| 학습 안정성 | 그래디언트 폭발/소실, NaN/Inf, 비정상적인 업데이트 비율, 손실 급등, 정체. 고정 임계값 **그리고** 적응형 robust baseline |
| 진단 | 부트스트랩 신뢰구간이 있는 병목 위치, 그리고 *실측한* 장치 피크를 기준으로 한 병목 유형(compute / memory / copy / transfer / overhead) |
| 권고 | 문제, 원인, 근거, 조치, 기대 효과, 위험, 근거 수준, 검증 필요 여부. 가중합 점수 없이 파레토 순서로 정렬합니다. what-if 시험(AMP, channels_last, batch×2)은 깊은 복사본에서 실행합니다 |
| 보고서 | JSON, CSV, 그리고 자체 완결형 HTML 파일 하나(인라인 SVG, 네트워크 접근 없음) |

네 가지 분석 알고리즘은
[docs/algorithms.md](docs/algorithms.md)에 정리돼 있습니다.

* Multi-Metric Bottleneck Detection (MMBD)
* Compute Efficiency Analysis (CEA)
* Diagnostic Confidence Estimation (DCE)
* Optimization Priority Ranking (OPR)

## 설치

```bash
git clone https://github.com/homesweetlove/torchclinic.git && cd torchclinic   # clone first
python -m pip install -e ".[examples]"  # includes torchvision for the ResNet-18 example and CLI
pip install -e ".[monitor]"      # + psutil / NVML resource sampling
pip install -e ".[dev]"          # + tests, lint, build
```

요구 사항: Python ≥ 3.10, PyTorch ≥ 2.2. CUDA는 선택 사항이며, CPU에서는
host 타이머를 사용합니다.

torchvision을 쓰지 않는 모델이라면 최소 설치는 `python -m pip install -e .`입니다.

### GPU 호스트에서 CUDA 확인

개발 의존성과 CUDA를 지원하는 PyTorch가 설치된 상태에서 저장소 루트에서 다음을 실행하세요. 이 명령은 전체 진단, LSTM backward 단계, 장치 간 전송을 검사합니다. CUDA를 사용할 수 없으면 오류를 보고합니다.

```sh
python -m pytest -q -m cuda --require-cuda
```

## 빠른 시작

CPU 예제를 실행한 뒤 브라우저에서 `reports/resnet18/report.html`을 여세요. [CI](https://github.com/homesweetlove/torchclinic/actions/workflows/ci.yml)의 `resnet18-cpu-example` 아티팩트에도 같은 보고서 형식이 들어 있습니다. 이 예제는 무작위 가중치와 입력을 사용합니다. 측정 시간은 호스트에 따라 달라집니다.

```bash
python examples/quickstart.py --device cpu --out reports/resnet18
```

### Python API

```python
import torch, torchvision
from torchclinic import Doctor, AnalysisConfig

model = torchvision.models.resnet18()
x = torch.randn(8, 3, 224, 224)

doctor = Doctor(model, AnalysisConfig(mode="standard", iterations=50))
result = doctor.analyze(x, extra_batches=[torch.randn(8, 3, 224, 224) for _ in range(8)])

result.summary()            # console summary
result.recommendations()    # prioritised, evidence-annotated
result.export_all("report") # report.json / report.csv / report.html
```

`analyze`는 모델을 찾은 그대로 남겨 둡니다. 가중치, train/eval 모드,
`requires_grad`, `.grad`, hook이 모두 복원됩니다. 각 분석 단계는
서로 독립적이라, 한 단계가 실패하면 `result["errors"]`에 기록되고
나머지 보고서는 그대로 만들어집니다.

학습 모니터링:

```python
with doctor.monitor_training(loss):
    loss.backward()
    optimizer.step()
...
doctor.training_report().recommendations()
```

데이터셋:

```python
result = doctor.analyze_dataset(dataloader, max_batches=50)
```

## CLI

```bash
torchclinic analyze --model torchvision:resnet18 --input-shape 8,3,224,224 --out reports/r18
torchclinic analyze --model mypkg.models:build --weights w.pt --input-shape 4,128 --input-dtype long --mode detailed
torchclinic env
```

`--weights`는 `torch.load(..., weights_only=True)`로 로드됩니다.

## 측정 참고 사항과 한계

* 모듈 시간은 forward hook에서 옵니다. 모듈 경계 밖에서 수행된 작업은 부모의 *exclusive* 시간에 귀속됩니다. 커스텀 CUDA 확장과 컴파일된 그래프는 FLOP 센서스에서 내부를 볼 수 없으며 `unsupported_ops`에 나열됩니다.
* hook 오버헤드는 측정해 보고합니다(`result["hook_overhead"]`). EXP-008을 참고하세요.
* forward hook을 붙이면 eval 모드에서 `nn.TransformerEncoderLayer`의 PyTorch 융합 빠른 경로가 꺼지므로, 그런 모델에서는 융합되지 않은 경로가 프로파일링됩니다.
* 학습 모니터의 그래디언트 폭발 조언은 과도하게 발동할 정도로 보수적입니다(EXP-017). 힌트로 보고 짧은 시험으로 확인하세요.
* 통합 메모리 장치에서는 "GPU memory"와 host 메모리가 하나의 풀을 공유합니다. TorchClinic는 할당자 통계를 보고하고 메모리 모델을 표시하며, 별도의 전용 메모리 예산을 주장하지 않습니다.
* 근거 수준은 **확률이 아닙니다**. 재표본추출에서 진단이 얼마나 안정적인지를 요약합니다(DCE).
* 활용도가 낮다는 것만으로 "불필요"하다고 보고하지 않습니다. 가지치기 권고에는 위험과 *needs verification* 표시가 붙습니다.

## 실험 재현

[REPRODUCIBILITY.md](REPRODUCIBILITY.md)와 [EXPERIMENTS.md](EXPERIMENTS.md)를 참고하세요.
주요 실험은 모두 GNU Screen 세션 `pm`
(`scripts/start_screen.sh`) 안에서 실행합니다. 각 실행은 자체 코드 스냅샷, 명령,
설정, 환경, 원본 데이터, 자원 추적, 터미널 로그를 저장합니다.

### 원본 데이터
모든 실험(EXP-000~EXP-017, 42 MB, CC BY 4.0)의 원본 측정값은
[v0.1.0 릴리스](https://github.com/homesweetlove/torchclinic/releases/tag/v0.1.0)에
`torchclinic-rawdata-20261215.tar.gz`로 첨부되어 있습니다. 이로부터 모든 표를 다시 만들려면:
```bash
python -m pip install -e ".[experiments]"
tar xzf torchclinic-rawdata-20261215.tar.gz --strip-components=1
python -m experiments.analysis.make_results
python -m experiments.analysis.make_results_v2
python -m experiments.analysis.make_results_v3
```
원본 파일의 머신 경로와 계정명은 가려져 있습니다. 자세한 내용은 압축 안의 `DATA_README.md`를 참고하세요.

## 관련 도구

PyTorch Profiler, torchinfo, THOP, fvcore, DeepSpeed FLOPs profiler, ptflops,
Torch-Pruning, TensorBoard, Nsight와의 비교는 [docs/related_work.md](docs/related_work.md)를
참고하세요.

## 라이선스

MIT. [LICENSE](LICENSE)를 참고하세요.
