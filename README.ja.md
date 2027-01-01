<p align="center">
  <a href="./README.md">English</a> |
  <a href="./README.ko.md">한국어</a> |
  <strong>日本語</strong> |
  <a href="./README.zh-CN.md">简体中文</a> |
  <a href="./README.es.md">Español</a> |
  <a href="./README.de.md">Deutsch</a> |
  <a href="./README.fr.md">Français</a>
</p>

# TorchClinic

[ResNet-18 CPU レポートを開く](https://homesweetlove.github.io/torchclinic.html) · [サンプルソース](examples/quickstart.py)

TorchClinic は PyTorch モデルに対して測定に基づく診断を行います。

時間とメモリが **どこ** に使われているか、**なぜ** そうなのか、その判断をどれだけ信頼できるか、
**次に何を試すべきか** を示します。すべての所見には根拠レベルが付き、十分な根拠が
ない項目には *needs verification* と表示されます。

> **[v0.1.0 · 初の公開リリース](https://github.com/homesweetlove/torchclinic/releases/tag/v0.1.0)**。以前は *ModelDoctor* として開発していました。実験は
> 3 ラウンド（EXP-000 から EXP-017）を 1 台の NVIDIA GB10
> （ユニファイドメモリ）で実施し、第 2・第 3 ラウンドはコードを固定したうえで事前登録しました。支持され**なかった**仮説を含む
> すべての結果は
> [docs/technical_report.md](docs/technical_report.md) にあります。要約すると次のとおりです。
>
> * 実在する 8 つのアーキテクチャ（ResNet-50、ConvNeXt-T、MobileNetV3、EfficientNet、
>   Swin-T、ViT-B/16、Transformer、UNet）で、ボトルネック検出器は実行時間の ≥ 10 % を
>   占める注入問題の 90 % を見つけ、無害な 197 件は一件もフラグせず、検出した項目の
>   種類はすべて正しく判定しました。FLOPs やパラメータ数の順位では
>   一件も見つかりませんでした。
> * ボトルネック種別（compute / memory / copy / transfer / overhead）は、物理的に
>   曖昧でない合成ボトルネックの 99 % で正しく判定されました。
> * ツール自身の測定試験に基づく推奨は 148/150 件で効果がありました。ルールのみの
>   助言は activation checkpointing とデータ移動では信頼できますが、
>   gradient-clipping ルールはあまりにも頻繁に発火します。
> * 既知の弱点: 固定の 10 % 閾値は小さなネットワークでブロックを過剰にフラグします。
>   hook を付けると PyTorch の融合 Transformer 経路が無効になるため、その経路は
>   プロファイルされません。activation hook のコストは 1.9–6.4x です。他のハードウェアでの
>   結果は検証していません。

![EXP-011 で比較したボトルネック検出手法](results/figures/exp011_mmbd_vs_baselines.png)

[プロトコルと制限](docs/technical_report.md) · [すべての図](results/figures/)

## 測定項目

| 領域 | 得られる内容 |
|---|---|
| 構造 | モジュールごとのパラメータ（自身/合計、学習可能、共有）、FLOPs と MACs（演算子センサス、`2 FLOPs = 1 MAC`）、実行順序、データフロー辺、繰り返しブロック、未対応演算の明示的な一覧 |
| 時間 | モジュールごとの forward（任意で backward）時間、**exclusive と inclusive**、多数回の反復にわたる P50/P95/P99/CV。反復ごとに 1 回同期する CUDA イベントを使い、host（ディスパッチ）時間も記録します |
| メモリ | パラメータ、勾配、オプティマイザ状態、保存された活性化、推論と学習のピーク、反復に伴う増加、バッチサイズのスケーリング。ユニファイドメモリ装置（例: GB10）は検出して表示します。各値は *measured*、*estimated*、または *unavailable* とタグ付けされます |
| 利用率 | 死んだ、定数の、冗長なニューロン/チャネルを、多数バッチにわたる統計で判定します。設計効果で補正した有効標本サイズに rule of three を用い、データが少なすぎるか相関している場合は *insufficient evidence* を返します |
| 学習の安定性 | 勾配の爆発/消失、NaN/Inf、異常な更新比、損失の急上昇、停滞。固定閾値 **および** 適応的な robust baseline |
| 診断 | ブートストラップ信頼区間付きのボトルネック位置、および *測定した* 装置ピークに対するボトルネック種別（compute / memory / copy / transfer / overhead） |
| 推奨 | 問題、原因、根拠、対処、期待効果、リスク、根拠レベル、検証フラグ。重み付きスコアなしでパレート前線順に並べます。what-if 試験（AMP、channels_last、batch×2）は深いコピー上で実行します |
| レポート | JSON、CSV、および自己完結した HTML ファイル 1 つ（インライン SVG、ネットワークアクセスなし） |

4 つの解析アルゴリズムは
[docs/algorithms.md](docs/algorithms.md) に記載されています。

* Multi-Metric Bottleneck Detection (MMBD)
* Compute Efficiency Analysis (CEA)
* Diagnostic Confidence Estimation (DCE)
* Optimization Priority Ranking (OPR)

## インストール

```bash
git clone https://github.com/homesweetlove/torchclinic.git && cd torchclinic   # clone first
python -m pip install -e ".[examples]"  # includes torchvision for the ResNet-18 example and CLI
pip install -e ".[monitor]"      # + psutil / NVML resource sampling
pip install -e ".[dev]"          # + tests, lint, build
```

要件: Python ≥ 3.10 および PyTorch ≥ 2.2。CUDA は任意です。CPU では
host タイマーを使います。

torchvision を使わないモデルでは、最小インストールは `python -m pip install -e .` です。

### GPU ホストで CUDA を確認する

開発依存関係と CUDA 対応の PyTorch を入れた状態で、リポジトリのルートから次を実行します。エンドツーエンドの診断、LSTM の backward 段階、デバイス間転送を検査します。CUDA が使えない場合、このコマンドはエラーを報告します。

```sh
python -m pytest -q -m cuda --require-cuda
```

## クイックスタート

CPU の例を実行し、ブラウザで `reports/resnet18/report.html` を開いてください。[CI](https://github.com/homesweetlove/torchclinic/actions/workflows/ci.yml) の `resnet18-cpu-example` アーティファクトにも同じレポート形式が含まれます。この例はランダムな重みと入力を使います。計測時間はホストに依存します。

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

`analyze` はモデルを見つけたときの状態のまま残します。重み、train/eval モード、
`requires_grad`、`.grad`、hook はすべて復元されます。各解析段階は
独立しているため、ある段階が失敗しても `result["errors"]` に記録され、
残りのレポートは生成されます。

学習のモニタリング:

```python
with doctor.monitor_training(loss):
    loss.backward()
    optimizer.step()
...
doctor.training_report().recommendations()
```

データセット:

```python
result = doctor.analyze_dataset(dataloader, max_batches=50)
```

## CLI

```bash
torchclinic analyze --model torchvision:resnet18 --input-shape 8,3,224,224 --out reports/r18
torchclinic analyze --model mypkg.models:build --weights w.pt --input-shape 4,128 --input-dtype long --mode detailed
torchclinic env
```

`--weights` は `torch.load(..., weights_only=True)` で読み込まれます。

## 測定上の注意と制限

* モジュール時間は forward hook から得ます。モジュール境界の外で行われた処理は親の *exclusive* 時間に帰属します。カスタム CUDA 拡張とコンパイル済みグラフは FLOP センサスから内部が見えず、`unsupported_ops` に列挙されます。
* hook のオーバーヘッドは測定して報告します（`result["hook_overhead"]`）。EXP-008 を参照してください。
* forward hook を付けると、eval モードで `nn.TransformerEncoderLayer` の PyTorch 融合高速経路が無効になるため、そうしたモデルでは融合されていない経路がプロファイルされます。
* 学習モニタの勾配爆発に関する助言は、過剰に発火するほど保守的です（EXP-017）。ヒントとして扱い、短い試験で確認してください。
* ユニファイドメモリ装置では、「GPU memory」と host メモリが 1 つのプールを共有します。TorchClinic はアロケータ統計を報告し、メモリモデルを表示します。別個の専用メモリ予算は主張しません。
* 根拠レベルは **確率ではありません**。再標本化のもとで所見がどれだけ安定しているかを要約します（DCE）。
* 利用率が低いことだけを理由に「不要」とは報告しません。枝刈りの推奨にはリスクと *needs verification* フラグが付きます。

## 実験の再現

[REPRODUCIBILITY.md](REPRODUCIBILITY.md) と [EXPERIMENTS.md](EXPERIMENTS.md) を参照してください。
主要な実験はすべて GNU Screen セッション `pm`
（`scripts/start_screen.sh`）の中で実行します。各実行は独自のコードスナップショット、コマンド、
設定、環境、生データ、リソース追跡、端末ログを保存します。

### 生データ
すべての実験（EXP-000 から EXP-017、42 MB、CC BY 4.0）の生の測定値は、
[v0.1.0 リリース](https://github.com/homesweetlove/torchclinic/releases/tag/v0.1.0) に
`torchclinic-rawdata-20261215.tar.gz` として添付されています。これらからすべての表を再構築するには:
```bash
python -m pip install -e ".[experiments]"
tar xzf torchclinic-rawdata-20261215.tar.gz --strip-components=1
python -m experiments.analysis.make_results
python -m experiments.analysis.make_results_v2
python -m experiments.analysis.make_results_v3
```
生ファイル内のマシンパスとアカウント名は伏せてあります。詳細はアーカイブ内の `DATA_README.md` を参照してください。

## 関連ツール

PyTorch Profiler、torchinfo、THOP、fvcore、DeepSpeed FLOPs profiler、ptflops、
Torch-Pruning、TensorBoard、Nsight との比較は [docs/related_work.md](docs/related_work.md) を
参照してください。

## ライセンス

MIT。[LICENSE](LICENSE) を参照してください。
