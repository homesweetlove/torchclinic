<p align="center">
  <a href="./README.md">English</a> |
  <a href="./README.ko.md">한국어</a> |
  <a href="./README.ja.md">日本語</a> |
  <a href="./README.zh-CN.md">简体中文</a> |
  <strong>Español</strong> |
  <a href="./README.de.md">Deutsch</a> |
  <a href="./README.fr.md">Français</a>
</p>

# TorchClinic

[Abrir el informe de CPU de ResNet-18](https://homesweetlove.github.io/torchclinic.html) · [Código de ejemplo](examples/quickstart.py)

TorchClinic ejecuta diagnósticos basados en mediciones sobre modelos de PyTorch.

Indica **dónde** se van el tiempo y la memoria, **por qué**, con qué certeza, y
**qué probar a continuación**. Cada hallazgo declara su nivel de evidencia, y todo
lo que no esté respaldado por evidencia suficiente se etiqueta como *needs verification*.

> **[v0.1.0 · Primera versión pública](https://github.com/homesweetlove/torchclinic/releases/tag/v0.1.0)**. Antes se desarrolló como *ModelDoctor*. Se ejecutaron tres
> rondas de experimentos (EXP-000 a EXP-017) en una NVIDIA GB10
> (memoria unificada); las rondas 2 y 3 se prerregistraron con el código congelado. Todos
> los resultados, incluidas las hipótesis que **no** se sostuvieron, están en
> [docs/technical_report.md](docs/technical_report.md). En resumen:
>
> * En ocho arquitecturas reales (ResNet-50, ConvNeXt-T, MobileNetV3, EfficientNet,
>   Swin-T, ViT-B/16, Transformer, UNet) el detector de cuellos de botella encontró el 90 % de
>   los problemas inyectados que costaban ≥ 10 % del tiempo de ejecución, no marcó ninguno de los 197
>   inocuos y tipificó correctamente todos los detectados. Los rankings por FLOPs o por parámetros
>   no encontraron ninguno.
> * El tipo de cuello de botella (compute / memory / copy / transfer / overhead) fue correcto
>   en el 99 % de los cuellos de botella sintéticos cuyo régimen es físicamente inequívoco.
> * Las recomendaciones respaldadas por las propias pruebas medidas de la herramienta fueron eficaces en
>   148/150 casos. El consejo basado solo en reglas es fiable para activation checkpointing y
>   el movimiento de datos, pero la regla de gradient-clipping se dispara con demasiada frecuencia.
> * Puntos débiles conocidos: un umbral fijo del 10 % marca en exceso bloques en redes pequeñas;
>   los hooks desactivan la ruta fusionada de Transformer de PyTorch, por lo que esa ruta no se perfila;
>   los hooks de activación cuestan 1.9–6.4x. Los resultados en otro hardware no están validados.

![Métodos de detección de cuellos de botella comparados en EXP-011](results/figures/exp011_mmbd_vs_baselines.png)

[Protocolo y limitaciones](docs/technical_report.md) · [Todas las figuras](results/figures/)

## Qué mide

| Área | Qué obtiene |
|---|---|
| Estructura | Parámetros (propios/totales, entrenables, compartidos), FLOPs y MACs por módulo (censo de operadores, `2 FLOPs = 1 MAC`), orden de ejecución, aristas de flujo de datos, bloques repetidos, operaciones no admitidas listadas de forma explícita |
| Tiempo | Tiempo de forward (y, de forma opcional, de backward) por módulo, **exclusive frente a inclusive**, P50/P95/P99/CV a lo largo de muchas iteraciones. Usa eventos CUDA con una sincronización por iteración, y también registra el tiempo de host (despacho) |
| Memoria | Parámetros, gradientes, estado del optimizador, activaciones guardadas, picos de inferencia y de entrenamiento, crecimiento a lo largo de las iteraciones, escalado según el tamaño de lote. Los dispositivos de memoria unificada (p. ej. GB10) se detectan y se etiquetan. Cada valor se marca como *measured*, *estimated* o *unavailable* |
| Utilización | Neuronas/canales muertos, constantes y redundantes, decididos de forma estadística a lo largo de muchos lotes. Usa la regla de tres sobre un tamaño de muestra efectivo corregido por el efecto de diseño, y devuelve *insufficient evidence* cuando los datos son demasiado pocos o están correlacionados |
| Estabilidad del entrenamiento | Gradientes explosivos/desvanecientes, NaN/Inf, ratios de actualización anómalos, picos de pérdida, estancamiento. Umbrales fijos **y** una línea base robusta adaptativa |
| Diagnóstico | Ubicación del cuello de botella con IC bootstrap, y tipo de cuello de botella (compute / memory / copy / transfer / overhead) frente a picos *medidos* del dispositivo |
| Recomendaciones | Problema, causa, evidencia, acción, efecto esperado, riesgo, nivel de evidencia y marca de verificación. Ordenadas por frente de Pareto, sin puntuación ponderada. Las pruebas what-if (AMP, channels_last, batch×2) se ejecutan sobre una copia profunda |
| Informes | JSON, CSV y un único archivo HTML autocontenido (SVG en línea, sin acceso a la red) |

Los cuatro algoritmos de análisis están documentados en
[docs/algorithms.md](docs/algorithms.md):

* Multi-Metric Bottleneck Detection (MMBD)
* Compute Efficiency Analysis (CEA)
* Diagnostic Confidence Estimation (DCE)
* Optimization Priority Ranking (OPR)

## Instalación

```bash
git clone https://github.com/homesweetlove/torchclinic.git && cd torchclinic   # clone first
python -m pip install -e ".[examples]"  # includes torchvision for the ResNet-18 example and CLI
pip install -e ".[monitor]"      # + psutil / NVML resource sampling
pip install -e ".[dev]"          # + tests, lint, build
```

Requisitos: Python ≥ 3.10 y PyTorch ≥ 2.2. CUDA es opcional; en CPU
se usan temporizadores de host.

Para modelos que no usan torchvision, la instalación mínima es `python -m pip install -e .`.

### Verificar CUDA en un host con GPU

Con las dependencias de desarrollo y PyTorch con CUDA instalados, ejecute lo siguiente desde la raíz del repositorio. Esto comprueba el diagnóstico de extremo a extremo, las etapas backward de LSTM y las transferencias entre dispositivos. El comando informa un error cuando CUDA no está disponible.

```sh
python -m pytest -q -m cuda --require-cuda
```

## Inicio rápido

Ejecute el ejemplo de CPU y abra `reports/resnet18/report.html` en un navegador. El artefacto `resnet18-cpu-example` de [CI](https://github.com/homesweetlove/torchclinic/actions/workflows/ci.yml) contiene los mismos formatos de informe. Este ejemplo usa pesos y entradas aleatorios. Los tiempos dependen del host.

```bash
python examples/quickstart.py --device cpu --out reports/resnet18
```

### API de Python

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

`analyze` deja el modelo exactamente como lo encontró: pesos, modo train/eval,
`requires_grad`, `.grad` y hooks se restauran todos. Cada etapa de análisis está
aislada, de modo que si una etapa falla se registra en `result["errors"]` y el
resto del informe se sigue produciendo.

Monitorización del entrenamiento:

```python
with doctor.monitor_training(loss):
    loss.backward()
    optimizer.step()
...
doctor.training_report().recommendations()
```

Conjuntos de datos:

```python
result = doctor.analyze_dataset(dataloader, max_batches=50)
```

## CLI

```bash
torchclinic analyze --model torchvision:resnet18 --input-shape 8,3,224,224 --out reports/r18
torchclinic analyze --model mypkg.models:build --weights w.pt --input-shape 4,128 --input-dtype long --mode detailed
torchclinic env
```

`--weights` se carga con `torch.load(..., weights_only=True)`.

## Notas de medición y límites

* Los tiempos de módulo proceden de hooks de forward. El trabajo realizado fuera de los límites del módulo se atribuye al tiempo *exclusive* del padre. Las extensiones CUDA personalizadas y los grafos compilados son opacos para el censo de FLOP y se listan en `unsupported_ops`.
* La sobrecarga de los hooks se mide y se informa (`result["hook_overhead"]`); véase EXP-008.
* Adjuntar hooks de forward desactiva la ruta rápida fusionada de PyTorch de `nn.TransformerEncoderLayer` en modo eval, por lo que en esos modelos la ruta perfilada es la no fusionada.
* El consejo sobre explosión de gradientes del monitor de entrenamiento es conservador hasta el punto de dispararse en exceso (EXP-017); trátelo como una pista y confírmelo con una prueba breve.
* En dispositivos de memoria unificada, la "GPU memory" y la memoria de host comparten un mismo pool. TorchClinic informa estadísticas del asignador y etiqueta el modelo de memoria, y no afirma un presupuesto de memoria dedicada aparte.
* Los niveles de evidencia **no son probabilidades**. Resumen la estabilidad de un hallazgo bajo remuestreo (DCE).
* Una utilización baja nunca se informa por sí sola como "innecesaria". Las recomendaciones de poda llevan riesgo y marcas de *needs verification*.

## Reproducir los experimentos

Véanse [REPRODUCIBILITY.md](REPRODUCIBILITY.md) y [EXPERIMENTS.md](EXPERIMENTS.md).
Todos los experimentos principales se ejecutan dentro de la sesión GNU Screen `pm`
(`scripts/start_screen.sh`). Cada ejecución guarda su propia instantánea de código, comando,
configuración, entorno, datos en bruto, traza de recursos y registros de terminal.

### Datos en bruto
Las mediciones en bruto de todos los experimentos (EXP-000 a EXP-017, 42 MB, CC BY 4.0) están adjuntas a la
[versión v0.1.0](https://github.com/homesweetlove/torchclinic/releases/tag/v0.1.0) como
`torchclinic-rawdata-20261215.tar.gz`. Para reconstruir todas las tablas a partir de ellas:
```bash
python -m pip install -e ".[experiments]"
tar xzf torchclinic-rawdata-20261215.tar.gz --strip-components=1
python -m experiments.analysis.make_results
python -m experiments.analysis.make_results_v2
python -m experiments.analysis.make_results_v3
```
Las rutas de máquina y los nombres de cuenta en los archivos en bruto se redactaron; véase `DATA_README.md` dentro del archivo.

## Herramientas relacionadas

Véase [docs/related_work.md](docs/related_work.md) para una comparación con PyTorch
Profiler, torchinfo, THOP, fvcore, el perfilador de FLOPs de DeepSpeed, ptflops,
Torch-Pruning, TensorBoard y Nsight.

## Licencia

MIT. Véase [LICENSE](LICENSE).
