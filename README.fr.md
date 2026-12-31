<p align="center">
  <a href="./README.md">English</a> |
  <a href="./README.ko.md">한국어</a> |
  <a href="./README.ja.md">日本語</a> |
  <a href="./README.zh-CN.md">简体中文</a> |
  <a href="./README.es.md">Español</a> |
  <a href="./README.de.md">Deutsch</a> |
  <strong>Français</strong>
</p>

# TorchClinic

[Ouvrir le rapport CPU ResNet-18](https://homesweetlove.github.io/torchclinic.html) · [Code d’exemple](examples/quickstart.py)

TorchClinic exécute des diagnostics fondés sur des mesures pour les modèles PyTorch.

Il indique **où** vont le temps et la mémoire, **pourquoi**, avec quel degré de certitude, et
**quoi essayer ensuite**. Chaque constat indique son niveau de preuve, et tout ce qui
n’est pas étayé par suffisamment de preuves est marqué *needs verification*.

> **[v0.1.0 · Première publication publique](https://github.com/homesweetlove/torchclinic/releases/tag/v0.1.0)**. Développé auparavant sous le nom *ModelDoctor*. Trois
> séries d’expériences (EXP-000 à EXP-017) ont été exécutées sur une NVIDIA GB10
> (mémoire unifiée) ; les séries 2 et 3 ont été préenregistrées avec le code figé. Tous
> les résultats, y compris les hypothèses qui n’ont **pas** été étayées, figurent dans
> [docs/technical_report.md](docs/technical_report.md). En bref :
>
> * Sur huit architectures réelles (ResNet-50, ConvNeXt-T, MobileNetV3, EfficientNet,
>   Swin-T, ViT-B/16, Transformer, UNet), le détecteur de goulots a trouvé 90 % des
>   problèmes injectés qui coûtaient ≥ 10 % du temps d’exécution, n’a signalé aucun des 197
>   cas inoffensifs, et a correctement typé chacun de ceux détectés. Les classements par FLOPs ou par paramètres
>   n’en ont trouvé aucun.
> * Le type de goulot (compute / memory / copy / transfer / overhead) était correct
>   pour 99 % des goulots synthétiques dont le régime est physiquement non ambigu.
> * Les recommandations étayées par les essais mesurés de l’outil lui-même étaient efficaces dans
>   148/150 cas. Les conseils fondés uniquement sur des règles sont fiables pour activation checkpointing et
>   le déplacement de données, mais la règle de gradient clipping se déclenche beaucoup trop souvent.
> * Points faibles connus : un seuil fixe de 10 % signale trop de blocs dans les petits réseaux ;
>   les hooks désactivent le chemin Transformer fusionné de PyTorch, de sorte que ce chemin n’est pas profilé ;
>   les hooks d’activation coûtent 1.9–6.4x. Les résultats sur d’autre matériel ne sont pas validés.

![Méthodes de détection de goulots comparées dans EXP-011](results/figures/exp011_mmbd_vs_baselines.png)

[Protocole et limites](docs/technical_report.md) · [Toutes les figures](results/figures/)

## Ce qui est mesuré

| Domaine | Ce que vous obtenez |
|---|---|
| Structure | Paramètres (propres/totaux, entraînables, partagés), FLOPs et MACs par module (recensement des opérateurs, `2 FLOPs = 1 MAC`), ordre d’exécution, arêtes de flux de données, blocs répétés, opérations non prises en charge listées explicitement |
| Temps | Temps forward (et éventuellement backward) par module, **exclusive contre inclusive**, P50/P95/P99/CV sur de nombreuses itérations. Utilise des événements CUDA avec une synchronisation par itération, et enregistre aussi le temps hôte (dispatch) |
| Mémoire | Paramètres, gradients, état de l’optimiseur, activations sauvegardées, pics d’inférence et d’entraînement, croissance au fil des itérations, mise à l’échelle selon la taille de lot. Les périphériques à mémoire unifiée (p. ex. GB10) sont détectés et étiquetés. Chaque valeur est marquée *measured*, *estimated* ou *unavailable* |
| Utilisation | Neurones/canaux morts, constants et redondants, décidés statistiquement sur de nombreux lots. Utilise la règle de trois sur une taille d’échantillon effective corrigée de l’effet de plan, et renvoie *insufficient evidence* lorsque les données sont trop peu nombreuses ou corrélées |
| Stabilité de l’entraînement | Gradients explosifs/évanescents, NaN/Inf, ratios de mise à jour anormaux, pics de perte, stagnation. Seuils fixes **et** une ligne de base robuste adaptative |
| Diagnostic | Localisation du goulot avec IC bootstrap, et type de goulot (compute / memory / copy / transfer / overhead) par rapport aux pics *mesurés* du périphérique |
| Recommandations | Problème, cause, preuve, action, effet attendu, risque, niveau de preuve et indicateur de vérification. Ordonnées par front de Pareto, sans score pondéré. Les essais what-if (AMP, channels_last, batch×2) s’exécutent sur une copie profonde |
| Rapports | JSON, CSV, et un unique fichier HTML autonome (SVG en ligne, sans accès réseau) |

Les quatre algorithmes d’analyse sont documentés dans
[docs/algorithms.md](docs/algorithms.md) :

* Multi-Metric Bottleneck Detection (MMBD)
* Compute Efficiency Analysis (CEA)
* Diagnostic Confidence Estimation (DCE)
* Optimization Priority Ranking (OPR)

## Installation

```bash
git clone https://github.com/homesweetlove/torchclinic.git && cd torchclinic   # clone first
python -m pip install -e ".[examples]"  # includes torchvision for the ResNet-18 example and CLI
pip install -e ".[monitor]"      # + psutil / NVML resource sampling
pip install -e ".[dev]"          # + tests, lint, build
```

Prérequis : Python ≥ 3.10 et PyTorch ≥ 2.2. CUDA est facultatif ; sur CPU,
des minuteurs hôte sont utilisés.

Pour les modèles qui n’utilisent pas torchvision, l’installation minimale est `python -m pip install -e .`.

### Vérifier CUDA sur un hôte GPU

Avec les dépendances de développement et PyTorch compatible CUDA installés, exécutez ce qui suit depuis la racine du dépôt. Cela vérifie le diagnostic de bout en bout, les étapes backward de LSTM et les transferts entre périphériques. La commande signale une erreur lorsque CUDA n’est pas disponible.

```sh
python -m pytest -q -m cuda --require-cuda
```

## Démarrage rapide

Exécutez l’exemple CPU et ouvrez `reports/resnet18/report.html` dans un navigateur. L’artefact `resnet18-cpu-example` de [CI](https://github.com/homesweetlove/torchclinic/actions/workflows/ci.yml) contient les mêmes formats de rapport. Cet exemple utilise des poids et des entrées aléatoires. Les temps dépendent de l’hôte.

```bash
python examples/quickstart.py --device cpu --out reports/resnet18
```

### API Python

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

`analyze` laisse le modèle exactement tel qu’il l’a trouvé : poids, mode train/eval,
`requires_grad`, `.grad` et hooks sont tous restaurés. Chaque étape d’analyse est
isolée, de sorte que si une étape échoue, elle est enregistrée dans `result["errors"]` et le
reste du rapport est tout de même produit.

Surveillance de l’entraînement :

```python
with doctor.monitor_training(loss):
    loss.backward()
    optimizer.step()
...
doctor.training_report().recommendations()
```

Jeux de données :

```python
result = doctor.analyze_dataset(dataloader, max_batches=50)
```

## CLI

```bash
torchclinic analyze --model torchvision:resnet18 --input-shape 8,3,224,224 --out reports/r18
torchclinic analyze --model mypkg.models:build --weights w.pt --input-shape 4,128 --input-dtype long --mode detailed
torchclinic env
```

`--weights` est chargé avec `torch.load(..., weights_only=True)`.

## Notes de mesure et limites

* Les temps de module proviennent des hooks forward. Le travail effectué hors des limites de module est attribué au temps *exclusive* du parent. Les extensions CUDA personnalisées et les graphes compilés sont opaques pour le recensement FLOP et sont listés sous `unsupported_ops`.
* Le surcoût des hooks est mesuré et rapporté (`result["hook_overhead"]`) ; voir EXP-008.
* L’ajout de hooks forward désactive le chemin rapide fusionné de PyTorch de `nn.TransformerEncoderLayer` en mode eval, de sorte que pour ces modèles le chemin profilé est le chemin non fusionné.
* Les conseils d’explosion de gradient du moniteur d’entraînement sont conservateurs au point de se déclencher trop souvent (EXP-017) ; traitez-les comme un indice et confirmez-les par un essai court.
* Sur les périphériques à mémoire unifiée, la « GPU memory » et la mémoire hôte partagent un même pool. TorchClinic rapporte les statistiques de l’allocateur et étiquette le modèle de mémoire, et n’affirme pas un budget de mémoire dédiée distinct.
* Les niveaux de preuve **ne sont pas des probabilités**. Ils résument la stabilité d’un constat sous rééchantillonnage (DCE).
* Une faible utilisation n’est jamais rapportée à elle seule comme « inutile ». Les recommandations d’élagage portent un risque et des indicateurs *needs verification*.

## Reproduire les expériences

Voir [REPRODUCIBILITY.md](REPRODUCIBILITY.md) et [EXPERIMENTS.md](EXPERIMENTS.md).
Toutes les expériences principales s’exécutent dans la session GNU Screen `pm`
(`scripts/start_screen.sh`). Chaque exécution enregistre son propre instantané de code, commande,
configuration, environnement, données brutes, trace de ressources et journaux de terminal.

### Données brutes
Les mesures brutes de toutes les expériences (EXP-000 à EXP-017, 42 MB, CC BY 4.0) sont jointes à la
[publication v0.1.0](https://github.com/homesweetlove/torchclinic/releases/tag/v0.1.0) sous le nom
`torchclinic-rawdata-20261215.tar.gz`. Pour reconstruire chaque tableau à partir d’elles :
```bash
python -m pip install -e ".[experiments]"
tar xzf torchclinic-rawdata-20261215.tar.gz --strip-components=1
python -m experiments.analysis.make_results
python -m experiments.analysis.make_results_v2
python -m experiments.analysis.make_results_v3
```
Les chemins machine et les noms de compte dans les fichiers bruts ont été caviardés ; voir `DATA_README.md` dans l’archive.

## Outils connexes

Voir [docs/related_work.md](docs/related_work.md) pour une comparaison avec PyTorch
Profiler, torchinfo, THOP, fvcore, le profileur FLOPs de DeepSpeed, ptflops,
Torch-Pruning, TensorBoard et Nsight.

## Licence

MIT. Voir [LICENSE](LICENSE).
