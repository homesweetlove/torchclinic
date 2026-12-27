"""``torchclinic`` command line interface.

Examples::

    torchclinic analyze --model torchvision:resnet18 --input-shape 8,3,224,224 --device cuda --out report
    torchclinic analyze --model mypkg.models:build_net --input-shape 32,784 --iterations 50
    torchclinic env

Models are built from ``module:callable`` factories – arbitrary pickled model
files are deliberately **not** loaded (unsafe deserialisation).  ``--weights``
accepts a state_dict file and is loaded with ``torch.load(weights_only=True)``.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections.abc import Iterator
from typing import Any

import torch


def build_model(spec: str) -> torch.nn.Module:
    if spec.startswith("torchvision:"):
        import torchvision.models as tvm

        return getattr(tvm, spec.split(":", 1)[1])(weights=None)
    if ":" not in spec:
        raise SystemExit("--model must be 'package.module:factory' or 'torchvision:<name>'")
    mod, fn = spec.split(":", 1)
    obj = getattr(importlib.import_module(mod), fn)
    m = obj() if callable(obj) and not isinstance(obj, torch.nn.Module) else obj
    if not isinstance(m, torch.nn.Module):
        raise SystemExit(f"{spec} did not produce an nn.Module")
    return m


def _shape(s: str) -> list[int]:
    try:
        values = [int(v) for v in s.split(",")]
    except ValueError:
        raise SystemExit("Expected comma-separated positive dimensions, for example 8,3,224,224") from None
    if any(v <= 0 for v in values):
        raise SystemExit("All dimensions must be positive")
    return values


def cmd_analyze(a: argparse.Namespace) -> int:
    from torchclinic import AnalysisConfig, Doctor

    shape = _shape(a.input_shape)
    if (a.activation_batches is not None and a.activation_batches < 0) or a.vocab < 1:
        raise SystemExit("--activation-batches must be non-negative and --vocab must be positive")
    dtype = getattr(torch, a.dtype, None)
    if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
        raise SystemExit("--dtype requires a floating point dtype such as float32 or bfloat16")
    torch.manual_seed(a.seed)
    model = build_model(a.model)
    if a.weights:
        state = torch.load(a.weights, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
    dev = torch.device(a.device if a.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Select --device cpu or install a compatible CUDA build.")
    model = model.to(device=dev, dtype=dtype) if a.dtype != "float32" else model.to(dev)
    if a.input_dtype == "long":
        x: Any = torch.randint(0, a.vocab, shape, device=dev)
    else:
        x = torch.randn(shape, device=dev, dtype=dtype)

    batches = 8 if a.activation_batches is None else a.activation_batches

    def extra() -> Iterator[torch.Tensor]:
        for i in range(batches):
            g = torch.Generator(device="cpu").manual_seed(a.seed + i + 1)
            if a.input_dtype == "long":
                yield torch.randint(0, a.vocab, shape, generator=g)
            else:
                yield torch.randn(shape, generator=g).to(dtype)

    if a.fast or a.adaptive:
        from torchclinic import diagnose

        if a.adaptive and a.iterations is not None:
            raise SystemExit("Omit --iterations with --adaptive.")
        if a.mode != "standard" or a.batch_scaling or a.activation_batches is not None:
            raise SystemExit(
                "--fast or --adaptive is inference only. Omit --mode detailed, --batch-scaling and --activation-batches."
            )
        res = diagnose(
            model,
            x,
            fast=a.fast,
            adaptive=a.adaptive,
            seed=a.seed,
            warmup=3 if a.warmup is None else a.warmup,
            iterations=a.iterations,
            verbose=not a.quiet,
        )
        res.data["model_name"] = a.name or a.model
    else:
        cfg = AnalysisConfig(
            mode=a.mode,
            warmup=10 if a.warmup is None else a.warmup,
            iterations=50 if a.iterations is None else a.iterations,
            seed=a.seed,
            activation_batches=batches,
            batch_scaling=tuple(_shape(a.batch_scaling)) if a.batch_scaling else (),
        )
        doc = Doctor(model, cfg, name=a.name or a.model, verbose=not a.quiet)
        res = doc.analyze(x, extra_batches=extra(), trials=not a.no_trials)
    if "latency" not in res.data:
        res.summary()
        return 1
    res.summary()
    if not a.quiet:
        print()
        res.recommendations()
    if a.out:
        paths = res.export_all(a.out, stem=a.stem)
        print(json.dumps({k: str(v) for k, v in paths.items()}, indent=1))
    return 0


def cmd_env(a: argparse.Namespace) -> int:
    from torchclinic.core.env import environment_info

    print(json.dumps(environment_info(), indent=1, default=str))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="torchclinic", description="Diagnose PyTorch models")
    sub = p.add_subparsers(dest="cmd", required=True)
    an = sub.add_parser("analyze", help="analyse a model built from a factory")
    an.add_argument("--model", required=True)
    an.add_argument("--weights", help="state_dict file (loaded with weights_only=True)")
    an.add_argument("--input-shape", required=True)
    an.add_argument("--input-dtype", choices=["float", "long"], default="float")
    an.add_argument("--vocab", type=int, default=1000)
    an.add_argument("--dtype", default="float32")
    an.add_argument("--device", default="auto")
    an.add_argument("--mode", choices=["standard", "detailed"], default="standard")
    preset = an.add_mutually_exclusive_group()
    preset.add_argument("--adaptive", action="store_true", help="Use 10 latency passes and 10 or 30 module passes")
    preset.add_argument("--fast", action="store_true", help="Quick inference only, 3 warm-ups and 10 passes by default")
    an.add_argument("--warmup", type=int)
    an.add_argument("--iterations", type=int)
    an.add_argument("--activation-batches", type=int, help="extra random batches for activation statistics")
    an.add_argument("--batch-scaling", default="", help="comma separated batch sizes for memory scaling")
    an.add_argument("--no-trials", action="store_true")
    an.add_argument("--seed", type=int, default=0)
    an.add_argument("--name")
    an.add_argument("--out", help="output directory for report.{json,csv,html}")
    an.add_argument("--stem", default="report")
    an.add_argument("--quiet", action="store_true")
    an.set_defaults(func=cmd_analyze)
    en = sub.add_parser("env", help="print environment information")
    en.set_defaults(func=cmd_env)
    a = p.parse_args(argv)
    return int(a.func(a))


if __name__ == "__main__":
    sys.exit(main())
