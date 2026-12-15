"""Experiment run bookkeeping and live terminal output.

Every run gets ``results/raw/<EXP>/<run_id>/`` with config, metadata, exact
command, environment, source manifest + snapshot, stdout/stderr copies,
resource usage CSV, status and checksums.  Raw files are never overwritten:
run ids contain a timestamp and a random suffix, and the directory must not
exist yet.
"""

from __future__ import annotations

import csv
import datetime as _dt
import hashlib
import io
import json
import os
import secrets
import shlex
import subprocess
import sys
import tarfile
import time
import traceback
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
# Exploratory / development runs (incl. anything measured under GPU contention) are kept
# apart from the final (confirmatory) benchmark data and are never used in final tables.
EXPLORATORY = os.environ.get("MD_EXPLORATORY", os.environ.get("MD_DRYRUN", "0")) == "1"
RAW = ROOT / "results" / ("exploratory" if EXPLORATORY else "raw")
STATE = ROOT / "results" / ("exploratory_state" if EXPLORATORY else "state")


class ContentionAbort(RuntimeError):
    """Another user's GPU process appeared during a final (non-exploratory) GPU run."""


sys.path.insert(0, str(ROOT / "src"))

from torchclinic.core.env import environment_info  # noqa: E402
from torchclinic.core.result import to_jsonable  # noqa: E402
from torchclinic.profilers.resource import ResourceMonitor  # noqa: E402

SNAPSHOT_DIRS = ("src", "experiments", "scripts", "tests")


def _now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def source_manifest() -> dict[str, str]:
    out = {}
    for d in SNAPSHOT_DIRS:
        for p in sorted((ROOT / d).rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix in (".py", ".sh", ".yaml", ".yml", ".toml", ".md"):
                out[str(p.relative_to(ROOT))] = sha256_file(p)
    for f in ("pyproject.toml",):
        if (ROOT / f).exists():
            out[f] = sha256_file(ROOT / f)
    return out


def git_state() -> str:
    def g(*a: str) -> str:
        try:
            return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:
            return ""

    head = g("rev-parse", "HEAD")
    dirty = g("status", "--porcelain")
    if not head or head == "HEAD":
        return "no commit (repository has no commits yet); exact code is in source_snapshot.tar.gz / source_manifest.json\n"
    return f"{head}\ndirty={'yes' if dirty else 'no'}\n"


class _Tee(io.TextIOBase):
    def __init__(self, *streams: Any) -> None:
        self.streams = streams

    def write(self, s: str) -> int:
        for st in self.streams:
            try:
                st.write(s)
                st.flush()
            except Exception:
                pass
        return len(s)

    def flush(self) -> None:
        for st in self.streams:
            try:
                st.flush()
            except Exception:
                pass


class GPUGuard:
    """Detect other users' GPU compute processes before GPU-heavy work."""

    @staticmethod
    def others() -> list[dict[str, Any]]:
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=10,
            ).stdout
        except Exception:
            return []
        rows = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if parts and parts[0].isdigit() and int(parts[0]) != os.getpid():
                try:
                    user = subprocess.run(["ps", "-o", "user=", "-p", parts[0]], capture_output=True, text=True).stdout.strip()
                except Exception:
                    user = "?"
                rows.append({"pid": int(parts[0]), "name": parts[1] if len(parts) > 1 else "", "user": user})
        return rows

    @classmethod
    def wait_free(cls, poll_s: int = 120, log: Any = print, quiet_s: int = 300) -> list[dict[str, Any]]:
        """Block until no other GPU compute process has been seen for ``quiet_s``
        seconds.  There is NO timeout: CUDA work (final or exploratory) never
        starts while another researcher's GPU job is running.  Polling is a single
        ``nvidia-smi`` call every ``poll_s`` seconds (negligible CPU)."""
        t0 = time.time()
        free_since: float | None = None
        while True:
            o = cls.others()
            now = time.time()
            if not o:
                free_since = free_since or now
                if now - free_since >= quiet_s:
                    return []
                log(f"[WAIT {_now()}] GPU free for {now - free_since:.0f}s; need {quiet_s}s of quiet before starting")
                time.sleep(min(poll_s, 60))
                continue
            free_since = None
            log(
                f"[WAIT {_now()}] other GPU compute processes {[(p['pid'], p['name'][-40:]) for p in o]}; "
                f"CUDA experiments are not started (waited {now - t0:.0f}s, next check in {poll_s}s)"
            )
            time.sleep(poll_s)


def require_approval(exp: str) -> None:
    """Final GPU experiments start only with explicit user approval."""
    if os.environ.get("MD_USER_APPROVED") != "1":
        raise SystemExit(
            f"[BLOCKED] {exp}: final GPU experiments need user approval (set MD_USER_APPROVED=1 "
            "after confirming the GPU is free). Nothing was run."
        )


class Live:
    """Line-oriented live status for the terminal (readable in screen and in logs)."""

    def __init__(self, run: Run, total: int, every_s: float = 2.0) -> None:
        self.run, self.total, self.every = run, max(total, 1), every_s
        self.t0 = time.time()
        self.last = 0.0
        self.done = 0

    def step(self, n: int = 1, force: bool = False, **metrics: Any) -> None:
        self.done += n
        mon = self.run.monitor
        if self.run.gpu and not EXPLORATORY and mon and mon.samples and (mon.samples[-1].get("other_gpu_procs") or 0) > 0:
            raise ContentionAbort("another GPU compute process appeared; aborting this final run (kept as contended)")
        now = time.time()
        if not force and now - self.last < self.every and self.done < self.total:
            return
        self.last = now
        el = now - self.t0
        eta = el / self.done * (self.total - self.done) if self.done else float("nan")
        res = self.run.monitor.samples[-1] if self.run.monitor and self.run.monitor.samples else {}

        def f(v: Any, unit: str = "", scale: float = 1.0, fmt: str = ".0f") -> str:
            return "N/A" if v is None else f"{v / scale:{fmt}}{unit}"

        m = "  ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in metrics.items())
        print(
            f"[{self.run.exp}|{'EXPL' if EXPLORATORY else 'FINAL'}|{self.run.run_id[-6:]}] {self.done}/{self.total} ({self.done / self.total * 100:5.1f}%) "
            f"elapsed {el:6.0f}s ETA {eta:6.0f}s | GPU {f(res.get('gpu_util_pct'), '%')} "
            f"{f(res.get('gpu_power_w'), 'W', 1, '.1f')} {f(res.get('gpu_temp_c'), 'C')} | "
            f"torch alloc {f(res.get('torch_alloc'), 'MiB', 2**20)} | sysmem {f(res.get('sys_mem_used'), 'GiB', 2**30, '.1f')} | {m}",
            flush=True,
        )


class Run:
    def __init__(self, exp: str, config: dict[str, Any], tag: str = "", gpu: bool = True) -> None:
        self.exp = exp
        self.config = config
        self.gpu = gpu
        if gpu and "torch" in sys.modules and sys.modules["torch"].cuda.is_initialized():
            # A CUDA context created before the guard would occupy GPU memory while waiting.
            raise RuntimeError(f"{exp}: CUDA was initialised before the GPU guard; move all GPU work inside `with Run(...)`")
        if gpu and not EXPLORATORY:
            require_approval(exp)
        self.contention_at_start = GPUGuard.wait_free(log=lambda m: print(m, flush=True)) if gpu else []
        stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        self.run_id = f"{exp}_{stamp}_{tag + '_' if tag else ''}{secrets.token_hex(3)}"
        self.dir = RAW / exp / self.run_id
        self.dir.mkdir(parents=True, exist_ok=False)
        self.monitor: ResourceMonitor | None = None
        self.t0 = time.time()
        self.metadata: dict[str, Any] = {}
        self.warnings: list[str] = []

    # ------------------------------------------------------------------ files
    def path(self, name: str) -> Path:
        p = self.dir / name
        if p.exists():
            raise FileExistsError(f"refusing to overwrite raw file {p}")
        return p

    def write_json(self, name: str, obj: Any) -> Path:
        p = self.path(name)
        p.write_text(json.dumps(to_jsonable(obj), indent=1))
        return p

    def write_csv(self, name: str, rows: list[dict[str, Any]]) -> Path:
        p = self.path(name)
        keys: list[str] = []
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys or ["empty"])
            w.writeheader()
            for r in rows:
                w.writerow({k: ("N/A" if r.get(k) is None else r.get(k)) for k in keys})
        return p

    def status(self, state: str, **extra: Any) -> None:
        st = {
            "exp": self.exp,
            "run_id": self.run_id,
            "state": state,
            "time": _now(),
            "dir": str(self.dir.relative_to(ROOT)),
            **extra,
        }
        (self.dir / "status.json").write_text(json.dumps(st, indent=1))
        STATE.mkdir(parents=True, exist_ok=True)
        (STATE / f"{self.exp}.json").write_text(json.dumps(st, indent=1))

    # ------------------------------------------------------------------ lifecycle
    def __enter__(self) -> Run:
        self._stdout, self._stderr = sys.stdout, sys.stderr
        self.log_dir = ROOT / "logs" / ("runs_exploratory" if EXPLORATORY else "runs") / self.exp / self.run_id
        self.log_dir.mkdir(parents=True, exist_ok=False)
        self._fo = open(self.log_dir / "stdout.log", "a", buffering=1)
        self._fe = open(self.log_dir / "stderr.log", "a", buffering=1)
        sys.stdout = _Tee(self._stdout, self._fo)  # type: ignore[assignment]
        sys.stderr = _Tee(self._stderr, self._fe)  # type: ignore[assignment]
        cmd = " ".join(shlex.quote(a) for a in [sys.executable, *sys.argv])
        (self.dir / "command.txt").write_text(cmd + "\n")
        (self.dir / "config.yaml").write_text(yaml.safe_dump(to_jsonable(self.config), sort_keys=False))
        env = environment_info()
        contention = self.contention_at_start
        env["other_gpu_processes_at_start"] = contention
        env["loadavg"] = os.getloadavg()
        (self.dir / "environment.json").write_text(json.dumps(to_jsonable(env), indent=1))
        (self.dir / "git_commit.txt").write_text(git_state())
        (self.dir / "source_manifest.json").write_text(json.dumps(source_manifest(), indent=1))
        with tarfile.open(self.dir / "source_snapshot.tar.gz", "w:gz") as tar:
            for d in SNAPSHOT_DIRS:
                tar.add(ROOT / d, arcname=d, filter=lambda ti: None if "__pycache__" in ti.name else ti)
            tar.add(ROOT / "pyproject.toml", arcname="pyproject.toml")
        self.metadata = {
            "exp": self.exp,
            "run_id": self.run_id,
            "start": _now(),
            "cwd": os.getcwd(),
            "command": cmd,
            "pid": os.getpid(),
            "seed": self.config.get("seed"),
            "contention_at_start": bool(contention),
            "terminal_logs": str(self.log_dir.relative_to(ROOT)),
        }
        self.pidfile = ROOT / "logs" / ".pids" / f"{self.run_id}.pid"
        self.pidfile.parent.mkdir(parents=True, exist_ok=True)
        self.pidfile.write_text(str(os.getpid()))
        self.monitor = ResourceMonitor(interval=1.0).start()
        self.status("running")
        bar = "=" * 100
        print(bar)
        print(f" EXPERIMENT {self.exp}   run id: {self.run_id}")
        print(f" command : {cmd}")
        print(f" cwd     : {os.getcwd()}")
        print(f" results : {self.dir.relative_to(ROOT)}")
        print(f" logs    : {self.log_dir.relative_to(ROOT)}")
        print(
            f" device  : {(env.get('gpus') or [{}])[0].get('name', 'cpu')} | torch {env['torch']} | CUDA {env['torch_cuda']} | driver {env.get('driver')}"
        )
        print(" config  : " + json.dumps(to_jsonable(self.config))[:600])
        if contention:
            print(f" [WARN] other GPU processes present at start: {contention}")
        print(bar, flush=True)
        return self

    def __exit__(self, et: Any, ev: Any, tb: Any) -> bool:
        ok = et is None
        try:
            self.pidfile.unlink()
        except Exception:
            pass
        samples = self.monitor.stop() if self.monitor else []
        if self.monitor:
            self.monitor.write_csv(str(self.dir / "resource_usage.csv"))
        if not ok:
            print("[ERROR] " + "".join(traceback.format_exception(et, ev, tb)), file=sys.stderr)
        self.metadata.update(
            end=_now(),
            duration_s=round(time.time() - self.t0, 2),
            success=ok,
            exit_code=0 if ok else 1,
            error=None if ok else f"{et.__name__}: {ev}",
            warnings=self.warnings,
            resource_summary=ResourceMonitor.summarize(samples),
            other_gpu_procs_seen=max((s.get("other_gpu_procs") or 0 for s in samples), default=0),
            category="exploratory" if EXPLORATORY else "final",
        )
        contended = bool(self.gpu and (self.metadata["other_gpu_procs_seen"] or self.contention_at_start))
        self.metadata["contended"] = contended
        if contended:
            self.metadata["category"] = "exploratory-contended (excluded from final benchmark)"
        (self.dir / "metadata.json").write_text(json.dumps(to_jsonable(self.metadata), indent=1))
        state = "contended" if contended and not EXPLORATORY else ("success" if ok else "failed")
        if isinstance(ev, ContentionAbort):
            state = "contended"
        self.status(state, duration_s=self.metadata["duration_s"], category=self.metadata["category"])
        sys.stdout, sys.stderr = self._stdout, self._stderr
        self._fo.close()
        self._fe.close()
        with open(self.dir / "checksums.sha256", "w") as f:
            for p in sorted(self.dir.rglob("*")):
                if p.is_file() and p.name != "checksums.sha256":
                    f.write(f"{sha256_file(p)}  {p.relative_to(self.dir)}\n")
            for p in sorted(self.log_dir.iterdir()):
                f.write(f"{sha256_file(p)}  ../../../../{p.relative_to(ROOT)}\n")
        bar = "=" * 100
        print(bar)
        print(f" {self.exp} {state.upper()}  run id {self.run_id}  ({self.metadata['duration_s']:.0f}s)")
        print(f" raw results: {self.dir.relative_to(ROOT)}")
        print(bar, flush=True)
        return False


def load_config(name: str) -> dict[str, Any]:
    return yaml.safe_load((ROOT / "experiments" / "configs" / name).read_text())


def latest_run(exp: str, success_only: bool = True, tag: str = "", base: Path | None = None) -> Path | None:
    """Latest successful (non-contended) run of ``exp``; ``tag`` filters e.g. 'validation'."""
    d = (base or RAW) / exp
    if not d.exists():
        return None
    runs = sorted(p for p in d.iterdir() if p.is_dir() and (not tag or f"_{tag}_" in p.name))
    for p in reversed(runs):
        st = p / "status.json"
        if st.exists() and (not success_only or json.loads(st.read_text()).get("state") == "success"):
            return p
    return None


def quick_mode() -> bool:
    return os.environ.get("MD_QUICK", "0") == "1"
