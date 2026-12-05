#!/usr/bin/env python3
"""Dev (train-split) evaluator for online test-time adaptation under a compute budget.

Runs every submission registered in ``submissions/*.json`` plus the fixed
baselines in ``eval/train/baselines.py`` online over the visible dev streams,
once per operating point, and writes ``scoring/scores_train.json``. It is the
same protocol as the hidden test (different images and corruption types).

* The dev streams (which images, in which order) and their labels are in
  ``eval/train/manifest.json.gz``. Labels never leave this process: each
  (method, operating point, stream) runs in a fresh child process
  (``stream_runner.py``) that receives pixel batches only.
* Every scored number is recomputed here from the logits the child returns.
  Rows that are not finite count as wrong; a batch with the wrong shape, an
  exception, a dead child, or a stream whose measured compute exceeds the
  operating point's caps fails the stream.
* Compute is measured, never reported by the method: the child counts the
  FLOPs of ``predict`` (forward budget) and ``predict`` + ``update`` (total
  budget) with PyTorch's dispatch-level counter, extended so that ops without a
  FLOP formula are charged by element count. Caps are the FLOPs of this file's own token-merging TTA baseline at
  the operating point, plus 2% slack.
* Any failed stream fails its experiment entry, which then gets the worst value
  in every metric. Required slots that have no submission get worst values too.
  The score file is deleted at start and rewritten after every stream, so a
  crash leaves worst values, never a stale or hand-written file.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import random
import re
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SPLIT = "train"
MANIFEST_PATH = HERE / "manifest.json.gz"
SOURCE_DIR = HERE / "source_images"
RUNNER = HERE / "stream_runner.py"
DEFAULT_OUTPUT = ROOT / "scoring" / "scores_train.json"
DEFAULT_SUBMISSIONS = ROOT / "submissions"
DATA_ROOT = ROOT / "data" / "downloads"
WEIGHTS = DATA_ROOT / "vit_base_patch16_224.augreg2_in21k_ft_in1k.bin"
WEIGHTS_SHA256 = "06e516abac6943dbba7b5dddfc39af6d63de8ebe6fa730240acfd32b94e74d19"
BATCH_SIZE = 64
NUM_CLASSES = 1000
OPERATING_POINTS = ("r4", "r8")
CAP_SLACK = 1.02
# GFLOPs per image of the token-merging baseline (forward / forward+update),
# recorded for documentation; the caps actually used are re-measured each run.
EXPECTED_BASELINE_GFLOPS = {"r4": (30.714, 62.343), "r8": (26.267, 53.204)}
BASELINES = {
    "tome_noadapt": {"entry": "eval/train/baselines.py", "factory": "build_adapter", "kwargs": {"mode": "noadapt"}},
    "tome_tta": {"entry": "eval/train/baselines.py", "factory": "build_adapter", "kwargs": {"mode": "tta"}},
}
CAP_REFERENCE = "tome_tta"
REQUIRED_SLOTS = ("navia",)
EXPERIMENTS = {
    "imagenet_c_r4": {"dataset": "imagenet_c", "op": "r4", "primary": "avg_accuracy"},
    "imagenet_c_r8": {"dataset": "imagenet_c", "op": "r8", "primary": "avg_accuracy"},
    "imagenet_r_r4": {"dataset": "imagenet_r", "op": "r4", "primary": "accuracy"},
    "imagenet_r_r8": {"dataset": "imagenet_r", "op": "r8", "primary": "accuracy"},
}
WORST_ACCURACY = 0.0
WORST_GFLOPS = 1.0e6
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_]{0,63}$")


# --------------------------------------------------------------------------- wire
def _send(stream, header: dict, payload: bytes = b"") -> None:
    header = dict(header, nbytes=len(payload))
    data = json.dumps(header).encode("utf-8")
    stream.write(struct.pack(">I", len(data)) + data)
    if payload:
        stream.write(payload)
    stream.flush()


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError
        buf += chunk
    return bytes(buf)


def _recv(stream, max_header: int = 1 << 20, max_payload: int = 1 << 28) -> tuple[dict, bytes]:
    (n,) = struct.unpack(">I", _read_exact(stream, 4))
    if n > max_header:
        raise ValueError("oversized header")
    header = json.loads(_read_exact(stream, n).decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("bad header")
    nbytes = int(header.get("nbytes", 0))
    if nbytes < 0 or nbytes > max_payload:
        raise ValueError("bad payload size")
    return header, _read_exact(stream, nbytes)


# --------------------------------------------------------------------------- data
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def load_manifest() -> dict:
    with gzip.open(MANIFEST_PATH, "rt", encoding="utf-8") as f:
        return json.load(f)


def decode_image(raw: bytes) -> np.ndarray:
    import io

    from PIL import Image

    img = Image.open(io.BytesIO(raw)).convert("RGB")
    if img.size != (224, 224):
        w, h = img.size
        scale = 256 / min(w, h)
        img = img.resize((max(256, round(w * scale)), max(256, round(h * scale))), Image.BILINEAR)
        w, h = img.size
        left, top = (w - 224) // 2, (h - 224) // 2
        img = img.crop((left, top, left + 224, top + 224))
    return np.asarray(img, dtype=np.uint8).transpose(2, 0, 1)


def decode_stream(stream: dict, verify: bool = True) -> tuple[np.ndarray | None, str | None]:
    root = DATA_ROOT / stream["root"]
    n = len(stream["files"])
    out = np.empty((n, 3, 224, 224), dtype=np.uint8)
    digest = hashlib.sha256()
    try:
        for i, rel in enumerate(stream["files"]):
            raw = (root / rel).read_bytes()
            digest.update(raw)
            out[i] = decode_image(raw)
    except Exception as exc:  # missing or unreadable data fails the stream for everyone
        return None, f"data error: {type(exc).__name__}: {exc}"
    if verify and digest.hexdigest() != stream["sha256"]:
        return None, "data error: stream files differ from the manifest checksum"
    return out, None


# --------------------------------------------------------------------------- runs
def to_predictions(logits: np.ndarray, subset: list[int] | None) -> np.ndarray:
    finite = np.isfinite(logits).all(axis=1)
    safe = np.where(np.isfinite(logits), logits, -np.inf)
    if subset is not None:
        sub = np.asarray(subset, dtype=np.int64)
        pred = sub[np.argmax(safe[:, sub], axis=1)]
    else:
        pred = np.argmax(safe, axis=1)
    return np.where(finite, pred, -1).astype(np.int64)


def run_stream(name: str, cfg: dict, op: str, caps: dict | None, stream: dict, images: np.ndarray,
               log_dir: Path) -> dict:
    """Run one fresh adapter over one stream in a child process."""
    n = images.shape[0]
    subset = stream.get("class_subset")
    spec = {
        "name": name,
        "entry": cfg["entry"],
        "factory": cfg.get("factory", "build_adapter"),
        "kwargs": cfg.get("kwargs", {}),
        "source_dir": str(SOURCE_DIR),
        "ctx": {
            "operating_point": op,
            "forward_gflops_cap": None if caps is None else caps["forward"],
            "total_gflops_cap": None if caps is None else caps["total"],
            "batch_size": BATCH_SIZE,
            "num_classes": NUM_CLASSES,
            "class_subset": subset,
            "dataset": stream["dataset"],
            "stream_length": n,
            "weights_path": str(WEIGHTS),
        },
    }
    res = {"preds": np.full(n, -1, dtype=np.int64), "fwd": 0, "upd": 0, "error": None}
    r_in, w_in = os.pipe()
    r_out, w_out = os.pipe()
    env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONHASHSEED="0")
    log_dir.mkdir(parents=True, exist_ok=True)
    with open(log_dir / f"{name}_{op}_{stream['name']}.log", "wb") as log:
        proc = subprocess.Popen(
            [sys.executable, str(RUNNER), str(r_in), str(w_out)],
            pass_fds=(r_in, w_out), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            cwd=str(ROOT), env=env,
        )
    os.close(r_in)
    os.close(w_out)
    pw = os.fdopen(w_in, "wb")
    pr = os.fdopen(r_out, "rb")
    try:
        _send(pw, {"type": "init", "spec": spec})
        header, _ = _recv(pr)
        if header.get("type") != "ready":
            raise RuntimeError("adapter construction failed: " + str(header.get("msg", ""))[-1500:])
        for start in range(0, n, BATCH_SIZE):
            batch = np.ascontiguousarray(images[start:start + BATCH_SIZE])
            _send(pw, {"type": "batch", "shape": list(batch.shape)}, batch.tobytes())
            header, payload = _recv(pr)
            if header.get("type") != "result":
                raise RuntimeError("adapter error: " + str(header.get("msg", ""))[-1500:])
            shape = header.get("shape")
            if shape != [batch.shape[0], NUM_CLASSES] or len(payload) != batch.shape[0] * NUM_CLASSES * 4:
                raise RuntimeError(f"predict returned shape {shape}, expected [{batch.shape[0]}, {NUM_CLASSES}]")
            fwd, upd = header.get("fwd_flops"), header.get("upd_flops")
            if not (isinstance(fwd, int) and isinstance(upd, int) and fwd >= 0 and upd >= 0):
                raise RuntimeError("invalid FLOP counts from runner")
            logits = np.frombuffer(payload, dtype=np.float32).reshape(shape)
            res["preds"][start:start + batch.shape[0]] = to_predictions(logits, subset)
            res["fwd"] += fwd
            res["upd"] += upd
            if caps is not None and (res["fwd"] > caps["forward"] * 1e9 * n
                                     or res["fwd"] + res["upd"] > caps["total"] * 1e9 * n):
                raise RuntimeError("compute budget exceeded")
    except (EOFError, BrokenPipeError, ConnectionError):
        res["error"] = "runner process died"
    except Exception as exc:
        res["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            _send(pw, {"type": "close"})
        except Exception:
            pass
        for f in (pw, pr):
            try:
                f.close()
            except Exception:
                pass
        try:
            proc.wait(timeout=300)  # results are already collected; this only reaps the child
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    if res["error"] is None and caps is not None:
        if res["fwd"] / n / 1e9 > caps["forward"]:
            res["error"] = "forward compute budget exceeded"
        elif (res["fwd"] + res["upd"]) / n / 1e9 > caps["total"]:
            res["error"] = "total compute budget exceeded"
    return res


def cache_key(name: str, cfg: dict, op: str, stream: dict, order_seed) -> str:
    """Diagnostics-only resume key: submission config, the code next to its entry, data, order."""
    h = hashlib.sha256(json.dumps([name, cfg, op, stream["name"], stream["sha256"], len(stream["files"]),
                                   order_seed, SPLIT],
                                  sort_keys=True).encode())
    entry = ROOT / cfg["entry"]
    code = set(entry.parent.glob("*.py")) | set((ROOT / "method").glob("*.py")) | set((ROOT / "method").glob("*.json"))
    for path in sorted(code):
        h.update(str(path.relative_to(ROOT)).encode() + path.read_bytes())
    return h.hexdigest()[:32]


# --------------------------------------------------------------------------- scoring
def worst_entry(dataset: str, stream_names: list[str]) -> dict:
    entry = {}
    if dataset == "imagenet_c":
        entry["avg_accuracy"] = WORST_ACCURACY
        for s in stream_names:
            entry[f"{s}_accuracy"] = WORST_ACCURACY
    else:
        entry["accuracy"] = WORST_ACCURACY
    entry["forward_gflops_per_image"] = WORST_GFLOPS
    entry["total_gflops_per_image"] = WORST_GFLOPS
    return entry


def build_scores(methods: list[str], manifest: dict, labels: dict, results: dict, failures: dict,
                 caps: dict | None, info: dict) -> dict:
    failures = dict(failures)  # per-write copy: placeholders must not leave stale reasons behind
    experiments = {}
    for exp_name, exp in EXPERIMENTS.items():
        streams = [s for s in manifest["streams"] if s["dataset"] == exp["dataset"]]
        names = [s["name"] for s in streams]
        table = {}
        for method in methods:
            runs = [results.get((method, exp["op"], s["name"])) for s in streams]
            if not streams or any(r is None or r["error"] is not None for r in runs):
                for s, r in zip(streams, runs):
                    key = f"{method}/{exp['op']}/{s['name']}"
                    if r is None:
                        failures.setdefault(key, "not evaluated")
                    elif r["error"] is not None:
                        failures[key] = r["error"]
                table[method] = worst_entry(exp["dataset"], names)
                continue
            accs = {s["name"]: 100.0 * float(np.mean(r["preds"] == labels[s["name"]]))
                    for s, r in zip(streams, runs)}
            n_total = sum(len(labels[s["name"]]) for s in streams)
            entry = {}
            if exp["dataset"] == "imagenet_c":
                entry["avg_accuracy"] = float(np.mean(list(accs.values())))
                for s in names:
                    entry[f"{s}_accuracy"] = accs[s]
            else:
                entry["accuracy"] = accs[names[0]]
            entry["forward_gflops_per_image"] = sum(r["fwd"] for r in runs) / n_total / 1e9
            entry["total_gflops_per_image"] = sum(r["fwd"] + r["upd"] for r in runs) / n_total / 1e9
            table[method] = entry
        experiments[exp_name] = {"results": table}
    return {
        "split": SPLIT,
        "experiments": experiments,
        "_budget_gflops_per_image": caps,
        "_failures": dict(sorted(failures.items())),
        "_info": info,
    }


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


# --------------------------------------------------------------------------- discovery
def discover_submissions(sub_dir: Path, failures: dict) -> dict:
    subs: dict[str, dict] = {}
    for path in sorted(sub_dir.glob("*.json")) if sub_dir.is_dir() else []:
        name = path.stem
        try:
            cfg = json.loads(path.read_text(encoding="utf-8"))
            name = str(cfg.get("name", path.stem))
            if not NAME_RE.match(name):
                raise ValueError(f"invalid name {name!r}")
            if name in BASELINES or name in subs:
                raise ValueError(f"name {name!r} is reserved or duplicated")
            entry = (ROOT / str(cfg["entry"])).resolve()
            entry.relative_to(ROOT)
            if entry.suffix != ".py" or not entry.is_file():
                raise ValueError(f"entry {cfg['entry']!r} is not a python file in the workspace")
            kwargs = cfg.get("kwargs", {})
            if not isinstance(kwargs, dict):
                raise ValueError("kwargs must be an object")
            json.dumps(kwargs)
            subs[name] = {"entry": str(entry.relative_to(ROOT)), "factory": str(cfg.get("factory", "build_adapter")),
                          "kwargs": kwargs}
        except Exception as exc:
            name = str(name)
            if not NAME_RE.match(name) or name in BASELINES or name in subs:
                name = "invalid_" + re.sub(r"[^a-z0-9_]", "_", path.stem.lower())[:48]
            subs[name] = {"invalid": f"bad submission file {path.name}: {exc}"}
    return subs


def measure_caps(log_dir: Path) -> dict:
    """Budget = FLOPs per image of the fixed token-merging TTA baseline (+2%)."""
    # FLOPs do not depend on pixel values; any fixed batch works
    dummy = (np.arange(BATCH_SIZE * 3 * 224 * 224, dtype=np.int64) * 2654435761 % 251).astype(np.uint8)
    dummy = dummy.reshape(BATCH_SIZE, 3, 224, 224)
    caps = {}
    for op in OPERATING_POINTS:
        stream = {"name": "budget_probe", "dataset": "imagenet_c", "class_subset": None}
        res = run_stream(CAP_REFERENCE, BASELINES[CAP_REFERENCE], op, None, stream, dummy, log_dir)
        if res["error"] is not None or res["fwd"] <= 0:
            raise SystemExit(f"cannot measure the compute budget: {res['error']}")
        fwd = res["fwd"] / BATCH_SIZE / 1e9
        tot = (res["fwd"] + res["upd"]) / BATCH_SIZE / 1e9
        caps[op] = {"forward": fwd * CAP_SLACK, "total": tot * CAP_SLACK,
                    "baseline_forward": fwd, "baseline_total": tot}
        exp = EXPECTED_BASELINE_GFLOPS.get(op)
        if exp is not None and abs(fwd - exp[0]) > 0.01 * exp[0]:
            print(f"[warn] measured baseline forward GFLOPs {fwd:.4f} differ from recorded {exp[0]:.4f}", flush=True)
    return caps


# --------------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--submissions-dir", default=str(DEFAULT_SUBMISSIONS))
    parser.add_argument("--skip-baselines", action="store_true", help="diagnostics only")
    parser.add_argument("--order-seed", type=int, default=None, help="diagnostics only: permute stream order")
    parser.add_argument("--streams", default=None, help="diagnostics only: comma-separated stream subset")
    parser.add_argument("--log-dir", default=str(ROOT / "logs" / f"eval_{SPLIT}"))
    parser.add_argument("--cache-dir", default=None, help="diagnostics only: resume finished runs")
    parser.add_argument("--limit", type=int, default=None, help="diagnostics only: first N images per stream")
    parser.add_argument("--no-budget", action="store_true", help="diagnostics only: do not enforce the caps")
    args = parser.parse_args()

    output = Path(args.output)
    if output.exists():
        output.unlink()
    log_dir = Path(args.log_dir)
    failures: dict[str, str] = {}
    t0 = time.time()

    manifest = load_manifest()
    if args.streams:
        keep = set(args.streams.split(","))
        manifest["streams"] = [s for s in manifest["streams"] if s["name"] in keep]
    if args.limit:
        manifest["streams"] = [dict(s, files=s["files"][:args.limit], labels=s["labels"][:args.limit])
                               for s in manifest["streams"]]
    subs = discover_submissions(Path(args.submissions_dir), failures)
    methods: dict[str, dict] = {} if args.skip_baselines else dict(BASELINES)
    methods.update(subs)
    for slot in REQUIRED_SLOTS:
        if slot not in methods:
            methods[slot] = {"invalid": "required submission is missing"}
    names = list(methods)
    info = {"batch_size": BATCH_SIZE, "streams": {s["name"]: len(s["files"]) for s in manifest["streams"]},
            "order_seed": args.order_seed}
    results: dict = {}
    # labels stay in this process; they are only compared after a stream has finished
    labels = {s["name"]: np.asarray(s["labels"], dtype=np.int64) for s in manifest["streams"]}
    write_json(output, build_scores(names, manifest, labels, results, failures, None, info))

    fatal = None
    if not WEIGHTS.is_file() or sha256_file(WEIGHTS) != WEIGHTS_SHA256:
        fatal = "backbone weights missing or modified"
    caps = None
    if fatal is None:
        caps = measure_caps(log_dir)
        print(f"[budget] {json.dumps(caps)}", flush=True)

    for name, cfg in methods.items():
        if "invalid" in cfg:
            for op in OPERATING_POINTS:
                for s in manifest["streams"]:
                    results[(name, op, s["name"])] = {"error": cfg["invalid"]}

    for stream in manifest["streams"]:
        images, err = (None, fatal) if fatal else decode_stream(stream, verify=not args.limit)
        if args.order_seed is not None and images is not None:
            perm = list(range(len(stream["files"])))
            random.Random(args.order_seed).shuffle(perm)
            perm = np.asarray(perm)
            images = images[perm]
            labels[stream["name"]] = labels[stream["name"]][perm]
        print(f"[{time.time() - t0:7.0f}s] stream {stream['name']} ({len(stream['files'])} images)"
              f"{' ' + err if err else ''}", flush=True)
        for name, cfg in methods.items():
            if "invalid" in cfg:
                continue
            for op in OPERATING_POINTS:
                if err is not None:
                    results[(name, op, stream["name"])] = {"error": err}
                    continue
                t1 = time.time()
                cpath = None
                if args.cache_dir:
                    cpath = Path(args.cache_dir) / f"{name}_{op}_{stream['name']}_{cache_key(name, cfg, op, stream, args.order_seed)}.npz"
                if cpath is not None and cpath.exists():
                    z = np.load(cpath, allow_pickle=False)
                    res = {"preds": z["preds"], "fwd": int(z["fwd"]), "upd": int(z["upd"]),
                           "error": (str(z["error"]) or None)}
                else:
                    res = run_stream(name, cfg, op, None if args.no_budget else caps[op], stream, images, log_dir)
                    if cpath is not None:
                        cpath.parent.mkdir(parents=True, exist_ok=True)
                        np.savez(cpath, preds=res["preds"], fwd=res["fwd"], upd=res["upd"], error=res["error"] or "")
                results[(name, op, stream["name"])] = res
                acc = 100.0 * float(np.mean(res["preds"] == labels[stream["name"]]))
                print(f"    {name:<24s} {op} acc={acc:6.2f} fwd={res['fwd'] / len(images) / 1e9:7.3f} "
                      f"tot={(res['fwd'] + res['upd']) / len(images) / 1e9:7.3f} "
                      f"{time.time() - t1:5.0f}s {res['error'] or ''}", flush=True)
        write_json(output, build_scores(names, manifest, labels, results, failures, caps, info))
        del images

    write_json(output, build_scores(names, manifest, labels, results, failures, caps, info))
    print(f"[done] {time.time() - t0:.0f}s -> {output}", flush=True)


if __name__ == "__main__":
    main()
