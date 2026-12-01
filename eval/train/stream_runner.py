#!/usr/bin/env python3
"""Child process of the dev (train-split) evaluator: runs ONE adapter on ONE stream.

The parent (run_eval.py) starts a fresh process per (method, operating point,
stream), so no adapter state survives between streams. The child receives only
uint8 pixel batches over a pipe; it never sees file paths, image identities or
labels. For every batch it calls ``adapter.predict(images)`` (must return
logits for that batch) and then ``adapter.update()``, counting the floating
point operations of each call with PyTorch's dispatch-level FLOP counter. The
logits and the two counts go back to the parent, which owns all scoring.

Wire format (both directions): 4-byte big-endian header length, a JSON header,
then ``header["nbytes"]`` raw bytes (no pickle, so the method cannot inject
objects into the parent).
"""

from __future__ import annotations

import importlib.util
import json
import os
import struct
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError
        buf += chunk
    return bytes(buf)


def recv(stream) -> tuple[dict, bytes]:
    (n,) = struct.unpack(">I", read_exact(stream, 4))
    header = json.loads(read_exact(stream, n).decode("utf-8"))
    return header, read_exact(stream, int(header.get("nbytes", 0)))


def send(stream, header: dict, payload: bytes = b"") -> None:
    header = dict(header, nbytes=len(payload))
    data = json.dumps(header).encode("utf-8")
    stream.write(struct.pack(">I", len(data)) + data)
    if payload:
        stream.write(payload)
    stream.flush()


def load_source_images(source_dir: str):
    import numpy as np
    import torch
    from PIL import Image

    images = []
    for path in sorted(Path(source_dir).glob("*.JPEG")):
        img = Image.open(path).convert("RGB")
        w, h = img.size
        scale = 256 / min(w, h)
        img = img.resize((max(256, round(w * scale)), max(256, round(h * scale))), Image.BILINEAR)
        w, h = img.size
        left, top = (w - 224) // 2, (h - 224) // 2
        img = img.crop((left, top, left + 224, top + 224))
        images.append(np.asarray(img, dtype=np.uint8).transpose(2, 0, 1))
    return torch.from_numpy(np.stack(images))


def main() -> None:
    fd_in, fd_out = int(sys.argv[1]), int(sys.argv[2])
    rin = os.fdopen(fd_in, "rb")
    wout = os.fdopen(fd_out, "wb")
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    try:
        init, _ = recv(rin)
        spec = init["spec"]
        import numpy as np
        import torch
        from torch.utils.flop_counter import FlopCounterMode

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.random.manual_seed(0)

        entry = (ROOT / spec["entry"]).resolve()
        mod_spec = importlib.util.spec_from_file_location(f"submission_{spec['name']}", entry)
        module = importlib.util.module_from_spec(mod_spec)
        sys.modules[mod_spec.name] = module
        mod_spec.loader.exec_module(module)
        factory = getattr(module, spec.get("factory", "build_adapter"))
        ctx = dict(spec["ctx"])
        ctx["source_images"] = load_source_images(spec["source_dir"])
        ctx["device"] = "cuda" if torch.cuda.is_available() else "cpu"
        adapter = factory(ctx, **spec.get("kwargs", {}))
        send(wout, {"type": "ready"})
    except Exception:
        send(wout, {"type": "error", "msg": traceback.format_exc()[-4000:]})
        return

    while True:
        try:
            header, payload = recv(rin)
        except EOFError:
            return
        if header["type"] == "close":
            return
        if header["type"] != "batch":
            continue
        try:
            shape = tuple(header["shape"])
            images = torch.frombuffer(bytearray(payload), dtype=torch.uint8).reshape(shape)
            with FlopCounterMode(display=False) as counter:
                logits = adapter.predict(images)
            fwd = int(counter.get_total_flops())
            # snapshot the predictions before update() can touch them
            out = np.array(torch.as_tensor(logits).detach().float().cpu().numpy(), dtype=np.float32, copy=True)
            with FlopCounterMode(display=False) as counter:
                adapter.update()
            upd = int(counter.get_total_flops())
            send(wout, {"type": "result", "shape": list(out.shape), "fwd_flops": fwd, "upd_flops": upd},
                 out.tobytes())
        except Exception:
            send(wout, {"type": "error", "msg": traceback.format_exc()[-4000:]})
            return


if __name__ == "__main__":
    main()
