"""Two-step output correction, distilled from ten-step matched-noise rollouts."""

import json
import time
import numpy as np
import torch
from torch import nn
from pathlib import Path
import cv2
import pyarrow.parquet as pq


def adapter():
    return nn.Sequential(nn.Linear(47, 64), nn.SiLU(), nn.Linear(64, 7))


def features(a, z, b):
    state = b["observation.state"].unsqueeze(1).expand(-1, 10, -1)
    return torch.cat([a, z, state], dim=-1)


def samples(paths, count, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for p in paths:
        d = pq.read_table(
            p, columns=["image", "wrist_image", "state", "task_index"]
        ).to_pydict()
        assert set(d["task_index"]) == {19}
        rows.extend(zip(d["image"], d["wrist_image"], d["state"]))
    for i in rng.choice(len(rows), count, replace=False):
        r = rows[i]
        yield np.stack(
            [
                cv2.imdecode(np.frombuffer(x["bytes"], np.uint8), 1)[:, :, ::-1]
                for x in r[:2]
            ]
        ), r[2]


def profile(net, b, z):
    # CUDA event pairs enclose the prefix, KV fill and all expert iterations.
    from unittest.mock import patch
    from contextlib import ExitStack

    times = []
    for i in range(24):
        spans = []

        def wrap(fn, label):
            def call(*args, **kwargs):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                    enable_timing=True
                )
                start.record()
                result = fn(*args, **kwargs)
                end.record()
                spans.append((label, start, end))
                return result

            return call

        model = net.model
        with ExitStack() as stack:
            for obj, attr in [
                (model, "embed_prefix"),
                (model, "denoise_step"),
                (model.vlm_with_expert, "forward"),
            ]:
                stack.enter_context(
                    patch.object(obj, attr, wrap(getattr(obj, attr), attr))
                )
            torch.cuda.synchronize()
            t = time.perf_counter()
            net.predict_action_chunk(b.copy(), noise=z).cpu()
            total = 1000 * (time.perf_counter() - t)
        if i < 4:
            continue
        kv = [a.elapsed_time(c) for label, a, c in spans if label == "forward"][0]

        def ms(label):
            return sum(a.elapsed_time(c) for l, a, c in spans if l == label)

        times.append([total, ms("embed_prefix"), kv, ms("denoise_step")])
    return np.median(times, axis=0).tolist()


def train():
    from sweep import load, out, make

    torch.manual_seed(42)
    net, ids, mu, sd = load()
    split = json.loads(Path("runs/drawer22/split.json").read_text())
    assert set(split["train"]).isdisjoint(split["val"])
    tensors = []
    with torch.no_grad():
        for key, count in [("train", 512), ("val", 80)]:
            data = list(samples(split[key], count, 42))
            pairs = []
            for i in range(0, count, 4):
                x, s = zip(*data[i : i + 4])
                x = (
                    torch.tensor(np.stack(x), device="cuda")
                    .permute(0, 1, 4, 2, 3)
                    .float()
                    / 255
                )
                b = make(x, torch.tensor(s, device="cuda"), ids, mu, sd)
                z = torch.randn(4, 10, 32, device="cuda")
                net.model.config.num_steps = 10
                if key == "train" and not i:
                    stats = profile(net, {k: v[:1] for k, v in b.items()}, z[:1])
                teacher = net.predict_action_chunk(b.copy(), noise=z)
                net.model.config.num_steps = 2
                fast = net.predict_action_chunk(b.copy(), noise=z)
                pairs.append((features(fast, z, b), teacher - fast))
                if i % 64 == 0:
                    print(key, i, flush=True)
            tensors.append(tuple(torch.cat(v) for v in zip(*pairs)))
    (x, y), (vx, vy) = tensors
    student = adapter().cuda()
    opt = torch.optim.AdamW(student.parameters(), lr=0.002)
    for i in range(1500):
        j = torch.randint(len(x), (64,), device="cuda")
        loss = (student(x[j]) - y[j]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        before = vy.abs().mean().item()
        after = (student(vx) - vy).abs().mean().item()
    assert np.isfinite([before, after, *stats]).all()
    torch.save(student.state_dict(), out / "student.pt")
    report = dict(
        profile_median_ms=dict(
            zip(["predict_cpu_return", "prefix", "kv", "denoise_total"], stats)
        ),
        before=before,
        after=after,
    )
    (out / "distill.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    train()
