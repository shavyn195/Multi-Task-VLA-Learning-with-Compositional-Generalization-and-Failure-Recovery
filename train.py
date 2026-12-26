from pathlib import Path
import torch, numpy as np, cv2, pyarrow.parquet as pq, json, sys, time
from torch import nn

H = 10


def frame(rgb):
    return cv2.resize(rgb, (64, 64), interpolation=cv2.INTER_AREA)


def episode(p):
    r = pq.read_table(p).to_pydict()
    assert set(r["task_index"]) == {19}

    def images(k):
        return np.stack(
            [
                frame(cv2.imdecode(np.frombuffer(i["bytes"], np.uint8), 1)[:, :, ::-1])
                for i in r[k]
            ]
        )

    x = np.concatenate([images("image"), images("wrist_image")], -1)
    s = np.asarray(r["state"], np.float32)
    a = np.asarray(r["actions"], np.float32)
    assert a.shape == (len(x), 7) and s.shape == (len(x), 8)
    idx = np.arange(len(x) - H + 1)
    return x[idx], s[idx], a[idx[:, None] + np.arange(H)]


def batch(paths):
    x, s, a = [
        torch.from_numpy(np.concatenate(v)).cuda()
        for v in zip(*(episode(p) for p in paths))
    ]
    return x.permute(0, 3, 1, 2), s, a.flatten(1)


class Policy(nn.Module):
    def __init__(self, flow):
        super().__init__()
        self.flow = flow
        self.enc = nn.Sequential(
            nn.Conv2d(6, 32, 5, 2, 2),
            nn.SiLU(),
            nn.Conv2d(32, 64, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(64, 64, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(64, 64, 3, 2, 1),
            nn.Flatten(),
            nn.Linear(1024, 128),
            nn.LayerNorm(128),
        )
        self.head = nn.Sequential(
            nn.Linear(136 + (H * 7 + 1 if flow else 0), 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, H * 7),
        )

    def context(self, x, s):
        return torch.cat([self.enc(x.float() / 255 - 0.5), s], 1)

    def loss(self, c, a):
        if not self.flow:
            return (self.head(c) - a).square().mean()
        z = torch.randn_like(a)
        t = torch.rand_like(z[:, :1])
        return (self.head(torch.cat([c, z.lerp(a, t), t], 1)) - (a - z)).square().mean()

    @torch.no_grad()
    def sample(self, c, n=10):
        if not self.flow:
            return self.head(c)
        z = torch.randn(len(c), H * 7, device=c.device)
        for i in range(n):
            z += self.head(torch.cat([c, z, torch.full_like(z[:, :1], i / n)], 1)) / n
        return z


def train(tag, steps):
    paths = sorted(Path("data").glob("*.parquet"))
    if len(sys.argv) > 3:
        split = json.loads(Path(sys.argv[3]).read_text())
        paths = sorted(
            Path(p.replace(chr(92), "/")) for p in split["train"] + split["val"]
        )
        assert len(set(paths)) == len(paths)
    assert len(paths) >= 4
    out = Path("runs") / tag
    out.mkdir(exist_ok=False)
    val = paths[::5]
    tr = [p for p in paths if p not in val]
    assert not set(tr) & set(val)
    (out / "split.json").write_text(
        json.dumps(
            dict(
                train=list(map(str, tr)), val=list(map(str, val)), seed=42, steps=steps
            )
        )
    )
    x, s, a = batch(tr)
    vx, vs, va = batch(val)
    mu, std = s.mean(0), s.std(0).clamp_min(0.01)
    print(len(x), len(vx), torch.cuda.get_device_name(), flush=True)
    with (out / "metrics.md").open("w") as log:

        def record(*v):
            line = " | ".join(map(str, v))
            print(line, flush=True)
            print(line, file=log, flush=True)

        record("model", "step", "val MAE", "elapsed s", "peak MiB")
        record("---", "---", "---", "---", "---")
        record("train mean", 0, round((a.mean(0) - va).abs().mean().item(), 6), 0, 0)
        for mode in ["bc", "flow"]:
            torch.manual_seed(42)
            net = Policy(mode == "flow").cuda()
            opt = torch.optim.AdamW(net.parameters(), lr=0.0005)
            rng = torch.Generator(device="cuda").manual_seed(42)
            start = time.time()
            best = float("inf")
            torch.cuda.reset_peak_memory_stats()
            for i in range(steps + 1):
                if i % 250 == 0 or i == steps:
                    with torch.no_grad(), torch.random.fork_rng(devices=[0]):
                        torch.manual_seed(123)
                        pred = torch.cat(
                            [
                                net.sample(net.context(xx, (ss - mu) / std))
                                for xx, ss in zip(vx.split(128), vs.split(128))
                            ]
                        )
                        err = (pred - va).abs().mean().item()
                        assert np.isfinite(err)
                        record(
                            mode,
                            i,
                            round(err, 6),
                            round(time.time() - start, 1),
                            round(torch.cuda.max_memory_allocated() / 2**20),
                        )
                        if err < best:
                            best = err
                            torch.save(
                                (net.state_dict(), mu, std, i), out / (mode + ".pt")
                            )
                if i == steps:
                    break
                j = torch.randint(len(x), (64,), generator=rng, device="cuda")
                loss = net.loss(net.context(x[j], (s[j] - mu) / std), a[j])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()


if __name__ == "__main__":
    train(sys.argv[1], int(sys.argv[2]))
