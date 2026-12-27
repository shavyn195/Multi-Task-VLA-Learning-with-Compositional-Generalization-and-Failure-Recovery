"""Paired LIBERO inference sweep. Results are atomically stored per episode."""

import os, time, hashlib, json, sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
from rollout import obs, task, base, OffScreenRenderEnv, torch, np, imageio
from smol import build, make
from distill import adapter, features

out = Path("runs/round2")
out.mkdir(exist_ok=True)
ckpt = Path("runs/drawer22/smol.pt")
digest = "76463fc44f36dd81c5cf2ba43269713cf54a02efba1b0d339f717ea1577cb691"


def noise_for(mode, z, prev, k):
    if prev is None:
        return z
    if mode == "fixed":
        return prev
    if mode in ("reuse", "both"):
        z[:, : 10 - k] = prev[:, k:]
    return z


def plan(mode, a, prev, k, default):
    gap = None
    if prev is not None and k < 10:
        gap = float(np.abs(a[: 10 - k, :6] - prev[k:, :6]).mean())
        if mode in ("blend", "both", "combined"):
            a[: 10 - k, :6] = (a[: 10 - k, :6] + prev[k:, :6]) / 2
    if mode == "dynamic":
        default = 5 if np.linalg.norm(a[:, :3], axis=1).mean() < 0.3 else 10
    if mode == "turn":
        default = (
            5 if np.max(np.linalg.norm(np.diff(a[:, :3], axis=0), axis=1)) > 0.5 else 10
        )
    return a, default, gap


def load():
    with ckpt.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == digest
    net, ids = build()
    params, mu, sd = torch.load(ckpt, weights_only=True)
    assert set(params) == {k for k, p in net.named_parameters() if p.requires_grad}
    net.load_state_dict(params, strict=False)
    return net.eval(), ids, mu, sd


def inputs(o, ids, mu, sd):
    ims, s = obs(o)
    x = (
        torch.tensor(np.stack(ims), device="cuda").permute(0, 3, 1, 2)[None].float()
        / 255
    )
    st = torch.tensor(s, device="cuda", dtype=torch.float32)[None]
    return make(x, st, ids, mu, sd)


@torch.no_grad()
def run(configs, indices, noise_base=42000):
    torch.manual_seed(42)
    np.random.seed(42)
    net, ids, mu, sd = load()
    states = torch.load(
        base / "init_files" / (task + ".pruned_init"), weights_only=False
    )
    env = OffScreenRenderEnv(
        bddl_file_name=str(base / "bddl_files" / (task + ".bddl")),
        camera_heights=256,
        camera_widths=256,
    )
    warm = set()
    try:
        for name in configs:
            mode, n, h = name.split("-")
            n, h = int(n), int(h)
            assert mode in (
                "iid",
                "fixed",
                "reuse",
                "blend",
                "both",
                "dynamic",
                "turn",
                "student",
                "combined",
            )
            net.model.config.num_steps = n
            if mode in ("student", "combined"):
                correct = adapter().cuda().eval()
                correct.load_state_dict(
                    torch.load(out / "student.pt", weights_only=True)
                )
            for i in indices:
                dest = out / f"{name}_{i:02}.json"
                if dest.exists():
                    continue
                seed = 42000 + i
                env.seed(seed)
                np.random.seed(seed)
                net.reset()
                env.reset()
                env.set_init_state(states[i])
                for _ in range(10):
                    o, *_ = env.step([0.0] * 6 + [-1.0])
                if n not in warm:
                    for _ in range(3):
                        net.predict_action_chunk(inputs(o, ids, mu, sd))
                    torch.cuda.synchronize()
                    net.reset()
                    warm.add(n)
                g = torch.Generator(device="cuda").manual_seed(noise_base + i)
                prev = z = None
                left = k = 0
                lat, ks, gaps, actions, video = [], [], [], [], []
                start = time.perf_counter()
                for j in range(220):
                    video.append(np.hstack(obs(o)[0]))
                    if not left:
                        t = time.perf_counter()
                        fresh = torch.randn(1, 10, 32, device="cuda", generator=g)
                        z = noise_for(mode, fresh, z, k)
                        b = inputs(o, ids, mu, sd)
                        pred = net.predict_action_chunk(b.copy(), noise=z)
                        if mode in ("student", "combined"):
                            pred = pred + correct(features(pred, z, b))
                        a = pred[0].cpu().numpy()
                        assert np.isfinite(a).all()
                        a, k, gap = plan(mode, a, prev, k, h)
                        if gap is not None:
                            gaps.append(gap)
                        prev = a
                        left = k
                        ks.append(k)
                        lat.append((time.perf_counter() - t) * 1000)
                    act = a[k - left].clip(-1, 1).copy()
                    act[-1] = 1 if act[-1] > 0 else -1
                    actions.append(act)
                    left -= 1
                    o, *_ = env.step(act)
                    if env.check_success():
                        break
                row = dict(
                    name=name,
                    init=i,
                    seed=seed,
                    noise_seed=noise_base + i,
                    success=int(env.check_success()),
                    steps=j + 1,
                    seconds=time.perf_counter() - start,
                    ms=lat,
                    horizons=ks,
                    gaps=gaps,
                    delta=(
                        float(np.abs(np.diff(actions, axis=0)[:, :6]).mean())
                        if j
                        else 0
                    ),
                )
                if row["success"] and not (out / f"{name}.mp4").exists():
                    imageio.mimsave(out / f"{name}.mp4", video, fps=20)
                dest.with_suffix(".tmp").write_text(json.dumps(row))
                dest.with_suffix(".tmp").replace(dest)
                print(
                    name,
                    i,
                    row["success"],
                    j + 1,
                    round(float(np.median(lat)), 1),
                    flush=True,
                )
    finally:
        env.close()


grid = [f"iid-{n}-10" for n in (10, 8, 5, 4, 2, 1)]
grid += [
    f"{m}-10-{k}" for k in (5, 2) for m in ("iid", "fixed", "reuse", "blend", "both")
]
grid += ["dynamic-10-10", "turn-10-10"]
if __name__ == "__main__":
    if len(sys.argv) == 1:
        run(grid, range(10))
    else:
        run(sys.argv[3:], range(int(sys.argv[1]), int(sys.argv[2])))
