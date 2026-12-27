"""Local PI05 NF4 + rank-8 action expert adapters. Run from repository root."""

import sys, json, time, argparse
from pathlib import Path

sys.path[:0] = [
    "D:/Programe_Env/pi05/transformers-fix-lerobot_openpi/src",
    "D:/Programe_Env/pi05/transformers-probe/src",
]
sys.modules["flash_attn"] = None
import torch, bitsandbytes as bnb, cv2, numpy as np, sentencepiece, pyarrow.parquet as pq
from torch import nn
from accelerate import init_empty_weights
from safetensors import safe_open
from lerobot.policies.pi05.modeling_pi05 import PI05Config, PI05Pytorch

root = Path("data/pi05")
ap = argparse.ArgumentParser()
ap.add_argument("--random", action="store_true")
ap.add_argument("--steps", type=int, default=2)
ap.add_argument("--rollout", action="store_true")
args = ap.parse_args()
torch.manual_seed(42)
bf = torch.bfloat16


class Adapter(nn.Module):
    def __init__(self, w, tune):
        super().__init__()
        out, inp = w.shape
        self.base = bnb.nn.Linear4bit(
            inp, out, bias=False, compute_dtype=bf, quant_type="nf4", device="meta"
        )
        self.base.weight = bnb.nn.Params4bit(
            w.contiguous(),
            requires_grad=False,
            quant_type="nf4",
            compress_statistics=True,
        ).cuda()
        self.base.quant_state = self.base.weight.quant_state
        self.register_buffer("weight", torch.empty(0, dtype=bf, device="cuda"))
        if tune:
            self.a = nn.Linear(inp, 8, bias=False, device="cuda")
            self.b = nn.Linear(8, out, bias=False, device="cuda")
            nn.init.zeros_(self.b.weight)

    def forward(self, x):
        y = self.base(x.to(bf))
        if hasattr(self, "a"):
            y = y + (2 * self.b(self.a(x.float()))).to(bf)
        return y


with init_empty_weights():
    m = PI05Pytorch(
        PI05Config(device="cuda", dtype="bfloat16", chunk_size=10, n_action_steps=10)
    )
for lm in (m.paligemma_with_expert.paligemma, m.paligemma_with_expert.gemma_expert):
    lm.lm_head = nn.Identity()
file = root / ("0" if args.random and (root / "0").exists() else "model.safetensors")
with file.open("rb") as f:
    header = json.loads(f.read(int.from_bytes(f.read(8), "little")))


def key(n):
    return n.replace("model.language_model.embed_tokens.weight", "lm_head.weight")


for n, p in m.named_parameters():
    assert list(p.shape) == header[key(n)]["shape"], n
print("shapes OK", args, torch.cuda.get_device_name())
if not args.random:
    sf = safe_open(str(file), framework="pt")
for n, p in list(m.named_parameters()):
    path, attr = n.rsplit(".", 1)
    layer = m.get_submodule(path)
    quant = (
        isinstance(layer, nn.Linear)
        and (".self_attn." in path or ".mlp." in path)
        and "vision_tower" not in path
    )
    if args.random:
        w = torch.empty(p.shape, device="cuda", dtype=p.dtype).normal_(std=0.01)
    else:
        w = sf.get_tensor(key(n)).to(dtype=p.dtype, device="cuda")
    if quant:
        parent, name = path.rsplit(".", 1)
        setattr(
            m.get_submodule(parent),
            name,
            Adapter(w, "gemma_expert" in path and name in ("q_proj", "v_proj")),
        )
    else:
        setattr(layer, attr, nn.Parameter(w, requires_grad=False))
del w
m.cuda().train()
train = {n: p for n, p in m.named_parameters() if p.requires_grad}
print(
    "params",
    sum(p.numel() for p in train.values()),
    "NF4",
    sum(isinstance(l, Adapter) for l in m.modules()),
)
opt = torch.optim.AdamW(train.values(), lr=1e-4, weight_decay=0)
tok = sentencepiece.SentencePieceProcessor(model_file=str(root / "tokenizer.model"))
split = json.load(open("runs/drawer22/split.json"))
rows = [pq.read_table(p).to_pydict() for p in split["train"]]


def stats(k):
    lo, hi = np.quantile(
        np.concatenate([np.array(r[k]) for r in rows]), [0.01, 0.99], axis=0
    )
    return lambda x: np.clip(
        (np.asarray(x) - lo) * 2 / np.maximum(hi - lo, 1e-5) - 1, -1, 1
    )


state, action = stats("state"), stats("actions")


def batch(r, i):
    imgs = []
    for k in ("image", "wrist_image"):
        im = cv2.imdecode(np.frombuffer(r[k][i]["bytes"], np.uint8), 1)
        imgs.append(
            torch.tensor(
                cv2.resize(im, (224, 224))[:, :, ::-1].copy(), device="cuda"
            ).permute(2, 0, 1)[None]
            / 127.5
            - 1
        )
    a = torch.zeros(1, 10, 32, device="cuda")
    a[0, :, :7] = torch.tensor(action(r["actions"][i : i + 10]))
    return (*inputs(imgs, r["state"][i]), a)


def inputs(imgs, s):
    st = state(s)
    bins = np.digitize(np.pad(st, (0, 32 - len(st))), np.linspace(-1, 1, 257)[:-1]) - 1
    prompt = (
        "Task: open the middle drawer of the cabinet, State: "
        + " ".join(map(str, bins))
        + ";\nAction: "
    )
    ids = torch.tensor([tok.encode(prompt, add_bos=True)], device="cuda")
    return imgs, [torch.ones(1, dtype=torch.bool, device="cuda")] * 2, ids, ids != 0


rng = np.random.default_rng(42)
start = time.time()
for j in range(args.steps):
    r = rows[rng.integers(len(rows))]
    b = batch(r, rng.integers(len(r["state"]) - 9))
    opt.zero_grad(set_to_none=True)
    loss = m(*b)[..., :7].mean()
    loss.backward()
    g = nn.utils.clip_grad_norm_(list(train.values()), 1, error_if_nonfinite=True)
    v = next(p for n, p in train.items() if n.endswith(".b.weight"))
    old = v.detach().clone()
    opt.step()
    delta = (v.detach() - old).abs().max().item()
    assert delta > 0 and torch.isfinite(loss)
    print(
        j + 1,
        loss.item(),
        g.item(),
        delta,
        torch.cuda.max_memory_allocated() // 2**20,
        torch.cuda.max_memory_reserved() // 2**20,
        time.time() - start,
    )
out = "runs/pi05-" + ("random" if args.random else "base") + ".pt"
torch.save({n: p.detach().cpu() for n, p in train.items()}, out)
assert all(
    torch.equal(train[n].cpu(), v)
    for n, v in torch.load(out, weights_only=True).items()
)
print("adapter verified", out)


if args.rollout:
    from rollout import OffScreenRenderEnv, base, task, obs

    lo, hi = np.quantile(
        np.concatenate([np.asarray(r["actions"]) for r in rows]), [0.01, 0.99], axis=0
    )
    m.eval()
    states = torch.load(
        base / "init_files" / (task + ".pruned_init"), weights_only=False
    )
    env = OffScreenRenderEnv(
        bddl_file_name=str(base / "bddl_files" / (task + ".bddl")),
        camera_heights=256,
        camera_widths=256,
    )
    try:
        env.seed(42)
        env.reset()
        env.set_init_state(states[0])
        for _ in range(10):
            o, *_ = env.step([0.0] * 6 + [-1.0])
        with torch.inference_mode():
            for j in range(220):
                if j % 5 == 0:
                    ims, s = obs(o)
                    imgs = [
                        torch.tensor(cv2.resize(im, (224, 224)), device="cuda").permute(
                            2, 0, 1
                        )[None]
                        / 127.5
                        - 1
                        for im in ims
                    ]
                    pred = (
                        m.sample_actions(*inputs(imgs, s))[0, :, :7]
                        .float()
                        .cpu()
                        .numpy()
                    )
                    assert np.isfinite(pred).all()
                    chunk = lo + (pred + 1) * (hi - lo) / 2
                    print("sample", j, chunk[0])
                a = chunk[j % 5].clip(-1, 1)
                a[-1] = 1 if a[-1] > 0 else -1
                o, *_ = env.step(a)
                if env.check_success():
                    break
            print("rollout init=0", j + 1, env.check_success())
    finally:
        env.close()
