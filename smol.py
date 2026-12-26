"""Single-task SmolVLA fine-tuning on LIBERO Parquet demonstrations."""

from train import torch, Path, json, sys, cv2, np, pq
from safetensors.torch import load_file
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, SmolVLAConfig
from lerobot.configs.types import PolicyFeature, FeatureType
from lerobot.utils.constants import OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK
from transformers import AutoTokenizer

H = 10
keys = ["observation.images.camera1", "observation.images.camera2"]


def build(pretrained=True):
    inputs = {k: PolicyFeature(FeatureType.VISUAL, (3, 256, 256)) for k in keys}
    inputs["observation.state"] = PolicyFeature(FeatureType.STATE, (8,))
    cfg = SmolVLAConfig(
        input_features=inputs,
        output_features={"action": PolicyFeature(FeatureType.ACTION, (7,))},
        vlm_model_name="data/vlm",
        load_vlm_weights=False,
        chunk_size=H,
        n_action_steps=5,
        resize_imgs_with_padding=(256, 256),
        device="cuda",
        push_to_hub=False,
    )
    net = SmolVLAPolicy(cfg)
    if pretrained:
        missing, extra = net.load_state_dict(
            load_file("data/base.safetensors"), strict=False
        )
        print("load", missing[:5], extra[:5], flush=True)
        assert not extra and all("lm_head" in k for k in missing)
    tok = AutoTokenizer.from_pretrained("data/vlm")(
        "open the middle drawer of the cabinet\n", return_tensors="pt"
    )
    return net.cuda(), tok.input_ids.cuda()


def make(ims, s, ids, mu, sd):
    t = ids.expand(len(s), -1)
    return {
        keys[0]: ims[:, 0],
        keys[1]: ims[:, 1],
        "observation.state": (s - mu) / sd,
        OBS_LANGUAGE_TOKENS: t,
        OBS_LANGUAGE_ATTENTION_MASK: torch.ones_like(t, dtype=torch.bool),
    }


def predictor(out):
    net, ids = build()
    params, mu, sd = torch.load(out / "smol.pt", weights_only=True)
    net.load_state_dict(params, strict=False)

    @torch.no_grad()
    def infer(ims, s):
        x = (
            torch.tensor(np.stack(ims), device="cuda").permute(0, 3, 1, 2)[None].float()
            / 255
        )
        st = torch.tensor(s, device="cuda", dtype=torch.float32)[None]
        return net.predict_action_chunk(make(x, st, ids, mu, sd))[0].cpu().numpy()

    return infer


def train(tag, steps):
    torch.manual_seed(42)
    out = Path("runs") / tag
    split = json.loads((out / "split.json").read_text())
    net, ids = build()

    def rows(paths):
        data = []
        for p in paths:
            r = pq.read_table(p).to_pydict()
            assert set(r["task_index"]) == {19}
            for i in range(len(r["state"]) - H + 1):
                data.append(
                    (
                        r["image"][i]["bytes"],
                        r["wrist_image"][i]["bytes"],
                        r["state"][i],
                        r["actions"][i : i + H],
                    )
                )
        return data

    tr, va = rows(split["train"]), rows(split["val"])
    s = torch.tensor([r[2] for r in tr], device="cuda")
    mu, sd = s.mean(0), s.std(0).clamp_min(0.01)

    def batch(items):
        x = np.stack(
            [
                [
                    cv2.imdecode(np.frombuffer(k, np.uint8), 1)[:, :, ::-1]
                    for k in row[:2]
                ]
                for row in items
            ]
        )
        ims = torch.tensor(x, device="cuda").permute(0, 1, 4, 2, 3).float() / 255
        st = torch.tensor([r[2] for r in items], device="cuda")
        return make(ims, st, ids, mu, sd), torch.tensor(
            [r[3] for r in items], device="cuda"
        )

    params = {k: p for k, p in net.named_parameters() if p.requires_grad}
    print("trainable", sum(p.numel() for p in params.values()), flush=True)
    opt = torch.optim.AdamW(params.values(), lr=1e-4, foreach=False)
    rng = np.random.default_rng(42)
    val = [batch([va[i]]) for i in np.linspace(0, len(va) - 1, 16, dtype=int)]
    best = float("inf")
    with (out / "smol.md").open("x") as log:
        print("step | 16-window MAE | peak MiB\n---|---|---", file=log)
        for step in range(steps + 1):
            if step % 500 == 0 or step == steps:
                with torch.no_grad(), torch.random.fork_rng(devices=[0]):
                    torch.manual_seed(123)
                    net.eval()
                    err = np.mean(
                        [
                            (net.predict_action_chunk(b.copy()) - a).abs().mean().item()
                            for b, a in val
                        ]
                    )
                    assert np.isfinite(err)
                    row = f"{step} | {err:.6f} | {torch.cuda.max_memory_allocated()/2**20:.0f}"
                    print(row, file=log, flush=True)
                    print(row, flush=True)
                    if err < best:
                        best = err
                        torch.save(
                            ({k: v.detach() for k, v in params.items()}, mu, sd),
                            out / "smol.tmp",
                        )
                        (out / "smol.tmp").replace(out / "smol.pt")
            if step == steps:
                break
            net.train()
            opt.zero_grad(set_to_none=True)
            for _ in range(2):
                b, a = batch([tr[rng.integers(len(tr))]])
                b["action"] = a
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, _ = net(b)
                (loss / 2).backward()
            torch.nn.utils.clip_grad_norm_(
                params.values(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            if step % 50 == 0:
                print("step", step + 1, loss.item(), flush=True)


if __name__ == "__main__":
    train(sys.argv[1], int(sys.argv[2]))
