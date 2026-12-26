"""LeRobot ACT, compact encoder for the 8 GB laptop."""

from train import torch, sys, json, Path, batch, H, np, frame
from lerobot.policies.act.modeling_act import ACTConfig, ACTPolicy
from lerobot.configs.types import PolicyFeature, FeatureType

keys = ["observation.images.front", "observation.images.wrist"]


def build():
    inputs = {k: PolicyFeature(FeatureType.VISUAL, (3, 64, 64)) for k in keys}
    inputs["observation.state"] = PolicyFeature(FeatureType.STATE, (8,))
    return ACTPolicy(
        ACTConfig(
            input_features=inputs,
            output_features={"action": PolicyFeature(FeatureType.ACTION, (7,))},
            chunk_size=H,
            n_action_steps=5,
            pretrained_backbone_weights=None,
            dim_model=128,
            dim_feedforward=512,
            n_encoder_layers=2,
            n_vae_encoder_layers=2,
            device="cuda",
            push_to_hub=False,
        )
    ).cuda()


def make(x, s):
    return dict(zip(keys, x.float().div(255).chunk(2, dim=1))) | {
        "observation.state": s
    }


def predictor(out):
    net = build()
    state, mu, sd = torch.load(out / "act.pt", weights_only=True)
    net.load_state_dict(state)
    net.eval()

    @torch.no_grad()
    def infer(ims, s):
        x = torch.tensor(
            np.concatenate(list(map(frame, ims)), 2), device="cuda"
        ).permute(2, 0, 1)[None]
        st = torch.tensor(s, device="cuda", dtype=torch.float32)[None]
        return net.predict_action_chunk(make(x, (st - mu) / sd))[0].cpu().numpy()

    return infer


def train(tag, steps):
    torch.manual_seed(42)
    out = Path("runs") / tag
    split = json.loads((out / "split.json").read_text())
    x, s, a = batch(split["train"])
    vx, vs, va = batch(split["val"])
    mu, sd = s.mean(0), s.std(0).clamp_min(0.01)
    net = build()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
    best = float("inf")
    with (out / "act.md").open("x") as log:
        print("step | MAE | peak MiB\n---|---|---", file=log)
        for step in range(steps + 1):
            if step % 250 == 0 or step == steps:
                with torch.no_grad():
                    net.eval()
                    pred = torch.cat(
                        [
                            net.predict_action_chunk(make(xx, (ss - mu) / sd))
                            for xx, ss in zip(vx.split(32), vs.split(32))
                        ]
                    )
                    err = (pred.flatten(1) - va).abs().mean().item()
                    assert np.isfinite(err)
                    row = f"{step} | {err:.6f} | {torch.cuda.max_memory_allocated()/2**20:.0f}"
                    print(row, file=log, flush=True)
                    print(row, flush=True)
                    if err < best:
                        torch.save((net.state_dict(), mu, sd), out / "act.pt")
                        best = err
            if step == steps:
                break
            net.train()
            j = torch.randint(len(x), (16,), device="cuda")
            b = make(x[j], (s[j] - mu) / sd)
            b.update(
                action=a[j].reshape(-1, H, 7),
                action_is_pad=torch.zeros((len(j), H), device="cuda", dtype=torch.bool),
            )
            loss, _ = net(b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()


if __name__ == "__main__":
    train(sys.argv[1], int(sys.argv[2]))
