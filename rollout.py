import os, sys, yaml
from pathlib import Path
from train import torch, Policy, frame, np, cv2
import imageio.v2 as imageio

root = Path("D:/Programe_Env/vla4060/LIBERO").resolve()
sys.path.insert(0, str(root))
base = root / "libero/libero"
os.environ["LIBERO_CONFIG_PATH"] = str(Path("runs").resolve())
cfg = {k: str(base / k) for k in ("assets", "bddl_files", "init_states")}
cfg.update(
    benchmark_root=str(base),
    datasets=str(Path("data").resolve()),
    init_states=str(base / "init_files"),
)
Path("runs/config.yaml").write_text(yaml.safe_dump(cfg))
from libero.libero.envs import OffScreenRenderEnv
from robosuite.utils.transform_utils import quat2axisangle

task = "libero_goal/open_the_middle_drawer_of_the_cabinet"


def obs(o):
    images = [o[k + "_image"][::-1, ::-1] for k in ("agentview", "robot0_eye_in_hand")]
    s = np.concatenate(
        [
            o["robot0_eef_pos"],
            quat2axisangle(o["robot0_eef_quat"].copy()),
            o["robot0_gripper_qpos"],
        ]
    )
    return images, s


def run(tag, mode, count, execute=5, start=0):
    torch.manual_seed(42)
    np.random.seed(42)
    out = Path("runs") / tag
    if mode in ("flow", "bc"):
        state, mu, std, step = torch.load(out / (mode + ".pt"), weights_only=True)
        net = Policy(mode == "flow").cuda().eval()
        net.load_state_dict(state)

        def predict(ims, s):
            x = torch.tensor(
                np.concatenate(list(map(frame, ims)), 2), device="cuda"
            ).permute(2, 0, 1)[None]
            st = torch.tensor(s, device="cuda", dtype=torch.float32)[None]
            return net.sample(net.context(x, (st - mu) / std)).view(-1, 7).cpu().numpy()

    elif mode == "act":
        from act import predictor

        predict = predictor(out)
    elif mode == "smol":
        from smol import predictor

        predict = predictor(out)
    assert mode in ("idle", "flow", "bc", "act", "smol") and 1 <= execute <= 10
    assert 0 <= start < start + count <= 50
    label = mode if execute == 5 and start == 0 else f"{mode}-k{execute}-s{start}"
    states = torch.load(
        base / "init_files" / (task + ".pruned_init"), weights_only=False
    )
    env = OffScreenRenderEnv(
        bddl_file_name=str(base / "bddl_files" / (task + ".bddl")),
        camera_heights=256,
        camera_widths=256,
    )
    env.seed(42)
    try:
        with (out / (label + ".csv")).open("w") as log:
            print("init,success,steps", file=log)
            for i in range(start, start + count):
                env.reset()
                env.set_init_state(states[i])
                for _ in range(10):
                    o, *_ = env.step([0.0] * 6 + [-1.0])
                video = []
                for j in range(220):
                    ims, s = obs(o)
                    video.append(np.hstack(ims))
                    if mode == "idle":
                        a = [0.0] * 6 + [-1.0]
                    else:
                        if j % execute == 0:
                            chunk = predict(ims, s)
                        a = chunk[j % execute].clip(-1, 1).copy()
                        a[-1] = 1 if a[-1] > 0 else -1
                    o, _, done, _ = env.step(a)
                    if env.check_success():
                        break
                row = f"{i},{int(env.check_success())},{j+1}"
                print(row, flush=True)
                print(row, file=log, flush=True)
                if i == start or env.check_success():
                    imageio.mimsave(out / f"{label}-{i}.mp4", video, fps=20)
    finally:
        env.close()


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], *map(int, sys.argv[3:]))
