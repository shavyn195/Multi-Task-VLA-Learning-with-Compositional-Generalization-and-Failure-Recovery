from pathlib import Path
import subprocess as sp, concurrent.futures as cf, hashlib, time

root = Path("data/pi05")
root.mkdir(parents=True, exist_ok=True)
if (root / "model.safetensors").exists():
    raise SystemExit(0)
url = "https://huggingface.co/lerobot/pi05_base/resolve/22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0/model.safetensors"
size = 14467165872
chunk = 16 * 1024**2


def part(i):
    f = root / str(i)
    n = min(size - i, chunk)
    for j in range(40):
        if f.exists() and f.stat().st_size == n:
            return
        time.sleep(min(j, 15))
        sp.run(
            [
                "curl.exe",
                "-fsSL",
                "--max-time",
                "240",
                "-r",
                f"{i}-{i+n-1}",
                url + f"?part={i}&j={j}",
                "-o",
                str(f),
            ]
        )
    raise IOError(i)


with cf.ThreadPoolExecutor(6) as pool:
    for j, _ in enumerate(pool.map(part, range(0, size, chunk))):
        if j % 10 == 0:
            print(j, flush=True)
sha = hashlib.sha256()
with (root / "tmp").open("wb") as out:
    for i in range(0, size, chunk):
        b = (root / str(i)).read_bytes()
        out.write(b)
        sha.update(b)
assert (
    sha.hexdigest()
    == "0eb11ca9587678c1d2ef8cf32807c29f8ce53a2bfdfc1aa4a4c96f16fca59b0f"
)
(root / "tmp").replace(root / "model.safetensors")
for i in range(0, size, chunk):
    (root / str(i)).unlink()
