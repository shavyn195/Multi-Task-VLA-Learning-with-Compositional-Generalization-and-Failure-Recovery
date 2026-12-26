import subprocess as sp, concurrent.futures as cf, pathlib, hashlib, re, time


def fetch(url, dest, size=None, sha=None):
    if size is None:
        header = sp.check_output(["curl.exe", "-sSI", url]).decode()
        size = int(re.search("x-linked-size: (\\d+)", header, re.I)[1])
        sha = re.search('x-linked-etag: "(.*?)"', header, re.I)[1]
    dst = pathlib.Path(dest)
    chunk = 4 * 1024**2

    def part(i):
        f = pathlib.Path(f"{dest}.{i}")
        n = min(size - i, chunk)
        for j in range(30):
            if f.exists() and f.stat().st_size == n:
                return f
            time.sleep(j)
            sp.run(
                [
                    "curl.exe",
                    "-fsSL",
                    "--max-time",
                    "180",
                    "-r",
                    f"{i}-{i+n-1}",
                    url + f"?chunk={i}&try={j}",
                    "-o",
                    str(f),
                ]
            )
        raise IOError(i)

    with cf.ThreadPoolExecutor(3) as pool, open(dest + ".tmp", "wb") as out:
        for i, f in enumerate(pool.map(part, range(0, size, chunk))):
            out.write(f.read_bytes())
            if i % 10 == 0:
                print(dest, out.tell(), size, flush=True)
    tmp = pathlib.Path(dest + ".tmp")
    with tmp.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == sha
    tmp.replace(dst)
    for i in range(0, size, chunk):
        pathlib.Path(f"{dest}.{i}").unlink()


if __name__ == "__main__":
    fetch(
        "https://huggingface.co/lerobot/smolvla_base/resolve/main/model.safetensors",
        "data/base.safetensors",
    )
