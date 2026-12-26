from pathlib import Path
import json, subprocess, concurrent.futures, time
import pyarrow.parquet as pq

root = "https://huggingface.co/datasets/physical-intelligence/libero/resolve/main/"


def download(path, dest):
    for i in range(12):
        if (
            subprocess.call(
                [
                    "curl.exe",
                    "-fsSL",
                    "--max-time",
                    "480",
                    root + path,
                    "-o",
                    dest + ".tmp",
                ]
            )
            == 0
        ):
            Path(dest + ".tmp").replace(dest)
            return
        time.sleep(2)
    raise RuntimeError(path)


if __name__ == "__main__":
    Path("data").mkdir(exist_ok=True)
    if not Path("data/episodes.jsonl").exists():
        download("meta/episodes.jsonl", "data/episodes.jsonl")

    def episode(row):
        n = row["episode_index"]
        dest = f"data/{n}.parquet"
        if not Path(dest).exists():
            download(f"data/chunk-{n//1000:03}/episode_{n:06}.parquet", dest)
        assert pq.ParquetFile(dest).metadata.num_rows == row["length"]
        print(n, flush=True)

    import sys

    wanted = None
    if len(sys.argv) > 1:
        manifest = json.loads(Path(sys.argv[1]).read_text())
        wanted = {
            int(Path(x.replace(chr(92), "/")).stem)
            for x in manifest["train"] + manifest["val"]
        }
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        list(
            pool.map(
                episode,
                [
                    json.loads(x)
                    for x in Path("data/episodes.jsonl").read_text().splitlines()
                    if "open the middle drawer of the cabinet" in x
                    and (wanted is None or json.loads(x)["episode_index"] in wanted)
                ],
            )
        )
