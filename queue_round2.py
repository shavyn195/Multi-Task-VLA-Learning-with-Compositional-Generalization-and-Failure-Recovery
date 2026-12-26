"""Run stages serially with one GPU. No development-set result is a final win."""

from pathlib import Path
import subprocess, os, sys, time, json
from compare_sweep import out, report, rows, base


def launch(script, *args):
    for attempt in range(3):
        log = out / f"{script}-{int(time.time())}.log"
        with log.open("w") as f:
            result = subprocess.run(
                [sys.executable, "-u", script + ".py", *map(str, args)],
                stdout=f,
                stderr=subprocess.STDOUT,
            )
        if result.returncode == 0:
            return
        print("retry", script, log, flush=True)
        time.sleep(30)
    raise RuntimeError(log)


if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"] = "1"
    launch("sweep")
    report()
    if not (out / "distill.json").exists():
        launch("distill")
    launch("sweep", 0, 10, "student-2-10")
    report(True)
    choice = json.loads((out / "selection.json").read_text())
    print(choice, flush=True)
    configs = choice["configs"]
    if len(configs) > 1:
        launch("sweep", 30, 50, *configs)
        assert all(rows(k, range(30, 50)) for k in configs)
    report(True)
    print("complete", flush=True)
