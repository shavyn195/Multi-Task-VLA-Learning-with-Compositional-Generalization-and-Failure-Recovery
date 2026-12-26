from fetch import fetch
import json, subprocess as sp, sys

for pkg in sys.argv[1:]:
    meta = json.loads(
        sp.check_output(
            [
                "curl.exe",
                "-fsSL",
                "--retry",
                "5",
                "https://pypi.org/pypi/" + pkg + "/json",
            ]
        )
    )
    r = next(
        x
        for x in meta["urls"]
        if x["filename"].endswith("win_amd64.whl") and "cp312-" in x["filename"]
    )
    path = "data/" + r["filename"]
    fetch(r["url"], path, r["size"], r["digests"]["sha256"])
    sp.check_call([sys.executable, "-m", "pip", "install", "--no-deps", path])
