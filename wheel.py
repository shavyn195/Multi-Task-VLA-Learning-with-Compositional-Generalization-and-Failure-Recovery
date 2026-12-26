from fetch import *
import json

meta = json.loads(
    sp.check_output(
        [
            "curl.exe",
            "-fsSL",
            "--retry",
            "5",
            "https://pypi.org/pypi/robosuite/1.4.1/json",
        ]
    )
)
r = next(x for x in meta["urls"] if x["filename"].endswith("whl"))
fetch(r["url"], "data/" + r["filename"], r["size"], r["digests"]["sha256"])
