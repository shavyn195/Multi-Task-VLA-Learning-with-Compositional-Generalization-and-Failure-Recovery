"""Verify that locally cached episodes match the recorded experiment."""

from pathlib import Path
import json, hashlib, sys
import pyarrow.parquet as pq
import numpy as np

root = Path("docs/results")
manifest = json.loads((root / "split.json").read_text())
expected = root / "episodes.sha256"
digests = []
for key in ("train", "val"):
    total = 0
    for name in manifest[key]:
        p = Path(name.replace(chr(92), "/"))
        t = pq.read_table(
            p,
            columns=["episode_index", "frame_index", "task_index", "state", "actions"],
        )
        assert set(t["episode_index"].to_pylist()) == {int(p.stem)}
        assert set(t["task_index"].to_pylist()) == {19}
        np.testing.assert_array_equal(t["frame_index"].to_numpy(), np.arange(len(t)))
        for k in ("state", "actions"):
            assert np.isfinite(t[k].to_pylist()).all()
        total += len(t)
        with p.open("rb") as f:
            digests.append(
                hashlib.file_digest(f, "sha256").hexdigest() + "  " + p.as_posix()
            )
    print(key, total)
result = "\n".join(digests) + "\n"
if "--record" in sys.argv and not expected.exists():
    expected.write_text(result)
assert expected.read_text() == result
print("All checks passed")
