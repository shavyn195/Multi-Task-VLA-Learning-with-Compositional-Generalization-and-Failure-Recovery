"""Rebuild the development report only from completed, matched rollouts."""

import csv, json, math, shutil, statistics, sys
from pathlib import Path

src = Path("runs") / sys.argv[1]
dst = Path("docs/results")
dst.mkdir(exist_ok=True)
split = json.loads((src / "split.json").read_text())
assert set(split["train"]).isdisjoint(split["val"])
assert all(Path(k).exists() for k in split["train"] + split["val"])
lines = [
    "# LIBERO 抽屉闭环开发集",
    "",
    "每行使用相同的 0–9 号初态，最多 220 步。区间为二项比例 Wilson 95% 区间，仅作小样本不确定性提示。单独复跑不纳入汇总。",
    "",
    "|运行|成功|95% 区间|成功平均步数|",
    "|---|---|---|---|",
]
for p in sorted(src.glob("*.csv")):
    with p.open() as f:
        rows = list(csv.DictReader(f))
    if [int(r["init"]) for r in rows] != list(range(10)):
        continue
    assert all(r["success"] in ("0", "1") and 1 <= int(r["steps"]) <= 220 for r in rows)
    steps = [int(r["steps"]) for r in rows if r["success"] == "1"]
    n = len(rows)
    k = len(steps)
    z = 1.96
    center = (k + z * z / 2) / (n + z * z)
    half = z * math.sqrt(k * (1 - k / n) + z * z / 4) / (n + z * z)
    mean = f"{statistics.mean(steps):.1f}" if steps else "—"
    lines.append(
        f"|[{p.stem}]({p.name})|{k}/{n}|{max(0,center-half):.1%} – {min(1,center+half):.1%}|{mean}|"
    )
    shutil.copyfile(p, dst / p.name)
for p in [src / "split.json", *src.glob("*.md")]:
    shutil.copyfile(p, dst / p.name)
(dst / "README.md").write_text("\n".join(lines) + "\n", encoding="utf8")
