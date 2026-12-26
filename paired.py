import csv, shutil
from pathlib import Path

out = Path("docs/results")


def read(k):
    p = Path(f"runs/drawer22/act-k{k}-s10.csv")
    with p.open() as f:
        rows = list(csv.DictReader(f))
    assert [int(r["init"]) for r in rows] == list(range(10, 30))
    shutil.copyfile(p, out / p.name)
    return {int(r["init"]) for r in rows if int(r["success"]) == 1}


a, b = read(2), read(5)
(out / "paired.md").write_text(
    f"""# ACT 追加闭环

使用相同的 10 至 29 号初态和同一份 ACT 权重，共 20 对。成功由 LIBERO 判定。

|执行步长|成功|
|---|---|
|[2](act-k2-s10.csv)|{len(a)}/20|
|[5](act-k5-s10.csv)|{len(b)}/20|

两种设置都成功 {len(a&b)} 次，仅 2 步成功 {len(a-b)} 次，仅 5 步成功 {len(b-a)} 次，均未成功 {20-len(a|b)} 次。新初态与原评测编号不重叠，不能排除与专家演示重叠。
""",
    encoding="utf8",
)
