"""Pair comparisons by initialization. Do not pool repeated states as independent."""

from pathlib import Path
import csv, json
from scipy.stats import binomtest
import compare_sweep as c


def load(root):
    c.out = Path("runs") / root
    names = sorted({p.stem.split("_")[0] for p in c.out.glob("*_??.json")})
    return {name: r for name in names if (r := c.rows(name, range(30, 50)))}


def main():
    first = load("round2")
    repeat = load("repeat")
    assert len(first) == 11 and len(repeat) == 6
    lines = [
        "# 更换动作噪声后的配对复测",
        "",
        "30–49 号初态与环境种子不变。第一批动作种子为 42000+i，第二批为 93000+i。两批不能当作 40 个独立初态。",
        "",
        "|配置|第二批成功|中位延迟 ms|P95 ms|累计推理秒/回合|相邻动作差|",
        "|---|---|---|---|---|---|",
    ]
    with (c.docs / "repeat.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "name",
                "init",
                "noise_seed",
                "success",
                "steps",
                "calls",
                "total_ms",
                "delta",
            ]
        )
        for k, rs in repeat.items():
            t = c.stats(rs)
            lines.append(
                f"|{k}|{t['wins']}/20|{t['lat']:.1f}|{t['p95']:.1f}|{t['total']:.2f}|{t['delta']:.4f}|"
            )
            for x in rs:
                assert x["noise_seed"] == 93000 + x["init"]
                w.writerow(
                    [
                        k,
                        x["init"],
                        x["noise_seed"],
                        x["success"],
                        x["steps"],
                        len(x["ms"]),
                        sum(x["ms"]),
                        x["delta"],
                    ]
                )
    lines += [
        "",
        "## 同条件比较",
        "",
        "A 独胜和 B 独胜只统计结果不同的初态。双侧精确 McNemar 检验，未校正多重比较。",
        "",
        "|批次|A|B|A 独胜|B 独胜|p|",
        "|---|---|---|---|---|---|",
    ]
    for label, table in [("第一批", first), ("第二批", repeat)]:
        for a, b in [
            ("iid-8-10", "iid-10-10"),
            ("blend-10-5", "iid-10-5"),
            ("blend-8-5", "iid-8-5"),
            ("blend-8-5", "iid-8-10"),
            ("student-2-10", "iid-2-10"),
            ("blend-2-5", "iid-2-5"),
            ("combined-2-5", "blend-2-5"),
        ]:
            if a not in table or b not in table:
                continue
            d = [u["success"] - v["success"] for u, v in zip(table[a], table[b])]
            w, l = d.count(1), d.count(-1)
            p = binomtest(w, w + l).pvalue if w + l else 1.0
            lines.append(f"|{label}|{a}|{b}|{w}|{l}|{p:.4f}|")
    (c.docs / "repeat.md").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
