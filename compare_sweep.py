"""Predefined screening and paired confirmation. Reads only completed episodes."""

import json, csv, statistics as st, sys
from pathlib import Path
from scipy.stats import binomtest
import numpy as np

out = Path("runs/round2")
docs = Path("docs/round2")
docs.mkdir(exist_ok=True)
base = "iid-10-10"


def rows(name, ids):
    r = []
    for i in ids:
        f = out / f"{name}_{i:02}.json"
        if not f.exists():
            return []
        x = json.loads(f.read_text())
        assert x["init"] == i and x["seed"] == 42000 + i and x["name"] == name
        assert len(x["ms"]) == len(x["horizons"]) and 1 <= x["steps"] <= 220
        assert sum(x["horizons"][:-1]) < x["steps"] <= sum(x["horizons"])
        assert x["success"] in (0, 1) and min(x["ms"]) > 0
        r.append(x)
    return r


def stats(r):
    ms = [v for x in r for v in x["ms"]]
    gaps = [v for x in r for v in x["gaps"]]
    return dict(
        wins=sum(x["success"] for x in r),
        lat=st.median(ms),
        p95=np.percentile(ms, 95),
        total=st.mean(sum(x["ms"]) / 1000 for x in r),
        delta=st.mean(x["delta"] for x in r),
        gap=st.mean(gaps) if gaps else None,
    )


def screen(table):
    b = table[base]
    fast = [
        k
        for k, r in table.items()
        if (k.startswith("iid-") or k.startswith("student-"))
        and k.endswith("-10")
        and r["wins"] >= b["wins"]
        and r["lat"] <= 0.85 * b["lat"]
    ]
    fast = [
        k
        for k in fast
        if not k.startswith("student") or table[k]["wins"] > table["iid-2-10"]["wins"]
    ]
    speed = min(fast, key=lambda k: table[k]["lat"], default=None)
    gains = []
    for k, r in table.items():
        m, n, h = k.split("-")
        ref = f"iid-10-{h}"
        if m in ("student", "iid"):
            continue
        if r["wins"] > max(b["wins"], table[ref]["wins"]):
            gains.append(k)
    quality = min(
        gains, key=lambda k: (-table[k]["wins"], table[k]["total"]), default=None
    )
    return speed, quality


def report(final=False):
    names = sorted({p.stem.split("_")[0] for p in out.glob("*_??.json")})
    for title, ids in [("dev", range(10)), ("confirm", range(30, 50))]:
        groups = {k: r for k in names if (r := rows(k, ids))}
        if not groups:
            continue
        table = {k: stats(v) for k, v in groups.items()}
        with (docs / (title + ".csv")).open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "name",
                    "init",
                    "seed",
                    "success",
                    "steps",
                    "calls",
                    "median_ms",
                    "total_ms",
                    "wall_s",
                    "delta",
                    "gap",
                ]
            )
            for k, rr in groups.items():
                for r in rr:
                    writer.writerow(
                        [
                            k,
                            r["init"],
                            r["seed"],
                            r["success"],
                            r["steps"],
                            len(r["ms"]),
                            st.median(r["ms"]),
                            sum(r["ms"]),
                            r["seconds"],
                            r["delta"],
                            st.mean(r["gaps"]) if r["gaps"] else "",
                        ]
                    )
        lines = [
            "# " + ("筛选集" if title == "dev" else "确认集"),
            "",
            "配置依次为方法、积分次数、默认执行长度。动态策略会缩短执行长度。延迟单位为毫秒，累计推理为每回合均值（秒）。动作差为前六维相邻动作绝对差均值。分歧在融合前计算。只显示已完成的整组。",
            "",
            "|配置|成功|中位延迟|P95|累计推理|动作差|重叠分歧|",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for k, t in table.items():
            gap = "—" if t["gap"] is None else "%.4f" % t["gap"]
            lines.append(
                f"|{k}|{t['wins']}/{len(ids)}|{t['lat']:.1f}|{t['p95']:.1f}|{t['total']:.2f}|{t['delta']:.4f}|{gap}|"
            )
        if final and title == "dev":
            assert len(table) == 19
            speed, quality = screen(table)
            selected = [base]
            if speed:
                selected.append(speed)
            if quality:
                ref = "iid-10-" + quality.split("-")[-1]
                if ref != base:
                    selected.append(ref)
                selected.append(quality)
                if speed == "student-2-10" and quality == "blend-10-5":
                    selected.extend(
                        ["iid-2-5", "student-2-5", "blend-2-5", "combined-2-5"]
                    )
                if speed and not speed.startswith("student"):
                    m, _, h = quality.split("-")
                    selected.append(f"iid-{speed.split('-')[1]}-{h}")
                    selected.append(f"{m}-{speed.split('-')[1]}-{h}")
            selected = list(
                dict.fromkeys(selected + ["iid-2-10", "iid-4-10", "iid-8-10"])
            )
            (out / "selection.json").write_text(
                json.dumps(dict(speed=speed, quality=quality, configs=selected))
            )
            lines += ["", f'效率候选 {speed or "无"}，成功率候选 {quality or "无"}。']
        if title == "confirm" and base in groups:
            choice = json.loads((out / "selection.json").read_text())
            for k in groups:
                if k == base:
                    continue
                changes = [
                    a["success"] - b["success"] for a, b in zip(groups[k], groups[base])
                ]
                w, l = changes.count(1), changes.count(-1)
                p = binomtest(w, w + l).pvalue if w + l else 1.0
                d = table[k]["wins"] - table[base]["wins"]
                ratio = table[k]["lat"] / table[base]["lat"]
                decision = "对照或组合"
                if k == choice["speed"]:
                    decision = "保留" if d >= 0 and ratio <= 0.85 else "不保留"
                if k == choice["quality"]:
                    decision = "保留" if d >= 2 else "不保留"
                lines += [
                    "",
                    f"{k} 对默认配置净增 {d} 次。独有成功 {w} 对，独有失败 {l} 对。双侧精确 McNemar p={p:.4f}，延迟变化 {ratio-1:+.1%}。相对默认组的预设门槛判断为{decision}（最终取舍另见总结）。",
                ]
        (docs / (title + ".md")).write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    report("--select" in sys.argv)
