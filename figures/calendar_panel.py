import csv
from calendar import monthrange
from collections import Counter
from datetime import date

from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle

FAST = "Fast-TLO-v2"
BASE = ["Plain-k-medoids", "Random-init-k-medoids", "Sinkhorn-SR"]
LABEL = ["轨迹距离 k-medoids", "随机初始化 k-medoids", "Sinkhorn-SR"]
TOL = 1e-8


def classify(delta, cover):
    if delta > TOL and cover >= -TOL:
        return 1 + sum(delta >= threshold for threshold in (2, 5, 10))
    if delta < -TOL and cover <= TOL:
        return -1
    return 0


PAL = {1: "#F0D6CC", 2: "#D9A99A", 3: "#C47F6E", 4: "#A65043", -1: "#7396AC", 0: "#D7D9DC"}


def draw_calendar(fig, axes, label, heights, title, eng, scores_file):
    with scores_file.open(encoding="utf-8-sig", newline="") as file:
        scores = {}
        for row in csv.DictReader(file):
            key = (date.fromisoformat(row["day"]), row["method"])
            assert key not in scores and row["seed"] == "20260326" and row["raw_N"] == "100"
            scores[key] = row
    dates = sorted({day for day, method in scores})
    assert len(dates) == 354 and len(scores) == 4 * 354 and all(d.year == 2025 for d in dates)
    cats = {}
    counts = {m: Counter() for m in BASE}
    for day in dates:
        fast = scores[day, FAST]
        for method in BASE:
            base = scores[day, method]
            delta = float(base["proxy_gap_pct"]) - float(fast["proxy_gap_pct"])
            assert abs(delta - float(base["baseline_minus_proposed_pp"])) <= TOL
            diff = float(fast["identical_tail_coverage_pct"]) - float(
                base["identical_tail_coverage_pct"]
            )
            cat = classify(delta, diff)
            cats[day, method] = cat
            counts[method][cat] += 1
    w, h = heights
    ax = axes(fig, 0, 0, w, h)
    ax.set(xlim=(0, w), ylim=(h, 0))
    ax.axis("off")
    left, spacing, pitch = 10.0, 45.2, 1.36
    width, height = 1.29, 2.52
    top = 84.3
    title(fig, 2.3, top, "c", "Daily joint dominance" if eng else "逐日联合占优")
    rate = "Joint dominance" if eng else "占优率"
    rate += "    " + "   ·   ".join(
        f"B{i + 1}  {sum(counts[m][k] for k in range(1, 5)) / len(dates):.1%}"
        for i, m in enumerate(BASE)
    )
    label(fig, 187.6, top, rate, 7.3, ha="right")
    patches = {k: [] for k in [*PAL, None]}
    marks = []
    comparator_centres = []
    for block in range(3):
        y0 = top + 5 + block * 18.6
        for i in range(3):
            label(fig, left - 2, y0 + 6.6 + 3.07 * i + height / 2, f"B{i + 1}", 7, ha="right")
        for col in range(4):
            month = 4 * block + col + 1
            last = monthrange(2025, month)[1]
            x0 = left + spacing * col
            month_label = date(2025, month, 1).strftime("%b") if eng else f"{month} 月"
            label(fig, x0, y0, month_label, 7.4, weight="bold")
            for daynum in [1, 15, last]:
                xpos = x0 + (daynum - 1) * pitch + width / 2
                label(fig, xpos, y0 + 3.55, str(daynum), 7.0, ha="center", color="#55595B")
            for daynum in range(1, last + 1):
                x = x0 + (daynum - 1) * pitch
                for i, m in enumerate(BASE):
                    state = cats.get((date(2025, month, daynum), m))
                    y = y0 + 6.6 + 3.07 * i
                    patches[state].append(Rectangle((x, y), width, height))
                    if state == 0:
                        marks.append((x + width / 2, y + height / 2))
                    if state == -1:
                        comparator_centres.append((x + width / 2, y + height / 2))
    assert len(patches[None]) == 33 and sum(map(len, patches.values())) == 1095
    for state, boxes in patches.items():
        ax.add_collection(
            PatchCollection(
                boxes,
                facecolor=PAL.get(state, "white"),
                edgecolor="#92979A" if state is None else "none",
                linewidth=0.36,
            )
        )
    assert len(comparator_centres) == sum(counts[m][-1] for m in BASE)
    if comparator_centres:
        ax.scatter(
            *zip(*comparator_centres), s=1.9, marker="o", c="#374650", edgecolors="none", zorder=3
        )
    ax.scatter(*zip(*marks), s=1.25, marker="_", c="#75797C", linewidths=0.42)
    y = h - 3.65
    label(
        fig,
        2.3,
        y,
        "Error reduction on dominant days (pp)" if eng else "占优日误差降幅（百分点）",
        7,
    )
    positions = [49, 62, 75, 91, 104, 137, 164] if eng else [35, 52, 69, 87, 106, 136, 166]
    desc = ["(0, 2)", "[2, 5)", "[5, 10)", "≥10"] + (
        ["Comparator dominates", "Trade-off or tie", "Not evaluated"]
        if eng
        else ["对照方法占优", "权衡或持平", "未评价"]
    )
    for x, state, t in zip(positions, [1, 2, 3, 4, -1, 0, None], desc):
        ax.add_patch(
            Rectangle(
                (x, y - 1),
                2.9,
                2,
                facecolor=PAL.get(state, "white"),
                edgecolor="#92979A" if state is None else "none",
                lw=0.42,
            )
        )
        if state == -1:
            ax.scatter([x + 1.45], [y], s=1.9, marker="o", c="#374650", edgecolors="none", zorder=3)
        if state == 0:
            ax.plot([x + 0.85, x + 2.05], [y, y], color="#75797C", lw=0.5)
        label(fig, x + 3.8, y, t, 7.0)
