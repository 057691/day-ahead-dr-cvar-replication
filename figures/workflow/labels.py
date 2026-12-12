PAIRS = {
    "stage-scenarios": (("Scenario", "generation"), ("情景", "生成")),
    "stage-day-ahead": (("Day-ahead", "decisions"), ("日前", "决策")),
    "stage-evaluation": (("Schedule", "evaluation"), ("计划", "评价")),
    "history": (
        ("Historical data and calendar", "Price spread, stress and estimated capacity"),
        ("历史数据与日历", "价差、系统运行压力与估计响应容量"),
    ),
    "matching": (
        ("Gumbel copula rank sampling", "Match historical daily trajectories"),
        ("Gumbel 抽取联合秩", "匹配完整历史日轨迹"),
    ),
    "library": (
        ("Full set of N joint daily trajectories", "Nominal scenario probabilities p"),
        ("完整库：N 条联合日轨迹", "名义情景概率 p"),
    ),
    "reference": (
        ("Full-set SO-CVaR benchmark", "Solve for the nominal commitment under p"),
        ("完整库 SO-CVaR 基准", "按名义概率 p 求解基准承诺"),
    ),
    "generate": (
        ("Generate candidate sets (K = 24)", "Tail-weighted initial set and one-swap search"),
        ("生成候选集（K = 24）", "尾部加权初始化与单交换搜索"),
    ),
    "aggregate": (
        ("Aggregate scenario probabilities π(C)", "Assign each trajectory to its nearest medoid"),
        ("归并情景概率 π(C)", "将各轨迹分配至最近的代表轨迹"),
    ),
    "candidate": (
        ("Solve nominal SO-CVaR", "Initial and shortlisted sets under π(C)"),
        ("求解名义 SO-CVaR", "初始集及入围代表集采用 π(C)"),
    ),
    "score": (
        ("Evaluate commitments on the full set", "Score candidate sets under p [Eq. (14)]"),
        ("在完整库评价候选承诺", "按 p 对候选集评分［式（14）］"),
    ),
    "selected": (
        ("Retain the best set found (K = 24)", "Stop on no improvement or after three rounds"),
        ("保留评分最低的代表集（K = 24）", "无改进或完成三轮搜索时停止"),
    ),
    "ambiguity": (
        ("Construct the KL ambiguity set", "Centre on the aggregated probabilities π"),
        ("构建 KL 分布模糊集", "以归并概率 π 为中心"),
    ),
    "robust": (
        ("Solve KL-DR-CVaR on the reduced set", "Minimise worst-case mean–CVaR loss"),
        ("在代表集上求解 KL-DR-CVaR", "最小化最坏分布下的均值–CVaR 损失"),
    ),
    "plan": (
        ("Day-ahead response commitments", "24 hourly power commitments (MW)"),
        ("日前响应承诺", "24 个逐时功率承诺（MW）"),
    ),
    "fidelity": (
        ("Full-set assessment of decision fidelity", "Objective bound and commitment errors"),
        ("完整库决策保真度评价", "目标增量上界与承诺误差"),
    ),
    "replay": (
        ("Operating-day replay", "Simulated delivery, peak reduction and proxy loss"),
        ("运行日回放", "模拟交付、等效削峰与代理损失"),
    ),
    "full-benchmark": (
        ("Full-set KL-DR-CVaR benchmark", "KL ambiguity set centred on p"),
        ("完整库 KL-DR-CVaR 基准", "KL 分布模糊集以 p 为中心"),
    ),
    "realized": (
        ("Operating-day inputs for replay only", "Observed load and spread, estimated capacity"),
        ("运行日数据仅用于回放", "实测负荷和价差、估计响应容量"),
    ),
    "selection-title": ("Decision-loss-guided scenario reduction", "决策损失引导的情景缩减"),
    "dispatch-title": ("Robust day-ahead scheduling", "日前鲁棒调度"),
    "constraints": (
        "Both stages use the same hourly power limits and daily energy cap",
        "两阶段采用相同的逐时功率上限与日电量上限",
    ),
    "swap": (("Accept", "better swap"), ("接受", "改进交换")),
    "handoff": ("Stage output", "阶段输出"),
    "step": ("Within-stage step", "阶段内步骤"),
    "evidence": ("Benchmarks and replay inputs", "基准与回放输入"),
}


def labels_for(language):
    return {key: pair[language == "zh"] for key, pair in PAIRS.items()}
