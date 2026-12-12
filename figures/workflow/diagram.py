from .canvas import RED, SECONDARY, Figure
from .labels import labels_for

# Key, role, (x, y, width, height) in mm, line sizes in pt.
BOXES = [
    ("stage-scenarios", "tag", (1.4, 5.1, 22.7, 12.4), (9.55, 9.1)),
    ("stage-day-ahead", "tag", (1.4, 59.1, 22.7, 12.4), (9.55, 9.1)),
    ("stage-evaluation", "tag", (1.4, 114.8, 22.7, 12.4), (9.55, 9.1)),
    ("history", "step", (28.7, 5.55, 46.8, 11.25), (9.0, 8.85)),
    ("matching", "step", (80.5, 5.55, 40.0, 11.25), (9.55, 8.65)),
    ("library", "result", (125.25, 5.55, 48.25, 11.25), (9.55, 8.65)),
    ("reference", "step", (31.45, 37.0, 52.75, 9.35), (9.55, 8.8)),
    ("generate", "step", (31.45, 50.1, 52.75, 9.35), (9.55, 8.75)),
    ("aggregate", "step", (31.45, 63.25, 52.75, 9.35), (9.55, 8.75)),
    ("candidate", "step", (31.45, 76.4, 52.75, 9.35), (9.55, 8.75)),
    ("score", "step", (31.45, 89.55, 52.75, 9.35), (9.55, 8.65)),
    ("selected", "result", (111.4, 37.0, 60.25, 9.35), (9.65, 8.8)),
    ("ambiguity", "step", (111.4, 54.5, 60.25, 9.35), (9.65, 8.8)),
    ("robust", "step", (111.4, 72.05, 60.25, 9.35), (9.65, 8.8)),
    ("plan", "result", (111.4, 89.55, 60.25, 9.35), (9.65, 8.8)),
    ("fidelity", "step", (31.15, 110.1, 61.8, 9.15), (9.55, 8.65)),
    ("replay", "step", (110.1, 110.1, 62.8, 9.15), (9.55, 8.65)),
    ("full-benchmark", "source", (31.15, 123.75, 61.8, 9.0), (9.25, 8.7)),
    ("realized", "source", (110.1, 123.75, 62.8, 9.0), (9.25, 8.55)),
]
PANELS = {
    "scenarios": (26.1, 1.75, 150.2, 18.7),
    "selection": (26.1, 29.0, 72.8, 72.45),
    "dispatch": (105.0, 29.0, 71.3, 72.45),
    "fidelity": (26.1, 107.8, 72.0, 27.25),
    "replay": (105.0, 107.8, 71.3, 27.25),
}
ROUTES = [
    ("to-match", "history", "matching", "step", [(75.5, 11.175), (80.5, 11.175)]),
    ("to-library", "matching", "library", "step", [(120.5, 11.175), (125.25, 11.175)]),
    (
        "library-to-selection",
        "library",
        "reference",
        "handoff",
        [(148.7, 16.8), (148.7, 22.5), (40.4, 22.5), (40.4, 37.0)],
    ),
    ("reference-to-generation", "reference", "generate", "step", [(57.825, 46.35), (57.825, 50.1)]),
    ("generation-to-weights", "generate", "aggregate", "step", [(57.825, 59.45), (57.825, 63.25)]),
    ("weights-to-nominal", "aggregate", "candidate", "step", [(57.825, 72.60), (57.825, 76.4)]),
    ("nominal-to-score", "candidate", "score", "step", [(57.825, 85.75), (57.825, 89.55)]),
    (
        "reference-for-score",
        "reference",
        "score",
        "evidence",
        [(31.45, 41.675), (28.85, 41.675), (28.85, 94.225), (31.45, 94.225)],
    ),
    (
        "try-another-swap",
        "score",
        "generate",
        "step",
        [(84.2, 91.70), (91.55, 91.70), (91.55, 54.775), (84.2, 54.775)],
    ),
    (
        "selected-set-handoff",
        "score",
        "selected",
        "handoff",
        [(84.2, 94.225), (101.5, 94.225), (101.5, 41.675), (111.4, 41.675)],
    ),
    ("selected-to-kl", "selected", "ambiguity", "step", [(141.525, 46.35), (141.525, 54.5)]),
    ("kl-to-solver", "ambiguity", "robust", "step", [(141.525, 63.85), (141.525, 72.05)]),
    ("solver-to-plan", "robust", "plan", "step", [(141.525, 81.4), (141.525, 89.55)]),
    ("plan-handoff", "plan", "plan-fork", "handoff", [(141.525, 98.9), (141.525, 104.3)], False),
    (
        "plan-to-fidelity",
        "plan-fork",
        "fidelity",
        "handoff",
        [(141.525, 104.3), (62.05, 104.3), (62.05, 110.1)],
    ),
    ("plan-to-replay", "plan-fork", "replay", "handoff", [(141.525, 104.3), (141.525, 110.1)]),
    (
        "benchmark-to-fidelity",
        "full-benchmark",
        "fidelity",
        "evidence",
        [(62.05, 123.75), (62.05, 119.25)],
    ),
    (
        "next-day-to-replay",
        "realized",
        "replay",
        "evidence",
        [(141.525, 123.75), (141.525, 119.25)],
    ),
]
LEGEND = [
    ("handoff", 31.15, "Stage output"),
    ("step", 75.8, "Within-stage step"),
    ("evidence", 122.3, "Benchmarks and replay data"),
]


def build(language, fonts):
    g = Figure(language, fonts)
    terms = labels_for(language)
    for key, rect in PANELS.items():
        g.panel(key, *rect)
    for route in ROUTES:
        g.wire(*route)
    g.rounded(140.99, 103.765, 1.07, 1.07, 0.535, RED, None, 0, key="plan-junction")
    for key, kind, rect, sizes in BOXES:
        g.box(key, kind, rect, terms[key], sizes)
    g.label(
        63.4, 32.75, terms["selection-title"], 9.15, bold=True, limit=58, owner="heading-selection"
    )
    g.label(
        141.5, 32.75, terms["dispatch-title"], 10.25, bold=True, limit=64, owner="heading-dispatch"
    )
    g.label(
        104.7,
        25.65,
        terms["constraints"],
        8.8,
        color=SECONDARY,
        anchor="middle",
        limit=115,
        owner="common-limits",
    )
    with g.group("swap-condition", **{"data-wire": "try-another-swap"}):
        g.rect(84.65, 65.75, 13.85, 7.8, fill="#ffffff")
        for i, t in enumerate(terms["swap"]):
            g.label(91.55, 67.65 + i * 3.45, t, 8.1, limit=13.55, owner="swap-condition")
    for kind, x, legend_text in LEGEND:
        with g.group("legend-" + kind, **{"data-kind": kind}):
            g.trace([(x, 139.15), (x + 8.4, 139.15)], kind)
            g.label(
                x + 10.25,
                139.15,
                terms[kind],
                8.85,
                anchor="start",
                limit=40,
                owner="legend-" + kind,
            )
    g.check()
    return g
