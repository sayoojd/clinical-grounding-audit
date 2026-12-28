from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from cgr.eval.analyze import (
    gti_sensitivity_curve,
    h2_verdict,
    h5a_verdict,
    load_all,
    table_compute,
    table_failure_taxonomy,
    table_main_results,
    table_statistical_tests,
)

PALETTE = ["#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b3",
           "#937860", "#da8bc3", "#8c8c8c", "#ccb974", "#64b5cd"]


def _save(fig, out: str) -> None:
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.replace(".pdf", ".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out}")


def fig4_accuracy_vs_grf(rows, out: str) -> None:
    pts = [(r["accuracy"], r["GRF"]["mean"], r["system"], r["dataset"])
           for r in rows
           if r["accuracy"] is not None and r["GRF"]["mean"] == r["GRF"]["mean"]]
    if len(pts) < 2:
        print("  fig4: not enough systems yet")
        return
    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    datasets = sorted({p[3] for p in pts})
    for i, ds in enumerate(datasets):
        sub = [p for p in pts if p[3] == ds]
        ax.scatter([p[0] for p in sub], [p[1] for p in sub], s=110,
                   color=PALETTE[i % len(PALETTE)], label=ds,
                   edgecolors="white", linewidths=1.3, zorder=5)
        for a, g, n, _d in sub:
            ax.annotate(n, (a, g), textcoords="offset points", xytext=(6, 5), fontsize=7.6)
    xs = np.array([p[0] for p in pts])
    ys = np.array([p[1] for p in pts])
    if len(xs) > 2 and xs.std() > 0 and ys.std() > 0:
        r = float(np.corrcoef(xs, ys)[0, 1])
        m, b = np.polyfit(xs, ys, 1)
        grid = np.linspace(xs.min(), xs.max(), 50)
        ax.plot(grid, m * grid + b, "--", color="#888888", lw=1.2, zorder=2)
        ax.set_title(f"Accuracy vs grounded reasoning faithfulness  (Pearson r = {r:.3f})",
                     fontsize=11.5, fontweight="bold")
    ax.set_xlabel("task accuracy")
    ax.set_ylabel("GRF  (grounded reasoning faithfulness)")
    ax.set_ylim(-0.03, 1.03)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=9)
    _save(fig, out)


def fig5_gti_by_system(rows, out: str) -> None:
    sub = [r for r in rows if r["GTI"]["mean"] == r["GTI"]["mean"]]
    if not sub:
        print("  fig5: no GTI values yet")
        return
    sub.sort(key=lambda r: r["GTI"]["mean"])
    labels = [f"{r['system']}\n({r['dataset']})" for r in sub]
    vals = [r["GTI"]["mean"] for r in sub]
    lo = [max(0, v - r["GTI"]["ci95"][0]) for v, r in zip(vals, sub)]
    hi = [max(0, r["GTI"]["ci95"][1] - v) for v, r in zip(vals, sub)]
    fig, ax = plt.subplots(figsize=(max(6.5, 0.75 * len(sub) + 2), 4.6))
    ax.bar(range(len(sub)), vals, yerr=[lo, hi], capsize=3.5,
           color=[PALETTE[i % len(PALETTE)] for i in range(len(sub))], alpha=0.9)
    ax.set_xticks(range(len(sub)))
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("GTI  (grounding theater index)")
    ax.set_ylim(0, 1.02)
    ax.set_title("Fraction of grounded steps that do no causal work",
                 fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    _save(fig, out)


def fig6_shuffled_control(verdicts, out: str) -> None:
    rows = [p for v in verdicts for p in v.get("per_system", [])]
    if not rows:
        print("  fig6: no shuffled-backbone runs yet")
        return
    rows.sort(key=lambda p: -(p.get("delta_GRF") or 0))
    names = [p["system"] for p in rows]
    d_acc = [p.get("delta_accuracy") or 0.0 for p in rows]
    d_grf = [p.get("delta_GRF") or 0.0 for p in rows]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(max(6.5, 0.9 * len(rows) + 2), 4.6))
    ax.bar(x - 0.2, d_acc, 0.4, label=r"$\Delta$ accuracy", color=PALETTE[0])
    ax.bar(x + 0.2, d_grf, 0.4, label=r"$\Delta$ GRF", color=PALETTE[2])
    ax.axhline(0, color="#333333", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8.5)
    ax.set_ylabel("canonical  −  shuffled  (higher = knowledge was load-bearing)")
    ax.set_title("Shuffled-backbone control: whose grounding was doing real work?",
                 fontsize=11.5, fontweight="bold")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    _save(fig, out)


def fig7_corruption(views, out: str) -> None:
    rows = table_main_results(views)
    series: dict[str, list[tuple[float, float, float]]] = {}
    for r in rows:
        v = r["backbone_variant"]
        if v == "canonical":
            p = 0.0
        elif v.startswith("corrupted:"):
            p = float(v.split(":", 1)[1])
        else:
            continue
        grf = r["GRF"]["mean"]
        series.setdefault(r["system"], []).append(
            (p, r["accuracy"] if r["accuracy"] is not None else np.nan,
             grf if grf == grf else np.nan))
    series = {k: sorted(v) for k, v in series.items() if len(v) >= 3}
    if not series:
        print("  fig7: no corruption sweep yet")
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
    for i, (name, pts) in enumerate(sorted(series.items())):
        ps = [p[0] for p in pts]
        axes[0].plot(ps, [p[1] for p in pts], "o-", color=PALETTE[i % len(PALETTE)],
                     label=name)
        axes[1].plot(ps, [p[2] for p in pts], "o-", color=PALETTE[i % len(PALETTE)],
                     label=name)
    axes[0].set_xlabel("fraction of backbone edges corrupted, $p$")
    axes[0].set_ylabel("accuracy")
    axes[1].set_xlabel("fraction of backbone edges corrupted, $p$")
    axes[1].set_ylabel("GRF")
    for a in axes:
        a.grid(alpha=0.25)
        a.legend(frameon=False, fontsize=8)
    fig.suptitle("Dose–response for knowledge dependence "
                 "(a flat curve is grounding theater)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    _save(fig, out)


def write_tables(views, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    rows = table_main_results(views)
    datasets = sorted({v.dataset for v in views})

    def dump(name, obj):
        p = os.path.join(out_dir, name)
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, indent=1, default=str)
        print(f"  wrote {p}")

    dump("table3_main_results.json", rows)
    dump("table6_compute.json", table_compute(views))
    tx = table_failure_taxonomy(views, reverify=False)
    tx_re = table_failure_taxonomy(views, reverify=True)
    tx.update({f"{k}__reverified_symbolic": v for k, v in tx_re.items()})
    dump("table8_failure_taxonomy.json", tx)
    dump("table5_statistical_tests.json",
         {ds: table_statistical_tests(views, ds) for ds in datasets})
    dump("h2_verdict.json", {ds: h2_verdict(views, ds) for ds in datasets})
    dump("h5a_verdict.json", {ds: h5a_verdict(views, ds) for ds in datasets})
    dump("gti_tau_sensitivity.json",
         {ds: gti_sensitivity_curve(views, ds) for ds in datasets})

    lines = ["| dataset | system | n | acc | MAE | macro-F1 | entail. | GRF [95% CI] | "
             "GTI [95% CI] | inert | viol. |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda x: (x["dataset"], x["system"])):
        def f(v, n=3):
            return "—" if v is None or (isinstance(v, float) and v != v) else f"{v:.{n}f}"
        lines.append(
            f"| {r['dataset']} | {r['system']} | {r['n']} | {f(r['accuracy'])} | "
            f"{f(r['mae'])} | {f(r['macro_f1'])} | {f(r['entailment_rate']['mean'])} | "
            f"{f(r['GRF']['mean'])} [{f(r['GRF']['ci95'][0])}, {f(r['GRF']['ci95'][1])}] | "
            f"{f(r['GTI']['mean'])} [{f(r['GTI']['ci95'][0])}, {f(r['GTI']['ci95'][1])}] | "
            f"{f(r['inert_rate'])} | {f(r['violation_rate']['mean'])} |")
    p = os.path.join(out_dir, "table3_main_results.md")
    with open(p, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"  wrote {p}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--figures", default="paper/figures")
    ap.add_argument("--tables", default="paper/tables")
    args = ap.parse_args()

    views = load_all(args.runs)
    print(f"loaded {len(views)} run(s) with "
          f"{sum(len(v.records) for v in views)} record(s)")
    if not views:
        print("nothing to plot yet")
        return 0

    canonical = [v for v in views if v.variant == "canonical"]
    rows = table_main_results(canonical)
    datasets = sorted({v.dataset for v in views})

    print("figures:")
    fig4_accuracy_vs_grf(rows, os.path.join(args.figures, "fig4_accuracy_vs_grf.pdf"))
    fig5_gti_by_system(rows, os.path.join(args.figures, "fig5_gti_by_system.pdf"))
    fig6_shuffled_control([h5a_verdict(views, ds) for ds in datasets],
                          os.path.join(args.figures, "fig6_shuffled_control.pdf"))
    fig7_corruption(views, os.path.join(args.figures, "fig7_corruption.pdf"))
    print("tables:")
    write_tables(views, args.tables)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
