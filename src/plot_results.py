"""Stage 5 Publication-Quality Paper Figure Generator (300 DPI PNG & PDF).

Reads structured outputs from ``outputs/eval_logs/`` and generates:
1. ``fig1_training_curves``      - Normalized MSE/FVU & L0 convergence curves
2. ``fig2_pareto_l0_vs_fidelity`` - L0 vs. FVU & CE Loss Recovered (%) Pareto frontier
3. ``fig3_ablation_comparison``  - Multi-variant ablation bar comparison
4. ``fig4_autointerp_distribution`` - AutoInterp F1/Accuracy distribution & top features
5. ``fig5_steering_sweep``       - Steering PPL curves & qualitative comparison table
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import textwrap
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("sae.plot")

VARIANT_COLORS: dict[str, str] = {
    "topk": "#1f77b4",
    "jumprelu": "#d62728",
    "l1": "#2ca02c",
    "unknown": "#7f7f7f",
}
VARIANT_MARKERS: dict[str, str] = {
    "topk": "o",
    "jumprelu": "s",
    "l1": "^",
    "unknown": "D",
}
VARIANT_LABELS: dict[str, str] = {
    "topk": "TopK-SAE (+AuxK)",
    "jumprelu": "JumpReLU-SAE (STE)",
    "l1": "Standard L1-SAE",
    "unknown": "Other",
}


def configure_matplotlib_style(lang: str = "en") -> None:
    """Configure clean, publication-ready academic typography and figure defaults."""
    plt.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "font.size": 10.5,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "legend.fontsize": 9.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "axes.unicode_minus": False,
        }
    )
    if lang == "zh":
        plt.rcParams["font.sans-serif"] = [
            "Microsoft YaHei",
            "SimHei",
            "Noto Sans CJK SC",
            "DejaVu Sans",
        ]
    else:
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]


def infer_variant_from_name(name: str) -> str:
    low = name.lower()
    if low.startswith("topk") or "_topk" in low:
        return "topk"
    if low.startswith("jumprelu") or "_jumprelu" in low:
        return "jumprelu"
    if low.startswith("l1") or "_l1" in low:
        return "l1"
    return "unknown"


def save_figure(fig: plt.Figure, out_stem: Path, formats: list[str]) -> list[Path]:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for fmt in formats:
        p = out_stem.with_suffix(f".{fmt.lstrip('.')}")
        fig.savefig(p, dpi=300, bbox_inches="tight")
        saved.append(p)
    plt.close(fig)
    logger.info("Saved figure: %s", ", ".join(str(p) for p in saved))
    return saved


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError:
                continue
    return rows


def select_representative_train_logs(
    logs_dir: Path,
    run_filter: list[str] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Discover ``*_train_log.jsonl`` files, optionally filtering or picking latest per variant."""
    all_files = sorted(logs_dir.glob("*_train_log.jsonl"), key=lambda p: p.stat().st_mtime)
    if not all_files:
        return {}

    if run_filter:
        chosen = [
            p for p in all_files if any(flt in p.stem for flt in run_filter)
        ]
    else:
        # Prefer non-debug full runs if any exist; otherwise take latest run per variant
        non_debug = [p for p in all_files if "debug" not in p.stem.lower()]
        pool = non_debug if non_debug else all_files
        latest_by_variant: dict[str, Path] = {}
        for p in pool:
            v = infer_variant_from_name(p.stem)
            latest_by_variant[v] = p
        chosen = list(latest_by_variant.values()) if not non_debug else pool

    result: dict[str, list[dict[str, Any]]] = {}
    for p in chosen:
        rows = load_jsonl(p)
        if rows:
            run_name = p.stem.removesuffix("_train_log")
            result[run_name] = rows
    return result


def load_eval_reports(logs_dir: Path) -> list[dict[str, Any]]:
    """Load all ``*_eval.json`` reports (and any extra rows from ``ablation_summary.csv``)."""
    reports_by_name: dict[str, dict[str, Any]] = {}
    for p in sorted(logs_dir.glob("*_eval.json"), key=lambda x: x.stat().st_mtime):
        try:
            with p.open("r", encoding="utf-8") as f:
                rec = json.load(f)
            name = str(rec.get("run_name", p.stem.removesuffix("_eval")))
            reports_by_name[name] = rec
        except (json.JSONDecodeError, OSError):
            continue

    csv_path = logs_dir / "ablation_summary.csv"
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                name = row.get("run_name", "").strip()
                if not name or name in reports_by_name:
                    continue
                parsed: dict[str, Any] = {"run_name": name, "variant": row.get("variant", "unknown")}
                for num_key in (
                    "mse",
                    "norm_mse",
                    "fvu",
                    "l0",
                    "dead_latents_pct",
                    "ce_orig",
                    "ce_sae",
                    "ce_zero",
                    "ce_diff",
                    "ce_loss_recovered_pct",
                    "expansion_factor",
                ):
                    try:
                        parsed[num_key] = float(row[num_key])
                    except (KeyError, TypeError, ValueError):
                        pass
                reports_by_name[name] = parsed

    return list(reports_by_name.values())


# ---------------------------------------------------------------------------
# Figure 1: Training Convergence Curves
# ---------------------------------------------------------------------------

def plot_training_curves(
    train_logs: dict[str, list[dict[str, Any]]],
    figures_dir: Path,
    formats: list[str],
    lang: str = "en",
) -> list[Path]:
    if not train_logs:
        logger.warning("No *_train_log.jsonl files found; skipping Fig 1.")
        return []

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ax_mse, ax_l0 = axes

    for run_name, rows in train_logs.items():
        variant = infer_variant_from_name(run_name)
        color = VARIANT_COLORS.get(variant, "#333333")
        marker = VARIANT_MARKERS.get(variant, "o")

        tokens_k = [r["tokens_seen"] / 1e3 for r in rows if "tokens_seen" in r and "mse_loss" in r]
        mse_vals = [r["mse_loss"] for r in rows if "tokens_seen" in r and "mse_loss" in r]
        l0_vals = [r["l0"] for r in rows if "tokens_seen" in r and "l0" in r]
        val_tokens_k = [r["tokens_seen"] / 1e3 for r in rows if "val_norm_mse" in r]
        val_nmse = [r["val_norm_mse"] for r in rows if "val_norm_mse" in r]

        label = f"{VARIANT_LABELS.get(variant, variant)} ({run_name})"
        if tokens_k:
            ax_mse.plot(tokens_k, mse_vals, color=color, linewidth=1.8, alpha=0.85, label=label)
        if val_tokens_k:
            ax_mse.scatter(val_tokens_k, val_nmse, color=color, marker=marker, s=36, zorder=5)
        if tokens_k and l0_vals:
            ax_l0.plot(tokens_k[: len(l0_vals)], l0_vals, color=color, linewidth=1.8, marker=marker, markersize=4, label=label)

    ax_mse.set_title("Normalized Reconstruction MSE" if lang == "en" else "归一化重构 MSE 收敛曲线")
    ax_mse.set_xlabel("Training Tokens (×1k)" if lang == "en" else "训练 Token 数 (×1k)")
    ax_mse.set_ylabel("Normalized MSE (lines: train, dots: val)" if lang == "en" else "归一化 MSE")
    ax_mse.legend(frameon=True, facecolor="white", framealpha=0.85, fontsize=8.5)

    ax_l0.set_title("Sparsity Trajectory ($L_0$ Active Features)" if lang == "en" else "稀疏度收敛曲线 ($L_0$)")
    ax_l0.set_xlabel("Training Tokens (×1k)" if lang == "en" else "训练 Token 数 (×1k)")
    ax_l0.set_ylabel("Mean Active Features per Token ($L_0$)" if lang == "en" else "平均每 Token 激活特征数 ($L_0$)")
    ax_l0.axhline(64, color="#555555", linestyle=":", linewidth=1.2, label="Target $L_0 = 64$")
    ax_l0.set_yscale("log")
    ax_l0.legend(frameon=True, facecolor="white", framealpha=0.85, fontsize=8.5)

    fig.suptitle(
        "SAE Training Dynamics on Qwen3-1.7B Layer 16" if lang == "en" else "Qwen3-1.7B 第 16 层 SAE 训练动态",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return save_figure(fig, figures_dir / "fig1_training_curves", formats)


# ---------------------------------------------------------------------------
# Figure 2: Pareto Frontier (L0 vs FVU & CE Loss Recovered %)
# ---------------------------------------------------------------------------

def plot_pareto_frontier(
    eval_reports: list[dict[str, Any]],
    figures_dir: Path,
    formats: list[str],
    lang: str = "en",
) -> list[Path]:
    valid = [r for r in eval_reports if "l0" in r and "fvu" in r]
    if not valid:
        logger.warning("No *_eval.json reports with l0/fvu found; skipping Fig 2.")
        return []

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax_fvu, ax_ce = axes

    seen_labels: set[str] = set()
    for rec in valid:
        variant = str(rec.get("variant") or infer_variant_from_name(rec.get("run_name", ""))).lower()
        color = VARIANT_COLORS.get(variant, "#333333")
        marker = VARIANT_MARKERS.get(variant, "o")
        vlabel = VARIANT_LABELS.get(variant, variant)
        lbl = vlabel if vlabel not in seen_labels else None
        seen_labels.add(vlabel)

        l0 = float(rec["l0"])
        fvu = float(rec["fvu"])
        short_name = str(rec.get("run_name", ""))[:26]

        ax_fvu.scatter(l0, fvu, color=color, marker=marker, s=90, edgecolor="white", linewidth=0.8, label=lbl, zorder=5)
        ax_fvu.annotate(
            short_name,
            (l0, fvu),
            textcoords="offset points",
            xytext=(6, 5),
            fontsize=8,
            color="#222222",
        )

        if "ce_loss_recovered_pct" in rec:
            ce_rec = float(rec["ce_loss_recovered_pct"])
            ax_ce.scatter(l0, ce_rec, color=color, marker=marker, s=90, edgecolor="white", linewidth=0.8, label=lbl, zorder=5)
            ax_ce.annotate(
                f"{short_name}\n({ce_rec:.1f}%)",
                (l0, ce_rec),
                textcoords="offset points",
                xytext=(6, -12),
                fontsize=8,
                color="#222222",
            )

    # Connect Pareto-ordered points per variant if >= 2 points exist
    for variant in ("topk", "jumprelu", "l1"):
        pts = sorted(
            [r for r in valid if str(r.get("variant", "")).lower() == variant],
            key=lambda r: float(r["l0"]),
        )
        if len(pts) >= 2:
            ax_fvu.plot(
                [float(p["l0"]) for p in pts],
                [float(p["fvu"]) for p in pts],
                color=VARIANT_COLORS[variant],
                linestyle="--",
                alpha=0.65,
            )
            ce_pts = [p for p in pts if "ce_loss_recovered_pct" in p]
            if len(ce_pts) >= 2:
                ax_ce.plot(
                    [float(p["l0"]) for p in ce_pts],
                    [float(p["ce_loss_recovered_pct"]) for p in ce_pts],
                    color=VARIANT_COLORS[variant],
                    linestyle="--",
                    alpha=0.65,
                )

    ax_fvu.set_title("Sparsity vs. FVU (Lower is Better)" if lang == "en" else "稀疏度 vs FVU（越低越好）")
    ax_fvu.set_xlabel("Mean Active Features per Token ($L_0$)")
    ax_fvu.set_ylabel("Fraction of Variance Unexplained (FVU)")
    ax_fvu.legend(frameon=True, facecolor="white", framealpha=0.85)

    ax_ce.set_title("Sparsity vs. CE Loss Recovered (Higher is Better)" if lang == "en" else "稀疏度 vs 交叉熵恢复率（越高越好）")
    ax_ce.set_xlabel("Mean Active Features per Token ($L_0$)")
    ax_ce.set_ylabel("CE Loss Recovered (%)")
    ax_ce.set_ylim(0, 108)
    ax_ce.axhline(100.0, color="#666666", linestyle=":", linewidth=1.0)
    ax_ce.legend(frameon=True, facecolor="white", framealpha=0.85)

    fig.suptitle(
        "Sparsity–Fidelity Pareto Analysis (Qwen3-1.7B Layer 16)" if lang == "en" else "稀疏度-重构保真度帕累托分析",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return save_figure(fig, figures_dir / "fig2_pareto_l0_vs_fidelity", formats)


# ---------------------------------------------------------------------------
# Figure 3: Multi-Variant Ablation Comparison Bar Chart
# ---------------------------------------------------------------------------

def plot_ablation_comparison(
    eval_reports: list[dict[str, Any]],
    train_logs: dict[str, list[dict[str, Any]]],
    figures_dir: Path,
    formats: list[str],
    lang: str = "en",
) -> list[Path]:
    # Build unified rows: prefer full eval_reports; supplement missing variants from latest train_logs
    entries: list[dict[str, Any]] = []
    covered_variants: set[str] = set()

    for rec in eval_reports:
        v = str(rec.get("variant") or infer_variant_from_name(rec.get("run_name", ""))).lower()
        entries.append(
            {
                "label": str(rec.get("run_name", v)),
                "variant": v,
                "fvu": float(rec.get("fvu", 0.0)),
                "dead_pct": float(rec.get("dead_latents_pct", 0.0)),
                "ce_rec": rec.get("ce_loss_recovered_pct"),
                "l0": float(rec.get("l0", 0.0)),
            }
        )
        covered_variants.add(v)

    for run_name, rows in train_logs.items():
        v = infer_variant_from_name(run_name)
        if v in covered_variants:
            continue
        val_rows = [r for r in rows if "val_fvu" in r]
        if not val_rows:
            continue
        last = val_rows[-1]
        entries.append(
            {
                "label": f"{run_name}\n(val log)",
                "variant": v,
                "fvu": float(last["val_fvu"]),
                "dead_pct": float(last.get("val_dead_pct", 0.0)),
                "ce_rec": None,
                "l0": float(last.get("val_l0", last.get("l0", 0.0))),
            }
        )
        covered_variants.add(v)

    if not entries:
        logger.warning("No evaluation or validation logs found; skipping Fig 3.")
        return []

    labels = [e["label"] for e in entries]
    x = np.arange(len(entries))
    colors = [VARIANT_COLORS.get(e["variant"], "#7f7f7f") for e in entries]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    metrics_spec = [
        ("fvu", "Validation FVU (Lower is Better)", "FVU"),
        ("dead_pct", "Dead Latents (%) (Lower is Better)", "Dead Latents (%)"),
        ("ce_rec", "CE Loss Recovered (%) (Higher is Better)", "CE Recovered (%)"),
    ]

    for ax, (key, title, ylabel) in zip(axes, metrics_spec):
        vals = [0.0 if e[key] is None else float(e[key]) for e in entries]
        bars = ax.bar(x, vals, color=colors, width=0.58, edgecolor="white", linewidth=0.8)
        for bar, e in zip(bars, entries):
            if e[key] is None:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    2.0,
                    "N/A\n(eval pending)",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    color="#666666",
                )
            else:
                v_num = float(e[key])
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    v_num + max(vals + [1.0]) * 0.02,
                    f"{v_num:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    fontweight="bold",
                )
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=8.5)
        if key == "ce_rec":
            ax.set_ylim(0, 112)
        elif key == "dead_pct":
            ax.set_ylim(0, max(10.0, max(vals) * 1.25))

    fig.suptitle(
        "SAE Variant Ablation Summary (Qwen3-1.7B Layer 16)" if lang == "en" else "SAE 三变体消融对比",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    return save_figure(fig, figures_dir / "fig3_ablation_comparison", formats)


# ---------------------------------------------------------------------------
# Figure 4: AutoInterp F1 & Accuracy Distribution
# ---------------------------------------------------------------------------

def plot_autointerp_distribution(
    logs_dir: Path,
    figures_dir: Path,
    formats: list[str],
    lang: str = "en",
) -> list[Path]:
    ai_files = sorted(logs_dir.glob("*_autointerp.jsonl"), key=lambda p: p.stat().st_mtime)
    if not ai_files:
        logger.warning("No *_autointerp.jsonl found; skipping Fig 4.")
        return []

    target_file = ai_files[-1]
    rows = [r for r in load_jsonl(target_file) if r.get("status") == "ok"]
    if not rows:
        logger.warning("No successful AutoInterp rows in %s; skipping Fig 4.", target_file)
        return []

    f1s = np.array([float(r["f1"]) for r in rows])
    accs = np.array([float(r["accuracy"]) for r in rows])
    run_name = target_file.stem.removesuffix("_autointerp")

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
    ax_hist, ax_top = axes

    bins = np.linspace(0.0, 1.0, 11)
    ax_hist.hist(f1s, bins=bins, alpha=0.72, color="#1f77b4", edgecolor="white", label=f"F1 (mean={f1s.mean():.3f})")
    ax_hist.hist(accs, bins=bins, alpha=0.45, color="#ff7f0e", edgecolor="white", label=f"Acc (mean={accs.mean():.3f})")
    ax_hist.axvline(float(f1s.mean()), color="#0d4f8b", linestyle="--", linewidth=1.6)
    ax_hist.set_title(f"AutoInterp Blind-Test Score Distribution (n={len(rows)})")
    ax_hist.set_xlabel("Score (Blind Binary Classification)")
    ax_hist.set_ylabel("Number of SAE Features")
    ax_hist.set_xlim(0.0, 1.05)
    ax_hist.legend(frameon=True, facecolor="white", framealpha=0.85)

    top_rows = sorted(rows, key=lambda r: (r["f1"], r["accuracy"], r["max_act"]), reverse=True)[:10]
    y_pos = np.arange(len(top_rows))
    top_f1s = [float(r["f1"]) for r in top_rows]
    y_labels = [
        f"#{r['feature_id']}: {textwrap.shorten(str(r.get('explanation', '')), width=42, placeholder='...')}"
        for r in top_rows
    ]
    bars = ax_top.barh(y_pos, top_f1s, color="#2ca02c", alpha=0.82, edgecolor="white")
    ax_top.invert_yaxis()
    ax_top.set_yticks(y_pos)
    ax_top.set_yticklabels(y_labels, fontsize=8.3)
    ax_top.set_xlim(0.0, 1.15)
    ax_top.set_xlabel("Blind-Test F1 Score")
    ax_top.set_title("Top Interpretable Features (GPT-6.3 Astra)")
    for bar, score in zip(bars, top_f1s):
        ax_top.text(score + 0.02, bar.get_y() + bar.get_height() / 2, f"{score:.3f}", va="center", fontsize=8.5)

    fig.suptitle(
        f"Automated Interpretability Evaluation — {run_name}",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return save_figure(fig, figures_dir / "fig4_autointerp_distribution", formats)


# ---------------------------------------------------------------------------
# Figure 5: Activation Steering Sweep (PPL Curve + Qualitative Table)
# ---------------------------------------------------------------------------

def plot_steering_sweep(
    logs_dir: Path,
    figures_dir: Path,
    formats: list[str],
    lang: str = "en",
) -> list[Path]:
    steer_files = sorted(logs_dir.glob("*_steering.json"), key=lambda p: p.stat().st_mtime)
    if not steer_files:
        logger.warning("No *_steering.json found; skipping Fig 5.")
        return []

    target_file = steer_files[-1]
    with target_file.open("r", encoding="utf-8") as f:
        report = json.load(f)

    features = report.get("features", [])
    if not features:
        logger.warning("No steered features in %s; skipping Fig 5.", target_file)
        return []

    coeffs = [float(c) for c in report.get("coefficients", [])]
    fig = plt.figure(figsize=(12.2, 7.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.45], hspace=0.32)
    ax_ppl = fig.add_subplot(gs[0])
    ax_tbl = fig.add_subplot(gs[1])

    palette = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]
    for idx, feat in enumerate(features):
        fid = feat["feature_id"]
        exp_short = textwrap.shorten(str(feat.get("explanation", "")), width=52, placeholder="...")
        ppl_map = feat.get("mean_ppl_by_coeff", {})
        xs, ys = [], []
        for c in coeffs:
            val = ppl_map.get(str(c))
            if val is not None:
                xs.append(c)
                ys.append(float(val))
        if xs:
            ax_ppl.plot(
                xs,
                ys,
                marker="o",
                linewidth=2.0,
                color=palette[idx % len(palette)],
                label=f"Feature #{fid}: {exp_short}" if exp_short else f"Feature #{fid}",
            )

    ax_ppl.axvline(0.0, color="#555555", linestyle=":", linewidth=1.2, label="Unsteered baseline ($c=0$)")
    ax_ppl.set_title("Activation Steering Fluency Impact (Base-Model Perplexity vs. Coefficient $c$)")
    ax_ppl.set_xlabel("Steering Coefficient $c$ ($z' = z + c \\cdot s_{\\mathrm{rms}} d_i$)")
    ax_ppl.set_ylabel("Continuation Perplexity (PPL)")
    ax_ppl.legend(frameon=True, facecolor="white", framealpha=0.88, fontsize=8.5)

    # Qualitative table for the first steered feature (or first 2 features at key coefficients)
    ax_tbl.axis("off")
    table_rows: list[list[str]] = []
    for feat in features[:2]:
        fid = feat["feature_id"]
        sweeps = feat.get("prompt_sweeps", [])
        if not sweeps:
            continue
        first_sweep = sweeps[0].get("sweep", [])
        # Show negative, neutral, positive endpoints
        picked = first_sweep
        if len(first_sweep) > 3:
            picked = [first_sweep[0], first_sweep[len(first_sweep) // 2], first_sweep[-1]]
        for item in picked:
            cont = item.get("continuation", "").replace("\n", " ").strip()
            cont_wrapped = textwrap.fill(textwrap.shorten(cont, width=115, placeholder="..."), width=62)
            ppl_str = f"{item['base_model_ppl']:.2f}" if item.get("base_model_ppl") is not None else "N/A"
            table_rows.append([f"#{fid}", f"{item['coeff']:+.1f}", ppl_str, cont_wrapped])

    col_labels = ["Feature", "Coeff c", "PPL", "Steered Continuation (Fixed Plain-Text Prompt)"]
    tbl = ax_tbl.table(
        cellText=table_rows,
        colLabels=col_labels,
        colWidths=[0.09, 0.09, 0.08, 0.74],
        loc="center",
        cellLoc="left",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)
    tbl.scale(1.0, 1.85)
    for (row_idx, col_idx), cell in tbl.get_celld().items():
        if row_idx == 0:
            cell.set_facecolor("#2b4c7e")
            cell.set_text_props(color="white", weight="bold")
        elif row_idx % 2 == 0:
            cell.set_facecolor("#f4f6f9")
        cell.set_edgecolor("#d0d7de")
    ax_tbl.set_title(
        f"Qualitative Steering Samples — Prompt: \"{textwrap.shorten(features[0]['prompt_sweeps'][0]['prompt'], width=88, placeholder='...')}\"",
        fontsize=10.5,
        fontweight="bold",
        pad=8,
    )

    fig.suptitle(
        f"Activation Steering Sweep — {report.get('run_name', '')} (Layer {report.get('layer_idx', 16)})",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    return save_figure(fig, figures_dir / "fig5_steering_sweep", formats)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate 300 DPI paper figures from outputs/eval_logs/.")
    parser.add_argument("--logs-dir", type=str, default="outputs/eval_logs", help="Directory containing JSON/JSONL logs.")
    parser.add_argument("--figures-dir", type=str, default="outputs/figures", help="Output directory for figures.")
    parser.add_argument("--formats", type=str, nargs="+", default=["png", "pdf"], help="Output formats (e.g. png pdf).")
    parser.add_argument("--lang", type=str, choices=["en", "zh"], default="en", help="Figure annotation language.")
    parser.add_argument("--runs", type=str, nargs="+", default=None, help="Optional substring filter for train logs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_matplotlib_style(lang=args.lang)

    logs_dir = Path(args.logs_dir)
    figures_dir = Path(args.figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    train_logs = select_representative_train_logs(logs_dir, run_filter=args.runs)
    eval_reports = load_eval_reports(logs_dir)

    all_saved: list[Path] = []
    all_saved.extend(plot_training_curves(train_logs, figures_dir, args.formats, lang=args.lang))
    all_saved.extend(plot_pareto_frontier(eval_reports, figures_dir, args.formats, lang=args.lang))
    all_saved.extend(plot_ablation_comparison(eval_reports, train_logs, figures_dir, args.formats, lang=args.lang))
    all_saved.extend(plot_autointerp_distribution(logs_dir, figures_dir, args.formats, lang=args.lang))
    all_saved.extend(plot_steering_sweep(logs_dir, figures_dir, args.formats, lang=args.lang))

    logger.info("Plot generation complete: %d files written to %s", len(all_saved), figures_dir)


if __name__ == "__main__":
    main()
