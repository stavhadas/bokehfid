"""Phase 5: the table and the figures, from runs/phase5/results.csv (and the run folders).

    python scripts/summarize_phase5.py                       # table + scatter + breakdown
    UNLOCK_TEST=True python scripts/summarize_phase5.py --grid   # also phase5_grid*.png (opens test scenes)

Writes reports/phase5_table.md, reports/figures/phase5_scatter.png, phase5_breakdown.png and,
with --grid, phase5_grid.png (untiled) and phase5_grid_tiled.png.

How the numbers are aggregated (protocol, reports/checkpoints/phase5.md): each run's value is the
median over its valid patches; then the mean over seeds and over the lens settings of a scene; then the
mean over scenes. The 95% interval is a bootstrap over scenes (the unit that is independent). The
"+- seeds" column is the standard deviation, over seeds, of the all-scenes mean. "vs none" is the
change of the mean against the same mode's no-correction row; its interval resamples the scenes in
pairs and recomputes that same change of the means (not the mean of per-scene percentages).
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

# One colour per method, the same in every figure (fixed order, never cycled; 'none' is the grey baseline).
COLORS = {"none": "#8c8c8c", "A_card": "#257de0", "A_scene": "#f47230", "A_anchor": "#00b894",
          "A_tileaware": "#f2a600", "B": "#6a4ce2", "GT": "#191919"}
LABELS = {"none": "no correction", "A_card": "card-curve A", "A_scene": "scene-curve A", "A_anchor": "anchor A",
          "A_tileaware": "tile-aware A", "B": "B", "GT": "Blender"}  # the paper's names
TEXT, MUTED = "#191919", "#666666"
BOOTSTRAP = 2000

COLUMNS = [("all_median_abs_px", "blur error, median |r - r*| (px)"),
           ("all_median_rel", "relative error"), ("all_bias_px", "bias (px)"),
           ("lpips_masked", "LPIPS (object)"), ("lpips_full", "LPIPS (whole)"),
           ("ssim_masked", "SSIM (object)"), ("ssim_full", "SSIM (whole)"),
           ("psnr_masked", "PSNR (object, dB)"), ("psnr_full", "PSNR (whole, dB)"),
           ("lights_share_blurred", "lights blurred")]


def bootstrap_change(values: np.ndarray, base: np.ndarray, rng) -> tuple[float, float]:
    """95% interval of 100 * (mean(values) / mean(base) - 1), resampling scenes in pairs.

    It is the interval of the same number the table prints as "vs none" (change of the means), not of
    the mean of per-scene percentage changes. Those differ when a scene's baseline is small: a 1 px
    loss on a 1.5 px baseline is +66% there and would pull the second number up.
    """
    values, base = np.asarray(values, dtype=float), np.asarray(base, dtype=float)
    keep = ~(np.isnan(values) | np.isnan(base))
    values, base = values[keep], base[keep]
    if len(values) < 2:
        return (np.nan, np.nan)
    draws = rng.integers(0, len(values), (BOOTSTRAP, len(values)))
    denominator = base[draws].mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        change = 100 * (values[draws].mean(axis=1) / denominator - 1)
    change = change[np.isfinite(change)]
    if len(change) < BOOTSTRAP // 2:
        return (np.nan, np.nan)
    return tuple(np.percentile(change, (2.5, 97.5)))


def per_scene(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """scene x seed table of a column, averaged over the lens settings."""
    return df.groupby(["scene", "seed"])[column].mean().unstack("seed")


def bootstrap_ci(values: np.ndarray, rng, statistic=np.nanmean) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) < 2:
        return (np.nan, np.nan)
    draws = rng.integers(0, len(values), (BOOTSTRAP, len(values)))
    return tuple(np.percentile(statistic(values[draws], axis=1), (2.5, 97.5)))


def summarize(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """One row per (mode, method): mean, seed std, CI over scenes and the change against none."""
    rng = np.random.default_rng(seed)
    rows = []
    for (mode, method), group in df.groupby(["mode", "method"]):
        row = {"mode": mode, "method": method, "runs": len(group), "scenes": group.scene.nunique()}
        for column, _ in COLUMNS:
            if column not in group or group[column].isna().all():
                continue
            table = per_scene(group, column)
            by_scene = table.mean(axis=1)
            low, high = bootstrap_ci(by_scene.to_numpy(), rng)
            row[column] = by_scene.mean()
            row[column + "_seed_std"] = table.mean(axis=0).std(ddof=0) if table.shape[1] > 1 else np.nan
            row[column + "_lo"], row[column + "_hi"] = low, high
            none = df[(df["mode"] == mode) & (df.method == "none")]
            if method != "none" and not none.empty and column in none:
                base = per_scene(none, column).mean(axis=1).reindex(by_scene.index)
                diff = (by_scene - base).to_numpy()
                row[column + "_vs_none_pct"] = 100 * (by_scene.mean() / base.mean() - 1)
                row[column + "_vs_none_lo"], row[column + "_vs_none_hi"] = bootstrap_change(
                    by_scene.to_numpy(), base.to_numpy(), rng)
                row[column + "_diff_mean"] = diff.mean()
        rows.append(row)
    return pd.DataFrame(rows)


def fmt(row, column, digits=2, pct=False):
    if column not in row or pd.isna(row[column]):
        return "n/a"
    text = f"{row[column]:.{digits}f}"
    if pd.notna(row.get(column + "_lo")) and not pct:
        text += f" [{row[column + '_lo']:.{digits}f}, {row[column + '_hi']:.{digits}f}]"
    return text


def markdown(summary: pd.DataFrame, gt: pd.DataFrame, df: pd.DataFrame) -> str:
    head = ["mode", "method", "runs", "blur error px [95% CI]", "+- seeds", "vs none", "rel. error",
            "bias px", "LPIPS obj / whole", "SSIM obj / whole", "PSNR obj / whole", "lights blurred"]
    lines = ["# Phase 5 results (generated by scripts/summarize_phase5.py)", "",
             "Mean over scenes of the per-scene mean over seeds and lenses; 95% bootstrap interval over "
             "scenes in brackets. `vs none`: change of the mean against the same mode's no-correction row "
             "(interval: paired bootstrap over scenes). Highlights are reported apart from blur size.", "",
             "| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
    order = {"none": 0, "A_card": 1, "A_scene": 2, "A_anchor": 3, "A_tileaware": 4, "B": 5}
    ranked = summary.assign(rank=summary.method.map(order)).sort_values(["mode", "rank"])
    for _, row in ranked.iterrows():
        change = "-"
        if pd.notna(row.get("all_median_abs_px_vs_none_pct")):
            change = (f"{row['all_median_abs_px_vs_none_pct']:+.0f}% "
                      f"[{row['all_median_abs_px_vs_none_lo']:+.0f}, {row['all_median_abs_px_vs_none_hi']:+.0f}]")
        seed_std = row.get("all_median_abs_px_seed_std")
        cells = [row["mode"], row["method"], str(row["runs"]), fmt(row, "all_median_abs_px"),
                 "n/a" if pd.isna(seed_std) else f"{seed_std:.2f}", change,
                 fmt(row, "all_median_rel", 3, True), fmt(row, "all_bias_px", 2, True),
                 f"{fmt(row, 'lpips_masked', 3, True)} / {fmt(row, 'lpips_full', 3, True)}",
                 f"{fmt(row, 'ssim_masked', 3, True)} / {fmt(row, 'ssim_full', 3, True)}",
                 f"{fmt(row, 'psnr_masked', 1, True)} / {fmt(row, 'psnr_full', 1, True)}",
                 fmt(row, "lights_share_blurred", 2, True)]
        lines.append("| " + " | ".join(cells) + " |")
    if not gt.empty:
        by_scene = gt.groupby("scene")["all_median_abs_px"].mean()
        share = gt.groupby("scene")["lights_share_blurred"].mean() if "lights_share_blurred" in gt else None
        lines += ["", f"**Reference row (Blender's GT through the same ruler, the floor for any method):** blur "
                      f"error {by_scene.mean():.2f} px over {len(by_scene)} scenes"
                  + (f"; lights blurred {share.mean():.2f}" if share is not None else "") + "."]
    sub = [(m, df[(df['mode'] == 'tiled') & (df.method == m)]) for m in ("A_anchor", "A_card")]
    if all(not part.empty for _, part in sub) and "psnr_full" in df:
        diff = {c: per_scene(sub[0][1], c).mean().mean() - per_scene(sub[1][1], c).mean().mean()
                for c in ("psnr_full", "ssim_full", "psnr_masked", "ssim_masked") if c in df}
        lines += ["", "**Anchor cost (tiled, A_anchor minus A_card, same seeds):** "
                  + ", ".join(f"{k} {v:+.3f}" for k, v in diff.items()) + "."]
    bands = ["2-13", "13-30", "30-56"]
    lines += ["", "## Blur error by band of wanted blur (median |r - r*|, px)", "",
              "| mode | method | " + " | ".join(bands) + " | front | behind | near focus (<15 px) |",
              "|" + " --- |" * (5 + len(bands))]
    for _, row in ranked.iterrows():
        group = df[(df["mode"] == row["mode"]) & (df.method == row["method"])]
        cols = [f"bands_{b}_median_abs_px" for b in bands] + ["front_median_abs_px",
                "behind_median_abs_px", "near_focus_median_abs_px"]
        lines.append(f"| {row['mode']} | {row['method']} | " + " | ".join(
            f"{per_scene(group, c).mean(axis=1).mean():.2f}" if c in group else "n/a" for c in cols) + " |")
    return "\n".join(lines) + "\n"


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#cccccc")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)


def breakdown_figure(df: pd.DataFrame, path: Path):
    """Blur error by front/behind and near/far from focus, one panel per mode."""
    groups = [("front_median_abs_px", "front of focus"), ("behind_median_abs_px", "behind focus"),
              ("near_focus_median_abs_px", "near focus (r* < 15 px)"),
              ("far_from_focus_median_abs_px", "far from focus")]
    modes = [m for m in ("untiled", "tiled") if m in set(df["mode"])]
    fig, axes = plt.subplots(1, len(modes), figsize=(6.5 * len(modes), 4.2), squeeze=False)
    for ax, mode in zip(axes[0], modes):
        methods = [m for m in COLORS if m in set(df[df["mode"] == mode].method) and m != "GT"]
        width = 0.8 / len(methods)
        for i, method in enumerate(methods):
            part = df[(df["mode"] == mode) & (df.method == method)]
            values = [per_scene(part, c).mean(axis=1).mean() if c in part else np.nan for c, _ in groups]
            x = np.arange(len(groups)) + (i - (len(methods) - 1) / 2) * width
            ax.bar(x, values, width * 0.9, color=COLORS[method], label=LABELS[method])
        ax.set_xticks(range(len(groups)), [label for _, label in groups], fontsize=9)
        ax.set_title(f"{mode}", loc="left", fontsize=11, color=TEXT)
        ax.set_ylabel("median |r - r*| (px)", color=MUTED)
        style(ax)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def scatter_figure(out: Path, df: pd.DataFrame, path: Path):
    """Measured r against wanted r* of the valid patches, hexbin per method (the saved patches.npz)."""
    modes = [m for m in ("untiled", "tiled") if m in set(df["mode"])]
    methods = {m: [x for x in COLORS if x in set(df[df["mode"] == m].method) and x != "GT"] for m in modes}
    ncols = max(len(v) for v in methods.values())
    fig, axes = plt.subplots(len(modes), ncols, figsize=(3.3 * ncols, 3.4 * len(modes)), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for i, mode in enumerate(modes):
        for j, method in enumerate(methods[mode]):
            ax = axes[i][j]
            ax.axis("on")
            xs, ys = [], []
            for run_id in df[(df["mode"] == mode) & (df.method == method)].run_id:
                with np.load(out / run_id / "patches.npz") as p:
                    keep = p["valid"]
                    xs.append(p["r_star"][keep]); ys.append(p["r"][keep])
            x, y = (np.concatenate(v) if v else np.array([]) for v in (xs, ys))
            if len(x):
                ax.hexbin(x, y, gridsize=40, extent=(0, 60, 0, 60), mincnt=1, cmap="Blues", bins="log")
            ax.plot([0, 60], [0, 60], "--", color=MUTED, linewidth=1)
            ax.set_xlim(0, 60); ax.set_ylim(0, 60)
            ax.set_title(f"{mode}: {LABELS[method]}", loc="left", fontsize=10, color=TEXT)
            ax.set_xlabel("wanted r* (px)", color=MUTED, fontsize=9)
            ax.set_ylabel("measured r (px)", color=MUTED, fontsize=9)
            style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def grid_figure(out: Path, root: Path, df: pd.DataFrame, mode: str, path: Path, config="f1.5_N1.8"):
    """3 scenes x [GT, none, A, B] with a zoomed texture inset under each (scenes picked by position)."""
    from bokehfid import evaluation as ev
    from bokehfid.io import load_image_float
    from bokehfid.maps import load_scene

    unlock = ev.ensure_unlocked(root)
    best_a = "A_scene" if mode == "untiled" else "A_tileaware"
    methods = [m for m in ("none", best_a, "B") if m in set(df[df["mode"] == mode].method)]
    scenes = sorted(df.scene.unique())
    picks = [scenes[0], scenes[len(scenes) // 2], scenes[-1]] if len(scenes) >= 3 else scenes
    fig, axes = plt.subplots(2 * len(picks), 1 + len(methods), figsize=(3.2 * (1 + len(methods)), 6.4 * len(picks)),
                             squeeze=False)
    for k, name in enumerate(picks):
        scene = load_scene(root / name, unlock_test=unlock)
        config_ = ev.config_of(scene, config)
        r_star = ev.target(scene, config_)
        from bokehfid.io import linear_to_srgb
        images = {"GT": np.clip(linear_to_srgb(scene["gt"](config)), 0, 1)}
        for m in methods:
            images[m] = load_image_float(out / f"{name}_{config}_{mode}_{m}_s0" / "output.png")
        with np.load(out / "gt" / f"{name}_{config}" / "patches.npz") as p:
            wanted = np.where(p["valid"], p["r_star"], np.nan)
        n = int(np.sqrt(len(wanted)))
        pick = np.nanargmin(np.abs(wanted - 20)) if np.isfinite(wanted).any() else 0
        y, x = (pick // n) * 32 + 32, (pick % n) * 32 + 32  # centre of the chosen patch
        y0, x0 = int(np.clip(y - 96, 0, 1024 - 192)), int(np.clip(x - 96, 0, 1024 - 192))
        for j, (label, image) in enumerate(images.items()):
            axes[2 * k][j].imshow(image); axes[2 * k + 1][j].imshow(image[y0:y0 + 192, x0:x0 + 192])
            axes[2 * k][j].set_title(f"{name}  {LABELS[label]}", fontsize=8, color=TEXT)
            for r in (0, 1):
                axes[2 * k + r][j].axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "runs" / "phase5")
    parser.add_argument("--csv", type=Path, help="default: <out>/results.csv")
    parser.add_argument("--table", type=Path, default=REPO_ROOT / "reports" / "phase5_table.md")
    parser.add_argument("--figures", type=Path, default=REPO_ROOT / "reports" / "figures")
    parser.add_argument("--mode", choices=["untiled", "tiled"], action="append",
                        help="only these modes (default: all that have runs)")
    parser.add_argument("--grid", action="store_true", help="also the phase5_grid figures (opens the scenes)")
    parser.add_argument("--scene-root", type=Path, default=REPO_ROOT / "data" / "scenes" / "test")
    args = parser.parse_args(argv)

    data = pd.read_csv(args.csv or args.out / "results.csv")
    if args.mode:
        data = data[data["mode"].isin([*args.mode, "gt"])]
    gt, df = data[data["mode"] == "gt"], data[data["mode"] != "gt"]
    if df.empty:
        sys.exit("results.csv has no method runs yet")
    summary = summarize(df)
    args.table.parent.mkdir(parents=True, exist_ok=True)
    args.table.write_text(markdown(summary, gt, df), encoding="utf-8")
    args.figures.mkdir(parents=True, exist_ok=True)
    breakdown_figure(df, args.figures / "phase5_breakdown.png")
    missing = [r for r in df.run_id if not (args.out / r / "patches.npz").is_file()]
    if missing:
        print(f"scatter skipped: {len(missing)} runs have no patches.npz (copy them from the cluster)")
    else:
        scatter_figure(args.out, df, args.figures / "phase5_scatter.png")
    if args.grid:
        for mode in sorted(set(df["mode"])):
            grid_figure(args.out, args.scene_root, df, mode,
                        args.figures / ("phase5_grid.png" if mode == "untiled" else f"phase5_grid_{mode}.png"))
    print(f"wrote {args.table} and figures in {args.figures}")


if __name__ == "__main__":
    main()
