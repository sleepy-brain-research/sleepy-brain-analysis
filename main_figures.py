#!/usr/bin/env python3
"""Reproduce the four main figures from saved Stockholm Sleepy Brain tables.

Run all figures: python main_figures.py --data-dir private_inputs
Run one figure:  python main_figures.py --data-dir private_inputs --figure 4
See README.md for the input filenames. Figure 4 reads saved model coefficients.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from scipy import stats


INPUTS = {
    "participants": ("participants.csv", "participants(1).csv"),
    "pvs": ("pvs_paired_sessions.csv", "pvs_paired_sessions(1).csv"),
    "alps": ("alps_qc_approved.csv",),
    "fc": ("fc_metrics.csv",),
    "figure3": ("figure3_global_fc_change_by_age.csv",),
    "figure4": ("figure4_network_pair_model_sensitivity.csv",),
}
BUNDLED_DATA = Path(__file__).resolve().parent / "data"
AGE_GROUPS = ("Younger adults", "Older adults")
CONDITIONS = ("Normal sleep", "PSD")
FC_METRICS = {
    "mean_fc_z": "Mean FC z",
    "median_fc_z": "Median FC z",
    "mean_abs_fc_z": "Mean absolute FC z",
    "strength_variability_z": "FC-strength variability z",
}
RUN_PAIR_COUNTS = {"rest": 70, "sleepiness": 69}
ATLASES = {"schaefer-100": "Sch-100", "schaefer-1000": "Sch-1000"}
MODEL_SAMPLES = {
    "Core": 69,
    "Baseline-adjusted": 69,
    "Motion": 68,
    "GSV": 69,
    "Motion + GSV": 68,
}
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.labelsize": 12,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
}


def read_input(folder: Path, key: str, columns: tuple[str, ...]) -> pd.DataFrame:
    candidates = [folder / name for name in INPUTS[key]]
    for path in candidates:
        if path.is_file():
            break
    else:
        raise FileNotFoundError("Expected " + " or ".join(map(str, candidates)))

    frame = pd.read_csv(path, encoding="utf-8-sig")
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {', '.join(sorted(missing))}")
    frame = frame.loc[:, list(columns)].copy()
    if "participant_id" in frame:
        frame["participant_id"] = frame["participant_id"].astype("string").str.strip()
        if frame["participant_id"].isna().any() or frame["participant_id"].eq("").any():
            raise ValueError(f"{path.name} contains missing or blank participant IDs.")
    return frame


def as_numbers(
    frame: pd.DataFrame, columns: tuple[str, ...], label: str, *, allow_missing: bool = False
) -> None:
    for column in columns:
        values = pd.to_numeric(frame[column], errors="raise")
        observed = values.dropna() if allow_missing else values
        if not np.isfinite(observed.to_numpy(dtype=float)).all():
            raise ValueError(f"{label}: {column} contains missing or non-finite values.")
        frame[column] = values


def session_numbers(sessions: pd.Series) -> pd.Series:
    values = sessions.astype("string").str.strip().str.extract(r"^(?:ses-)?0?([12])$", expand=False)
    if values.isna().any():
        raise ValueError("Sessions must be 1 or 2 (also accepted: ses-1/2 or ses-01/02).")
    return values.astype(int)


def age_labels(values: pd.Series) -> pd.Series:
    labels = values.astype("string").str.strip().str.casefold().map({
        "young": AGE_GROUPS[0], "younger": AGE_GROUPS[0], "younger adults": AGE_GROUPS[0],
        "old": AGE_GROUPS[1], "older": AGE_GROUPS[1], "older adults": AGE_GROUPS[1],
    })
    if labels.isna().any():
        raise ValueError("An input table contains missing or unrecognized age groups.")
    return labels


def check_unique(frame: pd.DataFrame, keys: list[str], label: str) -> None:
    if frame.duplicated(keys).any():
        raise ValueError(f"{label} contains duplicate rows for {', '.join(keys)}.")


def check_counts(groups: pd.Series, expected: dict, label: str) -> None:
    actual = groups.value_counts().to_dict()
    if actual != expected:
        raise ValueError(f"{label}: expected {expected}, found {actual}. Check the input version.")


def load_participants(folder: Path) -> pd.DataFrame:
    frame = read_input(folder, "participants", ("participant_id", "AgeGroup", "Sl_cond"))
    check_unique(frame, ["participant_id"], "Participants")
    frame["age_group"] = age_labels(frame.pop("AgeGroup"))
    as_numbers(frame, ("Sl_cond",), "Participants")
    check_counts(frame["age_group"], dict(zip(AGE_GROUPS, (47, 39))), "Age groups")
    check_counts(frame["Sl_cond"], {1: 40, 2: 46}, "PSD sessions")
    return frame


def save_figure(fig: plt.Figure, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


# Figure 1: PVS and ALPS.

def draw_box_panel(
    ax: plt.Axes, groups: list[np.ndarray], labels: tuple[str, ...], colors: tuple[str, ...],
    ylabel: str, panel: str, seed: int,
) -> None:
    x = np.arange(1, len(groups) + 1)
    boxes = ax.boxplot(
        groups, positions=x, widths=0.50, patch_artist=True, showfliers=False,
        medianprops={"color": "#F28E2B", "linewidth": 1.7},
        whiskerprops={"color": "#202020", "linewidth": 1.4},
        capprops={"color": "#202020", "linewidth": 1.4},
    )
    rng = np.random.default_rng(seed)
    for box, color, position, values in zip(boxes["boxes"], colors, x, groups):
        box.set(facecolor=color, edgecolor=color, alpha=0.35, linewidth=1.4)
        jitter = np.clip(rng.normal(0.0, 0.040, len(values)), -0.12, 0.12)
        ax.scatter(position + jitter, values, s=28, color=color, alpha=0.72,
                   edgecolors="none", zorder=3)
    ax.set_xticks(x, labels)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color="#D9E1E8", linewidth=0.8, alpha=0.75)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(0.5, 1.035, panel, transform=ax.transAxes, ha="center", va="bottom", fontsize=15)


def figure1(folder: Path, participants: pd.DataFrame, out: Path) -> None:
    volumes = ("total_pvs_volume_mm3", "wm_pvs_density_percent")
    pvs = read_input(folder, "pvs", ("participant_id", "session", *volumes))
    pvs["session"] = session_numbers(pvs["session"])
    as_numbers(pvs, volumes, "PVS")
    check_unique(pvs, ["participant_id", "session"], "PVS")
    if not pvs.groupby("participant_id").size().eq(2).all() or pvs[list(volumes)].lt(0).any().any():
        raise ValueError("Expected nonnegative PVS measurements from both sessions per participant.")
    pvs = pvs.groupby("participant_id", as_index=False)[list(volumes)].mean()
    pvs = pvs.merge(participants, on="participant_id", how="left", validate="one_to_one")
    if pvs["age_group"].isna().any():
        raise ValueError("A PVS participant is missing from participants.csv.")
    check_counts(pvs["age_group"], dict(zip(AGE_GROUPS, (43, 38))), "PVS age groups")

    alps = read_input(folder, "alps", ("participant_id", "alps_mean"))
    as_numbers(alps, ("alps_mean",), "ALPS")
    check_unique(alps, ["participant_id"], "ALPS")
    alps = alps.merge(participants, on="participant_id", how="left", validate="one_to_one")
    if alps["Sl_cond"].isna().any():
        raise ValueError("An ALPS participant is missing from participants.csv.")
    # Diffusion MRI was acquired in session 2; Sl_cond identifies the PSD session.
    alps["dwi_condition"] = np.where(alps["Sl_cond"].eq(2), "PSD", "Normal sleep")
    alps = alps.sort_values("participant_id")
    check_counts(alps["age_group"], dict(zip(AGE_GROUPS, (16, 31))), "ALPS age groups")
    check_counts(alps["dwi_condition"], dict(zip(CONDITIONS, (26, 21))), "ALPS DWI conditions")

    age_colors = ("#4C9ACB", "#E88379")
    panels = (
        (pvs, volumes[0], "age_group", AGE_GROUPS, age_colors, "Mean total PVS volume (mm³)"),
        (pvs, volumes[1], "age_group", AGE_GROUPS, age_colors, "Mean WM PVS density (%)"),
        (alps, "alps_mean", "age_group", AGE_GROUPS, age_colors, "ALPS index"),
        (alps, "alps_mean", "dwi_condition", CONDITIONS, ("#77A89D", "#DDA34E"), "ALPS index"),
    )
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(12.2, 10.0))
        fig.suptitle("Perivascular MRI markers by age group and DWI sleep condition",
                     fontsize=16, y=0.985)
        for i, (ax, (data, value, group, labels, colors, ylabel)) in enumerate(zip(axes.flat, panels)):
            grouped = [data.loc[data[group].eq(label), value].to_numpy(float) for label in labels]
            draw_box_panel(ax, grouped, labels, colors, ylabel, "ABCD"[i], seed=1001 + i)
        fig.tight_layout(rect=(0, 0, 1, 0.955), h_pad=2.2, w_pad=2.2)
        save_figure(fig, out / "figure1_perivascular_markers")


# Figure 2: paired PSD minus normal sleep contrasts across runs and atlases.

def paired_fc_statistics(folder: Path, participants: pd.DataFrame) -> pd.DataFrame:
    fc = read_input(folder, "fc", ("participant_id", "session", "atlas", "task", *FC_METRICS))
    fc["session"] = session_numbers(fc["session"])
    as_numbers(fc, tuple(FC_METRICS), "FC", allow_missing=True)
    check_unique(fc, ["participant_id", "session", "atlas", "task"], "FC")
    if set(fc["atlas"]) != set(ATLASES) or set(fc["task"]) != set(RUN_PAIR_COUNTS):
        raise ValueError("Unexpected atlas or run in fc_metrics.csv.")
    fc = fc.merge(participants[["participant_id", "Sl_cond"]], on="participant_id",
                  how="left", validate="many_to_one")
    if fc["Sl_cond"].isna().any():
        raise ValueError("An FC participant is missing from participants.csv.")
    fc["condition"] = np.where(fc["session"].eq(fc["Sl_cond"]), "PSD", "Normal sleep")

    records = []
    for task, expected_n in RUN_PAIR_COUNTS.items():
        for atlas in ATLASES:
            subset = fc.loc[fc["task"].eq(task) & fc["atlas"].eq(atlas)]
            for metric in FC_METRICS:
                paired = subset.pivot(index="participant_id", columns="condition", values=metric)
                paired = paired.reindex(columns=CONDITIONS).dropna()
                normal, psd = paired["Normal sleep"], paired["PSD"]
                delta = psd - normal
                n = len(delta)
                if n != expected_n:
                    raise ValueError(f"{task}, {atlas}, {metric}: expected {expected_n} pairs, found {n}.")
                mean, sd = float(delta.mean()), float(delta.std(ddof=1))
                half_ci = stats.t.ppf(0.975, df=n - 1) * (sd / np.sqrt(n))
                p = stats.ttest_1samp(delta.to_numpy(float), popmean=0.0).pvalue
                records.append({
                    "task": task, "atlas": atlas, "metric": metric, "n": n,
                    "normal_mean": normal.mean(), "normal_sd": normal.std(ddof=1),
                    "psd_mean": psd.mean(), "psd_sd": psd.std(ddof=1),
                    "delta_mean": mean, "ci_low": mean - half_ci, "ci_high": mean + half_ci,
                    "p_value": p, "cohen_dz": mean / sd if sd > 0 else np.nan,
                })
    result = pd.DataFrame(records)
    result["q_value"] = stats.false_discovery_control(result["p_value"].to_numpy(), method="bh")
    result["fdr_significant"] = result["q_value"].lt(0.05)
    return result


def figure2(folder: Path, participants: pd.DataFrame, out: Path) -> None:
    result = paired_fc_statistics(folder, participants)
    labels = [
        f"{r.task} | {ATLASES[r.atlas]} | {FC_METRICS[r.metric]}"
        for r in result.itertuples(index=False)
    ]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(12.0, 9.3))
        for y, row in enumerate(result.itertuples(index=False)):
            color = "#D9822B" if row.fdr_significant else "#7D8B99"
            ax.errorbar(
                row.delta_mean, y, xerr=[[row.delta_mean - row.ci_low], [row.ci_high - row.delta_mean]],
                fmt="o", color=color, ecolor=color, markersize=6.5,
                elinewidth=1.25, capsize=2.5, capthick=1.25,
            )
        ax.axvline(0, color="#2F3E46", linewidth=1.0)
        ax.set_yticks(np.arange(len(result)), labels)
        ax.invert_yaxis()
        ax.set_xlabel("Mean paired difference, PSD − normal sleep (Fisher z)")
        ax.set_title("Global functional-connectivity changes after partial sleep deprivation",
                     fontsize=15, pad=12)
        ax.grid(axis="x", color="#D9E1E8", linewidth=0.8, alpha=0.75)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        save_figure(fig, out / "figure2_global_fc_changes")
    result.to_csv(out / "figure2_statistics.csv", index=False, float_format="%.10g")


# Figure 3: global FC changes by age group in the Schaefer-1000 sleepiness run.

def figure3(folder: Path, out: Path) -> None:
    values = ("normal_sleep_z", "psd_z", "delta_z")
    frame = read_input(folder, "figure3", ("participant_id", "age_group", "metric", *values))
    frame["age_group"] = age_labels(frame["age_group"])
    as_numbers(frame, values, "Figure 3")
    check_unique(frame, ["participant_id", "metric"], "Figure 3")
    if not np.allclose(frame["delta_z"], frame["psd_z"] - frame["normal_sleep_z"], atol=1e-12, rtol=0):
        raise ValueError("Figure 3: delta_z must equal PSD minus normal sleep.")
    if set(frame["metric"]) != set(FC_METRICS) or not frame.groupby("participant_id").size().eq(4).all():
        raise ValueError("Figure 3 requires all four metrics for each participant.")
    age_by_participant = frame[["participant_id", "age_group"]].drop_duplicates()
    check_unique(age_by_participant, ["participant_id"], "Figure 3 age assignment")
    check_counts(age_by_participant["age_group"], dict(zip(AGE_GROUPS, (37, 32))), "Figure 3 age groups")

    frame = frame.sort_values("participant_id")
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
    rng = np.random.default_rng(944)
    for ax, (metric, title) in zip(axes.flat, FC_METRICS.items()):
        subset = frame.loc[frame["metric"].eq(metric)]
        groups = [subset.loc[subset["age_group"].eq(age), "delta_z"].to_numpy(float) for age in AGE_GROUPS]
        box = ax.boxplot(groups, showfliers=False, widths=0.42, patch_artist=True,
                         medianprops={"color": "#233445", "linewidth": 1.4})
        for i, (values, color) in enumerate(zip(groups, ("#67B9DC", "#EB897A")), start=1):
            box["boxes"][i - 1].set(facecolor=color, alpha=0.47, edgecolor="#4A5660")
            ax.scatter(i + rng.uniform(-0.14, 0.14, len(values)), values, c=color,
                       alpha=0.76, s=12, linewidths=0, zorder=3)
        ax.axhline(0, color="#576571", linewidth=0.8, zorder=1)
        ax.grid(axis="y", alpha=0.22)
        ax.set(xticks=[1, 2], xticklabels=["Younger", "Older"], title=title,
               ylabel="PSD − normal sleep (Fisher z)")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Schaefer-1000 sleepiness-run FC change by age group")
    save_figure(fig, out / "figure3_global_fc_change_by_age")


# Figure 4: archived age coefficients, in the order stored in the model CSV.

def load_figure4(folder: Path) -> tuple[pd.DataFrame, list[str], pd.DataFrame]:
    numeric = ("pair_order", "model_order", "n", "beta", "ci_low", "ci_high", "p_value", "q_value")
    frame = read_input(folder, "figure4", ("network_pair", "model", *numeric))
    as_numbers(frame, numeric, "Figure 4")
    for field in ("network_pair", "model"):
        frame[field] = frame[field].astype("string").str.strip()
        if frame[field].isna().any() or frame[field].eq("").any():
            raise ValueError(f"Figure 4: missing {field} labels.")
    check_unique(frame, ["model", "network_pair"], "Figure 4")
    check_unique(frame, ["model_order", "pair_order"], "Figure 4")
    if len(frame) != 140 or set(frame["pair_order"]) != set(range(1, 29)):
        raise ValueError("Figure 4 requires 28 network pairs across five models (140 rows).")
    if set(frame["model"]) != set(MODEL_SAMPLES):
        raise ValueError("Figure 4: unexpected model labels.")
    if not frame["p_value"].between(0, 1).all() or not frame["q_value"].between(0, 1).all():
        raise ValueError("Figure 4: p and q values must lie between 0 and 1.")
    if not (frame["ci_low"].le(frame["beta"]) & frame["beta"].le(frame["ci_high"])).all():
        raise ValueError("Figure 4: a coefficient is outside its confidence interval.")

    pair_order = frame[["pair_order", "network_pair"]].drop_duplicates().sort_values("pair_order")
    check_unique(pair_order, ["pair_order"], "Figure 4 pair order")
    check_unique(pair_order, ["network_pair"], "Figure 4 pair labels")
    summary = []
    for index, (model, expected_n) in enumerate(MODEL_SAMPLES.items(), start=1):
        group = frame.loc[frame["model"].eq(model)]
        if len(group) != 28 or not group["model_order"].eq(index).all():
            raise ValueError(f"Figure 4: unexpected row count or model order for {model}.")
        if not group["n"].eq(expected_n).all():
            raise ValueError(f"Figure 4: expected original model n={expected_n} for {model}.")
        summary.append({
            "model": model, "n_network_pairs": len(group),
            "uncorrected_p_lt_0_05": int(group["p_value"].lt(0.05).sum()),
            "fdr_q_lt_0_05": int(group["q_value"].lt(0.05).sum()),
            "minimum_q": group["q_value"].min(),
            "minimum_beta": group["beta"].min(), "maximum_beta": group["beta"].max(),
        })
    beta = frame.pivot(index="model_order", columns="pair_order", values="beta")
    beta = beta.reindex(index=range(1, 6), columns=range(1, 29))
    return beta, pair_order["network_pair"].tolist(), pd.DataFrame(summary)


def figure4(folder: Path, out: Path) -> None:
    beta, pair_names, summary = load_figure4(folder)
    labels = [
        name.replace("Salience/Ventral Attention", "SalienceVentralAttention")
        .replace("Dorsal Attention", "DorsalAttention").replace(" – ", "-\n")
        for name in pair_names
    ]
    limit = math.ceil(np.abs(beta.to_numpy()).max() * 100) / 100 or 0.01
    cmap = LinearSegmentedColormap.from_list(
        "network_age_coefficient", ("#2166AC", "#F7F7F7", "#B2182B"), N=401
    )
    fig, ax = plt.subplots(figsize=(15, 5.7))
    mesh = ax.pcolormesh(
        np.arange(29), np.arange(6), beta.to_numpy(), cmap=cmap, vmin=-limit, vmax=limit,
        shading="flat", edgecolors=(1, 1, 1, 0.30), linewidth=0.35,
    )
    ax.set_xticks(np.arange(28) + 0.5, labels, rotation=90, fontsize=8)
    ax.set_yticks(np.arange(5) + 0.5, list(MODEL_SAMPLES), fontsize=10)
    ax.tick_params(length=0)
    ax.set(xlim=(0, 28), ylim=(5, 0))
    ax.set_title("Young-versus-older coefficients for Schaefer-1000 sleepiness "
                 "Yeo-7 network-pair FC change", pad=14, fontsize=13)
    scale = fig.colorbar(mesh, ax=ax, fraction=0.025, pad=0.025, aspect=14)
    scale.set_label("Beta (Fisher z)")
    fig.tight_layout()
    save_figure(fig, out / "figure4_network_pair_model_sensitivity")
    summary.to_csv(out / "figure4_model_statistics.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("private_inputs"),
                        help="Folder containing private plotting CSVs (default: private_inputs).")
    parser.add_argument("--plot-inputs", type=Path,
                        help="Optional alternative folder for Figures 1–3 CSVs, such as "
                             "outputs/tables/private_plot_inputs. Figure 4 uses its bundled CSV "
                             "unless a copy is in --data-dir.")
    parser.add_argument("--out", type=Path, default=Path("outputs/figures"),
                        help="Output folder for PNG, PDF, and statistics CSVs.")
    parser.add_argument("--figure", choices=("all", "1", "2", "3", "4"), default="all")
    args = parser.parse_args()
    folder = args.plot_inputs or args.data_dir
    selected = ("1", "2", "3", "4") if args.figure == "all" else (args.figure,)
    try:
        args.out.mkdir(parents=True, exist_ok=True)
        if "1" in selected or "2" in selected:
            participants = load_participants(folder)
            if "1" in selected:
                figure1(folder, participants, args.out)
            if "2" in selected:
                figure2(folder, participants, args.out)
        if "3" in selected:
            figure3(folder, args.out)
        if "4" in selected:
            # Keep supporting explicit local copies, including the original layout.
            has_local_coefficients = any(
                (args.data_dir / name).is_file() for name in INPUTS["figure4"]
            )
            coefficients_dir = args.data_dir if has_local_coefficients else BUNDLED_DATA
            figure4(coefficients_dir, args.out)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Could not generate requested figures: {error}\n")
    print(f"Saved Figures {', '.join(selected)} to {args.out.resolve()}")


if __name__ == "__main__":
    main()
