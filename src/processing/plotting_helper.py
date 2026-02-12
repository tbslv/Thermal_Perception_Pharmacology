"""
plotting_helper.py

Central place for all plotting utilities used across the project.

This file consolidates:
- legacy lick raster panel plotting (3 animals × 3 days)
- group-level performance/rate plots
- injection-effect helper functions (annotation + selection)
- probe tip location plots (requires AllenSDK; gracefully errors if missing)
- outline plotting helpers for structure masks

Most functions accept a `config` dict parsed from config.yaml.
They are written to be reasonably "drop-in" compatible with your existing
plotting_engine.py / develops.ipynb workflow.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.collections import LineCollection
from matplotlib.ticker import AutoMinorLocator
from matplotlib import rcParams

import seaborn as sns

# Optional deps used only in some plotting functions
try:
    import pandas as pd  # type: ignore
except Exception:  # pragma: no cover
    pd = None  # type: ignore


# =============================================================================
# AXIS LAYOUT HELPERS
# =============================================================================

def placeAxesOnGrid(
    fig: plt.Figure,
    dim: Tuple[int, int] = (1, 1),
    xspan: Tuple[float, float] = (0.0, 1.0),
    yspan: Tuple[float, float] = (0.0, 1.0),
    wspace: Optional[float] = None,
    hspace: Optional[float] = None,
) -> List[plt.Axes]:
    """
    Place a grid of axes inside a portion of a figure using an outer 100×100 GridSpec.

    Parameters
    ----------
    fig:
        Matplotlib Figure.
    dim:
        (rows, cols) inside the requested span.
    xspan, yspan:
        Fractions of the figure (0..1). yspan is top->bottom in the original legacy code.
    wspace, hspace:
        Inner whitespace between subplots.

    Returns
    -------
    list of Axes
    """
    outer_grid = gridspec.GridSpec(100, 100)

    inner_grid = gridspec.GridSpecFromSubplotSpec(
        dim[0],
        dim[1],
        subplot_spec=outer_grid[
            int(100 * yspan[0]) : int(100 * yspan[1]),
            int(100 * xspan[0]) : int(100 * xspan[1]),
        ],
        wspace=wspace,
        hspace=hspace,
    )

    axes: List[plt.Axes] = []
    for idx in range(dim[0] * dim[1]):
        ax = plt.Subplot(fig, inner_grid[idx])
        fig.add_subplot(ax)
        axes.append(ax)

    return axes


def cleanAxes(ax: plt.Axes, total: bool = False) -> None:
    """Legacy helper to hide ticks/spines."""
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if total:
        ax.set_frame_on(False)


# =============================================================================
# LEGACY LICK RASTER PANEL
# =============================================================================

def resolve_animal_session_indices(
    data_df: "pd.DataFrame",
    animal_ids: Sequence[str],
    session_idx: int = 0,
) -> List[int]:
    """
    For each animal_id, return the global index of the session to plot.

    Notes
    -----
    The legacy code stores session-level data in flat Python lists:
    `licks`, `first_licks_tot`, `traces_tot`, etc.
    This helper maps an animal_id + session_idx into the corresponding list index.

    The engine assumes each animal contributes at least 3 rows (days).
    """
    if pd is None:
        raise RuntimeError("pandas is required for resolve_animal_session_indices")

    indices: List[int] = []
    for aid in animal_ids:
        rows = data_df.index[data_df["animal_id"] == aid].tolist()

        # legacy plotting expects 3 consecutive sessions (days) per animal
        if len(rows) < (session_idx + 3):
            raise ValueError(
                f"Animal {aid} does not have enough sessions to plot "
                f"(has {len(rows)}, needs ≥ {session_idx + 3})."
            )

        indices.append(rows[session_idx])

    return indices


def plot_legacy_lickraster_panel(
    animal_ids: Sequence[str],
    licks: Sequence[np.ndarray],
    first_licks_tot: Sequence[np.ndarray],
    first_licks_trials_tot: Sequence[np.ndarray],
    traces_tot: Sequence[np.ndarray],
    data_df: "pd.DataFrame",
    figures_root: Union[str, Path],
    session_idx: int = 0,
) -> Path:
    """
    Reproduce the legacy 3-session lick raster + temperature panel.

    Saves:
        reports/figures/lickraster/<ani1>_vs_<ani2>_vs_<ani3>/sessionXX_lickraster.png
    """
    if pd is None:
        raise RuntimeError("pandas is required for plot_legacy_lickraster_panel")

    assert len(animal_ids) == 3, "Exactly 3 animal_ids required"
    figures_root = Path(figures_root)

    animals = resolve_animal_session_indices(data_df, animal_ids, session_idx=session_idx)

    # ------------------------
    # STYLE (legacy)
    # ------------------------
    red = [0.8784, 0.0863, 0.1686]
    blue = [0, 0.0032, 0.6471]
    colors = [blue, red, "black"]

    plt.style.use("default")

    rcParams["font.family"] = "Arial"
    rcParams["axes.linewidth"] = 1
    rcParams["lines.linewidth"] = 0.5
    rcParams["font.size"] = 7
    rcParams["figure.dpi"] = 300
    rcParams["xtick.labelsize"] = 7
    rcParams["ytick.labelsize"] = 7
    rcParams["errorbar.capsize"] = 3
    rcParams["xtick.major.width"] = 1
    rcParams["xtick.minor.width"] = 1
    rcParams["ytick.major.width"] = 1
    rcParams["ytick.minor.width"] = 1

    size = 0.1

    # ------------------------
    # FIGURE & AXES
    # ------------------------
    fig = plt.figure(figsize=(4, 1.7))

    ax1 = placeAxesOnGrid(fig, dim=(1, 3), yspan=(0, 0.15), xspan=(0, 1))
    ax2 = placeAxesOnGrid(fig, dim=(1, 3), yspan=(0.18, 0.38), xspan=(0, 1))
    ax2_1 = placeAxesOnGrid(fig, dim=(1, 3), yspan=(0.4, 0.6), xspan=(0, 1))
    ax2_2 = placeAxesOnGrid(fig, dim=(1, 3), yspan=(0.62, 0.82), xspan=(0, 1))

    sns.despine(fig, offset=1)

    # ------------------------
    # TEMPERATURE TRACES
    # ------------------------
    for i in range(3):
        ax1[i].axhline(32, color="black", ls="--", lw=0.5)

    # NOTE: legacy averages the first 49 trials
    ax1[0].plot(np.mean(traces_tot[animals[0]][:49], axis=0), color=colors[0])
    ax1[1].plot(np.mean(traces_tot[animals[1]][:49], axis=0), color=colors[1])

    ax1[0].text(1500, 33.5, "32 °C", color=colors[0])
    ax1[0].text(7500, 22.5, "27 °C", color=colors[0])
    ax1[1].text(8000, 34.5, "42 °C", color=colors[1])
    ax1[2].text(8000, 34.5, "20 Hz", color=colors[2])

    # ------------------------
    # RASTERS
    # ------------------------
    for i in range(3):
        animal = animals[i]

        for ax, idx in zip([ax2, ax2_1, ax2_2], [animal, animal + 1, animal + 2]):
            # background raster
            ax[i].scatter(
                np.where(np.vstack(licks[idx])[:50, :] == 1)[1],
                np.where(np.vstack(licks[idx])[:50, :] == 1)[0],
                s=size,
                color="lightgrey",
                marker=".",
            )
            # first lick times
            ax[i].scatter(
                first_licks_tot[idx],
                first_licks_trials_tot[idx],
                s=size,
                color=colors[i],
            )

            ax[i].axvline(5000, color="black", ls="--", lw=0.5)
            ax[i].set_xlim(3000, 15000)

        # temperature axis cleanup
        ax1[i].set_xlim(3000, 15000)
        ax1[i].set_ylim(26, 43)
        ax1[i].set_xticks([])
        ax1[i].set_yticks([])

        for spine_name in ["bottom", "right", "top", "left"]:
            ax1[i].spines[spine_name].set_visible(False)

        # raster axes cleanup
        for ax in [ax2, ax2_1, ax2_2]:
            ax[i].spines["right"].set_visible(False)
            ax[i].spines["top"].set_visible(False)

        ax2[i].spines["bottom"].set_visible(False)
        ax2_1[i].spines["bottom"].set_visible(False)

        ax2[i].set_xlim(3000, 15000)
        ax2[i].set_xticks([])
        ax2_1[i].set_xlim(3000, 15000)
        ax2_1[i].set_xticks([])

        if i == 0:
            # day labels on the left-most column (legacy style)
            for ax_day, label in zip([ax2[i], ax2_1[i], ax2_2[i]], ["1", "2", "3"]):
                ax_day.set_yticks([0, 25, 50], minor=True)
                ax_day.set_yticklabels([], minor=False)
                ax_day.set_yticklabels(["", label, ""], minor=True, color="black", rotation=0)
                ax_day.tick_params(axis="y", which="minor", left=False)
                ax_day.set_ylim(0, 50)
            ax2_1[i].set_ylabel("day")
        else:
            cleanAxes(ax2[i], total=True)
            cleanAxes(ax2_1[i], total=True)
            ax2_2[i].spines["left"].set_visible(False)
            ax2_2[i].set_yticks([])
            ax2_2[i].set_yticklabels([])

        ax2_2[i].set_xticks(np.arange(1000, 19000, 4000))
        ax2_2[i].set_xticklabels(np.arange(-4, 14, 4))
        ax2_2[i].xaxis.set_minor_locator(AutoMinorLocator(2))
        ax2_2[i].set_xlabel("time (s)")
        ax2_2[i].set_xlim(2999.999, 15000)

    # ------------------------
    # SAVE
    # ------------------------
    save_dir = figures_root / "lickraster" / "_vs_".join(animal_ids)
    save_dir.mkdir(parents=True, exist_ok=True)

    save_path = save_dir / f"session{session_idx:02d}_lickraster.png"
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return save_path


# =============================================================================
# INJECTION SESSION DATA HELPERS
# =============================================================================

def _parse_session_list(value: Any) -> List[Any]:
    """Parse a session list from a CSV cell that might be a list-like string."""
    if isinstance(value, str):
        s = value.strip()
        if s.startswith("[") and s.endswith("]"):
            s = s[1:-1]
        s = s.replace("'", "").replace('"', "")
        parts = [p.strip() for p in s.split(",") if p.strip()]
        return parts
    if isinstance(value, (list, tuple, np.ndarray)):
        return list(value)
    return []


def build_injection_session_dataframe(
    injection_sessions: "pd.DataFrame",
    session_dataframe: "pd.DataFrame",
    animal_col: str = "Animal_ID",
    sessions_col: str = "Testing sessions",
    stimulus_col: str = "Stimulus",
    session_animal_col: str = "animal_id",
    session_id_col: str = "session_id",
) -> "pd.DataFrame":
    """
    Return only those rows of `session_dataframe` that are listed in `injection_sessions`.

    This is a direct implementation of develops.ipynb (with a small robustness upgrade):
    we preserve the order of sessions per animal and add:
      - `session_order` (0,1,2,...) based on the injection sheet order
      - `Stimulus` (if present in injection_sessions)
    """
    if pd is None:
        raise RuntimeError("pandas is required for build_injection_session_dataframe")

    rows: List["pd.DataFrame"] = []

    # Make matching easier
    sdf = session_dataframe.copy()
    # keep a string view and a numeric view
    sdf["_session_id_str"] = sdf[session_id_col].astype(str)

    for _, row in injection_sessions.iterrows():
        animal_id = row.get(animal_col)
        sessions = _parse_session_list(row.get(sessions_col))

        for order, sess in enumerate(sessions):
            sess_str = str(sess).strip()
            # try numeric too (handles "12" vs 12)
            try:
                sess_int = int(sess_str)
            except Exception:
                sess_int = None

            mask = (sdf[session_animal_col] == animal_id) & (
                (sdf["_session_id_str"] == sess_str) |
                ((sess_int is not None) & (pd.to_numeric(sdf["_session_id_str"], errors="coerce") == sess_int))
            )

            matches = sdf.loc[mask].drop(columns=["_session_id_str"])
            if matches.empty:
                continue

            matches = matches.copy()
            matches["session_order"] = order

            if stimulus_col in injection_sessions.columns:
                matches["Stimulus"] = row.get(stimulus_col)

            rows.append(matches)

    if rows:
        out = pd.concat(rows, ignore_index=True)
        return out
    return pd.DataFrame(columns=session_dataframe.columns)


def annotate_injection_effects(
    session_df: "pd.DataFrame",
    injection_sessions: "pd.DataFrame",
    animal_col: str = "animal_id",
    inj_animal_col: str = "Animal_ID",
    hr_col: str = "hr",
    fr_col: str = "fr",
    stimulus_col: str = "Stimulus",
    percent_correct_mode: str = "hr_minus_fr",
) -> "pd.DataFrame":
    """
    Reindex sessions per animal, compute effect sizes, and annotate stimulus type.

    Adds / updates columns:
    - session_id_raw (original session_id)
    - session_id (reindexed per animal 0..N-1)
    - effectsize (HR session 0 - session 1, clipped at 0)
    - percent_corr
    - effect_percent (percent_corr session 0 - session 1)
    - Stimulus (from injection_sessions)

    Parameters
    ----------
    percent_correct_mode:
        - "avg_hr_cr": percent_corr = (HR + (1-FR))/2  (recommended)
        - "hr_minus_fr": percent_corr = HR - FR
    """
    if pd is None:
        raise RuntimeError("pandas is required for annotate_injection_effects")

    df = session_df.copy()

    # keep original id
    if "session_id_raw" not in df.columns:
        df["session_id_raw"] = df["session_id"]

    # compute percent correct
    if percent_correct_mode == "hr_minus_fr":
        df["percent_corr"] = df[hr_col] - df[fr_col]
    else:
        df["percent_corr"] = (df[hr_col] + (1 - df[fr_col])) / 2

    # Ensure session sortability
    df["_session_id_num"] = pd.to_numeric(df["session_id_raw"], errors="coerce")

    for animal_id, idx in df.groupby(animal_col).groups.items():
        idx = list(idx)

        # sort sessions per animal
        sub = df.loc[idx].copy()
        # primary sort numeric if available else keep current order
        if sub["_session_id_num"].notna().any():
            sub = sub.sort_values("_session_id_num")
        else:
            # if we have an explicit session_order (from build_injection_session_dataframe), use it
            if "session_order" in sub.columns:
                sub = sub.sort_values("session_order")

        # reindex 0..N-1
        new_order = np.arange(sub.shape[0])
        df.loc[sub.index, "session_id"] = new_order

        # compute effects between session 0 and 1 when available
        hr0 = sub.loc[sub.index[new_order == 0], hr_col].values
        hr1 = sub.loc[sub.index[new_order == 1], hr_col].values

        if len(hr0) >= 0 and len(hr1) >= 0:
            effect_hr = float(hr0[0] - hr1[0])
        else:
            effect_hr = np.nan

        if not np.isnan(effect_hr) and effect_hr < 0:
            effect_hr = 0.0

        pc0 = sub.loc[sub.index[new_order == 0], "percent_corr"].values
        pc1 = sub.loc[sub.index[new_order == 1], "percent_corr"].values
        if len(pc0) >= 0 and len(pc1) >= 0:
            effect_percent = float(pc0[0] - pc1[0])
        else:
            effect_percent = np.nan

        df.loc[sub.index, "effectsize"] = effect_hr
        df.loc[sub.index, "effect_percent"] = effect_percent

        # stimulus annotation
        stim = injection_sessions.loc[
            injection_sessions[inj_animal_col] == animal_id, stimulus_col
        ].values
        if len(stim) > 0:
            df.loc[sub.index, "Stimulus"] = stim[0]

    df = df.drop(columns=["_session_id_num"])
    return df


# =============================================================================
# GROUP-LEVEL PLOTS (RATES / PERCENT CORRECT)
# =============================================================================

def _apply_legacy_style(linewidth: float = 0.5) -> None:
    """Apply the legacy plotting style used across the notebook/scripts."""
    plt.style.use("default")
    rcParams["font.family"] = "Arial"
    rcParams["axes.linewidth"] = linewidth
    rcParams["lines.linewidth"] = linewidth
    rcParams["font.size"] = 7
    rcParams["figure.dpi"] = 300
    rcParams["xtick.labelsize"] = 7
    rcParams["ytick.labelsize"] = 7
    rcParams["errorbar.capsize"] = 3
    rcParams["xtick.major.width"] = linewidth
    rcParams["xtick.minor.width"] = linewidth
    rcParams["ytick.major.width"] = linewidth
    rcParams["ytick.minor.width"] = linewidth


def rates(
    data_df: "pd.DataFrame",
    show: bool = True,
    savepath: Optional[Union[str, Path]] = None,
) -> Tuple[plt.Figure, List[plt.Axes]]:
    """
    Plot % correct trajectories for Cooling, Warming, and Acoustic groups.

    This is the legacy figure used in plotting_helper.py (kept for compatibility).
    """
    if pd is None:
        raise RuntimeError("pandas is required for rates")

    data_df = data_df.copy()
    data_df.loc[:, "percent_corr"] = (data_df.hr + (1 - data_df.fr)) / 2

    _apply_legacy_style(linewidth=0.5)

    red = [0.8784, 0.0863, 0.1686]
    blue = [0, 0.0032, 0.6471]

    fig = plt.figure(figsize=(4.5, 1.5))
    ax_list = placeAxesOnGrid(fig, dim=(1, 3), yspan=(0, 1), wspace=0.4)

    # Cooling
    for ani in [
        "SNA-061774", "SNA-061775", "SNA-061776",
        "JPCM-02879", "JPCM-02881", "JPCM-02882",
    ]:
        ax_list[0].plot(
            [0, 1, 2],
            data_df.loc[data_df.animal_id == ani, "percent_corr"],
            color=blue, marker="o", markersize=2, alpha=0.75, lw=0.5
        )
    for ani in ["JPCM-06669", "JPCM-06699"]:
        ax_list[0].plot(
            [0, 1],
            data_df.loc[data_df.animal_id == ani, "percent_corr"],
            color=blue, marker="x", markersize=2, alpha=0.75, lw=0.5
        )
    ax_list[0].set_title("Cooling (n=8)", color=blue, fontsize=7)

    # Warming
    for ani in [
        "JPO-002300", "SNA-064220", "JPO-002302",
        "JPO-002299", "JPCM-02742", "JPCM-02736",
    ]:
        ax_list[1].plot(
            [0, 1, 2],
            data_df.loc[data_df.animal_id == ani, "percent_corr"],
            color=red, marker="o", markersize=2, alpha=0.75, lw=0.5
        )
    for ani in [
        "JPCM-06671", "JPCM-06573", "JPCM-06609",
        "JPCM-06611", "JPCM-06697",
    ]:
        ax_list[1].plot(
            [0, 1],
            data_df.loc[data_df.animal_id == ani, "percent_corr"],
            color=red, marker="x", markersize=2, alpha=0.75, lw=0.5
        )
    ax_list[1].set_title("Warming (n=11)", color=red, fontsize=7)

    # Acoustic
    for ani in ["SNA-061777", "SNA-056313", "SNA-056316"]:
        ax_list[2].plot(
            [0, 1, 2],
            data_df.loc[data_df.animal_id == ani, "percent_corr"],
            color="grey", marker="o", markersize=2, alpha=0.75, lw=0.5
        )
    ax_list[2].set_title("Acoustic (n=3)", color="grey", fontsize=7)

    for i in range(3):
        ax_list[i].set_ylim(-0.1, 1.1)
        ax_list[i].set_yticks([0, 0.5, 1])
        ax_list[i].set_xticks([0, 1, 2])
        ax_list[i].set_xticklabels(["Ringer", "Muscimol", "Ringer"])

        if i == 0:
            ax_list[i].set_ylabel("% correct", labelpad=1.5)
            ax_list[i].set_yticklabels(["0", "50", "100"])
        else:
            ax_list[i].set_yticklabels(["", "", ""])

    sns.despine()

    if savepath is not None:
        savepath = Path(savepath)
        savepath.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(savepath, dpi=300, bbox_inches="tight")

    if show:
        plt.show()

    return fig, ax_list


def plot_percent_correct_trajectories(
    session_dataframe_injections: "pd.DataFrame",
    config: Mapping[str, Any],
    save_name: str = "percent_correct_overdays",
    save_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """
    Plot percent correct trajectories (Cooling, Warming, Acoustic) and save.

    This is a direct port of develops.ipynb.
    """
    if pd is None:
        raise RuntimeError("pandas is required for plot_percent_correct_trajectories")

    df = session_dataframe_injections.copy()
    if "percent_corr" not in df.columns:
        df["percent_corr"] = (df.hr + (1 - df.fr)) / 2

    _apply_legacy_style(linewidth=0.5)

    red = [0.8784, 0.0863, 0.1686]
    blue = [0, 0.0032, 0.6471]

    fig = plt.figure(figsize=(4, 1))
    ax_list = placeAxesOnGrid(fig, dim=(1, 3), yspan=(0, 1), wspace=0.4)

    # Cooling
    for ani in [
        "SNA-061774", "SNA-061775", "SNA-061776",
        "JPCM-02879", "JPCM-02881", "JPCM-02882",
    ]:
        ax_list[0].plot(
            [0, 1, 2],
            df.loc[df.animal_id == ani, "percent_corr"],
            color=blue, marker="o", markersize=2, alpha=0.75, lw=0.5,
        )
    for ani in ["JPCM-06669", "JPCM-06699"]:
        ax_list[0].plot(
            [0, 1],
            df.loc[df.animal_id == ani, "percent_corr"],
            color=blue, marker="x", markersize=2, alpha=0.75, lw=0.5,
        )
    ax_list[0].set_title("Cooling (n=8)", color=blue, fontsize=7)

    # Warming
    for ani in [
        "JPO-002300", "SNA-064220", "JPO-002302",
        "JPO-002299", "JPCM-02742", "JPCM-02736",
    ]:
        ax_list[1].plot(
            [0, 1, 2],
            df.loc[df.animal_id == ani, "percent_corr"],
            color=red, marker="o", markersize=2, alpha=0.75, lw=0.5,
        )
    for ani in [
        "JPCM-06671", "JPCM-06573", "JPCM-06609",
        "JPCM-06611", "JPCM-06697",
    ]:
        ax_list[1].plot(
            [0, 1],
            df.loc[df.animal_id == ani, "percent_corr"],
            color=red, marker="x", markersize=2, alpha=0.75, lw=0.5,
        )
    ax_list[1].set_title("Warming (n=11)", color=red, fontsize=7)

    # Acoustic
    for ani in ["SNA-061777", "SNA-056313", "SNA-056316"]:
        ax_list[2].plot(
            [0, 1, 2],
            df.loc[df.animal_id == ani, "percent_corr"],
            color="grey", marker="o", markersize=2, alpha=0.75, lw=0.5,
        )
    ax_list[2].set_title("Acoustic (n=3)", color="grey", fontsize=7)

    # axes formatting
    for i in range(3):
        ax_list[i].set_ylim(-0.1, 1.1)

        # minor + major ticks (fixing a small bug in the notebook)
        ax_list[i].set_yticks([0, 0.5, 1], minor=False)
        ax_list[i].set_yticks([0, 0.25, 0.5, 0.75, 1], minor=True)

        if i == 0:
            ax_list[i].set_ylabel("% correct", labelpad=1.5)
            ax_list[i].set_yticklabels(["0", "50", "100"])
        else:
            ax_list[i].set_yticklabels(["", "", ""])

        ax_list[i].set_xticks([0, 1, 2])
        ax_list[i].set_xticklabels(["Ringer", "Muscimol", "Ringer"])
        ax_list[i].set_xlabel("")

    sns.despine()
    plt.tight_layout()

    # save
    if save_dir is None:
        base = Path(config["paths"]["project_root"])
        save_dir = base / "reports" / "figures"
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    save_path = save_dir / f"{save_name}.png"
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_rate_trajectories(
    session_dataframe_injections: "pd.DataFrame",
    config: Mapping[str, Any],
    save_name: str = "rates_cooling_warming_acoustic",
    save_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """
    Plot HR and FR trajectories for Cooling, Warming, and Acoustic groups.
    Ported from develops.ipynb.
    """
    if pd is None:
        raise RuntimeError("pandas is required for plot_rate_trajectories")

    df = session_dataframe_injections.copy()
    _apply_legacy_style(linewidth=0.5)

    red = [0.8784, 0.0863, 0.1686]
    blue = [0, 0.0032, 0.6471]

    fig = plt.figure(figsize=(4, 1))
    ax_list = placeAxesOnGrid(fig, dim=(1, 3), yspan=(0, 1), wspace=0.4)

    # Cooling
    for ani in [
        "SNA-061774", "SNA-061775", "SNA-061776",
        "JPCM-02879", "JPCM-02881", "JPCM-02882",
    ]:
        ax_list[0].plot([0, 1, 2], df.loc[df.animal_id == ani, "hr"],
                        color=blue, marker="o", markersize=2, alpha=0.75, lw=0.5)
        ax_list[0].plot([0, 1, 2], df.loc[df.animal_id == ani, "fr"],
                        color=blue, marker="D", markersize=2, alpha=0.75, lw=0.5)
    ax_list[0].set_title("Cooling", color=blue)

    # Warming
    for ani in [
        "JPO-002300", "SNA-064220", "JPO-002302",
        "JPO-002299", "JPCM-02742", "JPCM-02736",
    ]:
        ax_list[1].plot([0, 1, 2], df.loc[df.animal_id == ani, "hr"],
                        color=red, marker="o", markersize=2, alpha=0.75, lw=0.5)
        ax_list[1].plot([0, 1, 2], df.loc[df.animal_id == ani, "fr"],
                        color=red, marker="D", markersize=2, alpha=0.75, lw=0.5)
    ax_list[1].set_title("Warming", color=red)

    # Acoustic
    for ani in ["SNA-061777", "SNA-056313", "SNA-056316"]:
        ax_list[2].plot([0, 1, 2], df.loc[df.animal_id == ani, "hr"],
                        color="grey", marker="o", markersize=2, alpha=0.75, lw=0.5)
        ax_list[2].plot([0, 1, 2], df.loc[df.animal_id == ani, "fr"],
                        color="grey", marker="D", markersize=2, alpha=0.75, lw=0.5)
    ax_list[2].set_title("Acoustic", color="grey")

    for i in range(3):
        ax_list[i].set_ylim(-0.1, 1.1)
        ax_list[i].set_yticks([0, 0.5, 1], minor=False)
        ax_list[i].set_yticks([0, 0.25, 0.5, 0.75, 1], minor=True)

        if i == 0:
            ax_list[i].set_ylabel("Rates (%)", labelpad=1.5)
            ax_list[i].set_yticklabels(["0", "50", "100"])
        else:
            ax_list[i].set_yticklabels(["", "", ""])

        ax_list[i].set_xticks([0, 1, 2])
        ax_list[i].set_xticklabels(["Ringer", "Muscimol", "Ringer"])
        ax_list[i].set_xlabel("")

    sns.despine()

    if save_dir is None:
        base = Path(config["paths"]["project_root"])
        save_dir = base / "reports" / "figures"
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    save_path = save_dir / f"{save_name}.png"
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_rate_trajectories_batch2(
    session_dataframe_injections: "pd.DataFrame",
    config: Mapping[str, Any],
    save_name: str = "rates_cooling_warming_acoustic_batch2",
    save_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """
    Plot HR/FR trajectories for batch-2 animals (Pre → Muscimol only).
    Ported from develops.ipynb.
    """
    if pd is None:
        raise RuntimeError("pandas is required for plot_rate_trajectories_batch2")

    df = session_dataframe_injections.copy()
    _apply_legacy_style(linewidth=0.5)

    red = [0.8784, 0.0863, 0.1686]
    blue = [0, 0.0032, 0.6471]

    fig = plt.figure(figsize=(4, 1))
    ax_list = placeAxesOnGrid(fig, dim=(1, 3), yspan=(0, 1), wspace=0.4)

    # Cooling batch2
    for ani in ["JPCM-06669", "JPCM-06699"]:
        ax_list[0].plot([0, 1], df.loc[df.animal_id == ani, "hr"],
                        color=blue, marker="o", markersize=2, alpha=0.75, lw=0.5)
        ax_list[0].plot([0, 1], df.loc[df.animal_id == ani, "fr"],
                        color=blue, marker="D", markersize=2, alpha=0.75, lw=0.5)
    ax_list[0].set_title("Cooling", color=blue)

    # Warming batch2
    for ani in ["JPCM-06671", "JPCM-06573", "JPCM-06609", "JPCM-06611", "JPCM-06697"]:
        ax_list[1].plot([0, 1], df.loc[df.animal_id == ani, "hr"],
                        color=red, marker="o", markersize=2, alpha=0.75, lw=0.5)
        ax_list[1].plot([0, 1], df.loc[df.animal_id == ani, "fr"],
                        color=red, marker="D", markersize=2, alpha=0.75, lw=0.5)
    ax_list[1].set_title("Warming", color=red)

    ax_list[2].set_title("Acoustic", color="grey")

    for i in range(3):
        ax_list[i].set_ylim(-0.1, 1.1)
        ax_list[i].set_yticks([0, 0.5, 1])
        ax_list[i].set_xticks([0, 1])
        ax_list[i].set_xticklabels(["Pre", "Muscimol"])

        if i == 0:
            ax_list[i].set_ylabel("Rates (%)", labelpad=1.5)
            ax_list[i].set_yticklabels(["0", "50", "100"])
        else:
            ax_list[i].set_yticklabels(["", "", ""])

    sns.despine()

    if save_dir is None:
        base = Path(config["paths"]["project_root"])
        save_dir = base / "reports" / "figures"
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    save_path = save_dir / f"{save_name}.png"
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return save_path


# =============================================================================
# PROBE TIP / EFFECT PLOTS
# =============================================================================

def plot_ap_effect_scatter(
    files: Sequence[str],
    session_dataframe_injections: "pd.DataFrame",
    config: Mapping[str, Any],
    batch2: Sequence[str],
    save_name: str = "effect_AP_scatter",
    save_dir: Optional[Union[str, Path]] = None,
):
    """
    Build AP/effect dataframe from probe tip locations and plot effect_percent vs AP.

    Requires per-animal file: <raw_dir>/<animal_id>/probe_points.mat
    """
    if pd is None:
        raise RuntimeError("pandas is required for plot_ap_effect_scatter")

    import scipy.io as sio  # local import

    dat = pd.DataFrame(
        columns=["animal_id", "AP", "ML", "stim", "effectsize", "percent_corr", "effect_percent"]
    )

    base = Path(config["paths"]["project_root"])
    raw_dir = base / config["paths"]["raw_dir"]

    count = 0
    for animal_id in files:
        if animal_id == "JPCM-02738":
            continue

        stim_vals = session_dataframe_injections.loc[
            session_dataframe_injections.animal_id == animal_id, "Stimulus"
        ].values
        stim = stim_vals[0] if len(stim_vals) else None

        animal_path = raw_dir / animal_id
        mat_path = animal_path / "probe_points.mat"
        if not mat_path.exists():
            # skip silently (engine can decide to warn)
            continue

        probe_points = sio.loadmat(mat_path)
        probe_points = probe_points["pointList"][0][0][0][0][0]

        probe_df = pd.DataFrame(dict(x=probe_points[:, 2], y=probe_points[:, 1], z=probe_points[:, 0]))
        x_tip = probe_df.x.values[-1]
        y_tip = probe_df.z.values[-1]

        dat.loc[count, "animal_id"] = animal_id
        dat.loc[count, "AP"] = 5400 - (10 * x_tip)
        dat.loc[count, "ML"] = y_tip
        dat.loc[count, "stim"] = stim

        for col in ["effectsize", "percent_corr", "effect_percent"]:
            vals = session_dataframe_injections.loc[
                session_dataframe_injections.animal_id == animal_id, col
            ].values
            dat.loc[count, col] = vals[0] if len(vals) else np.nan

        count += 1

    dat["batch"] = 1
    dat.loc[dat.animal_id.isin(list(batch2)), "batch"] = 2

    fig, ax = plt.subplots(figsize=(2, 1))
    sns.scatterplot(
        data=dat,
        x="AP",
        y="effect_percent",
        hue="stim",
        hue_order=["cooling", "warming", "sound"],
        palette=["blue", "red", "grey"],
        style="batch",
        style_order=[1, 2],
        alpha=0.75,
        s=30,
        edgecolor="black",
        ax=ax,
    )

    ax.axvline(-2300, color="black", ls="--")
    ax.set_xlim(-1200, -3500)

    ax.set_xticks([-1000, -1500, -2000, -2500, -3000, -3500])
    ax.set_xticklabels([-1.0, -1.5, -2.0, -2.5, -3.0, -3.5])
    ax.set_xlabel("AP (mm)")

    ax.set_yticks([0, 0.5, 1])
    ax.set_yticklabels([0, 50, 100])
    ax.set_ylabel("Effectsize (%)")
    ax.set_ylim(-0.25, 1)

    ax.legend([], [])
    sns.despine(fig, ax)

    if save_dir is None:
        save_dir = base / "reports" / "figures"
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    save_path = save_dir / f"{save_name}.png"
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return dat, save_path


def plot_probe_tip_locations(
    structure_selection: Sequence[str],
    structure_tree: "pd.DataFrame",
    mcc: Any,
    masks: Dict[str, np.ndarray],
    session_dataframe_injections: "pd.DataFrame",
    files: Sequence[str],
    config: Mapping[str, Any],
    save_name: str = "probe_tip_locations_injection",
    save_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """
    Plot coronal probe tip locations (AP × ML) weighted by injection effect size.

    Requires:
      - AllenSDK MouseConnectivityCache instance (mcc)
      - structure_tree dataframe
      - probe_points.mat per animal in raw_dir

    Notes
    -----
    This is a direct port of develops.ipynb.
    """
    if pd is None:
        raise RuntimeError("pandas is required for plot_probe_tip_locations")

    import scipy.io as sio  # local import

    _apply_legacy_style(linewidth=0.5)

    red = [0.8784, 0.0863, 0.1686]
    blue = [0, 0.0032, 0.6471]

    fig, ax = plt.subplots(figsize=(2, 2))

    # Structure outlines
    for struct in structure_selection:
        ids = structure_tree.loc[structure_tree.acronym == struct, "id"].values
        mask, _ = mcc.get_structure_mask(ids)

        condensed_mask = mask.sum(axis=1)
        condensed_mask[condensed_mask > 0] = 1

        masks[struct] = condensed_mask

        ax.imshow(np.zeros(condensed_mask.shape), cmap="binary")
        plot_outlines(condensed_mask, lw=0.7, ax=ax, color="black", label=struct)

    # Axes format
    ax.set_xticks(np.arange(540, 940, 50))
    ax.set_xticklabels((np.arange(540, 940, 50) - 540) * -0.01)
    ax.set_xlabel("AP (mm)")
    ax.set_xlim(590, 890)

    ax.set_yticks(np.arange(170, 620, 50))
    ax.set_yticklabels((np.arange(170, 620, 50) - 570) * -0.01)
    ax.set_ylabel("ML (mm)")
    ax.set_ylim(270, 570)

    ax.grid(lw=0.2, ls="--")

    # Probe tips
    base = Path(config["paths"]["project_root"])
    raw_dir = base / config["paths"]["raw_dir"]

    for animal_id in files:
        stim = session_dataframe_injections.loc[
            session_dataframe_injections.animal_id == animal_id, "Stimulus"
        ].values
        stim = stim[0] if len(stim) else None

        if stim == "warming":
            color = red
        elif stim == "cooling":
            color = blue
        else:
            color = "grey"

        alpha_vals = session_dataframe_injections.loc[
            session_dataframe_injections.animal_id == animal_id, "effectsize"
        ].values
        alpha = float(alpha_vals[0]) if len(alpha_vals) else 0.0
        if alpha < 0 or np.isnan(alpha):
            alpha = 0.0

        mat_path = raw_dir / animal_id / "probe_points.mat"
        if not mat_path.exists():
            continue

        probe_points = sio.loadmat(mat_path)
        probe_points = probe_points["pointList"][0][0][0][0][0]
        probe_df = pd.DataFrame(dict(x=probe_points[:, 2], y=probe_points[:, 1], z=probe_points[:, 0]))

        # outline
        ax.scatter(probe_df.x.values[-1], probe_df.z.values[-1], s=20,
                   edgecolor=color, facecolor="white", lw=0.5)
        # filled
        ax.scatter(probe_df.x.values[-1], probe_df.z.values[-1], s=20,
                   color=color, alpha=alpha, lw=0.5)

    sns.despine(fig, ax, trim=True)

    if save_dir is None:
        save_dir = base / "reports" / "figures"
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    save_path = save_dir / f"{save_name}.png"
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return save_path


def plot_probe_tip_locations_sagittal(
    structure_selection: Sequence[str],
    structure_tree: "pd.DataFrame",
    mcc: Any,
    masks: Dict[str, np.ndarray],
    session_dataframe_injections: "pd.DataFrame",
    files: Sequence[str],
    batch2: Sequence[str],
    config: Mapping[str, Any],
    save_name: str = "probe_tip_locations_sagittal",
    save_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """
    Plot sagittal probe tip locations (AP × DV), weighted by effect size.
    Ported from develops.ipynb.
    """
    if pd is None:
        raise RuntimeError("pandas is required for plot_probe_tip_locations_sagittal")

    import scipy.io as sio  # local import

    _apply_legacy_style(linewidth=0.5)

    red = [0.8784, 0.0863, 0.1686]
    blue = [0, 0.0032, 0.6471]

    fig, ax = plt.subplots(figsize=(2, 2))

    # Structure outlines
    for struct in structure_selection:
        ids = structure_tree.loc[structure_tree.acronym == struct, "id"].values
        mask, _ = mcc.get_structure_mask(ids)

        condensed_mask = mask.sum(axis=2)
        condensed_mask[condensed_mask > 0] = 1

        masks[struct] = condensed_mask

        ax.imshow(np.zeros(condensed_mask.shape), cmap="binary")
        plot_outlines(condensed_mask, lw=0.7, ax=ax, color="black", label=struct)

    # Axes format
    ax.set_xticks(np.arange(540, 940, 50))
    ax.set_xticklabels((np.arange(590, 940, 50) - 540) * -0.01)
    ax.set_xlabel("AP (mm)")
    ax.set_xlim(590, 890)

    ax.set_yticks(np.arange(250, 600, 50))
    ax.set_yticklabels((np.arange(250, 600, 50)) * -0.01)
    ax.set_ylabel("DV (mm)")
    ax.set_ylim(550, 250)

    ax.grid(lw=0.2, ls="--")

    # Probe tips
    base = Path(config["paths"]["project_root"])
    raw_dir = base / config["paths"]["raw_dir"]

    for animal_id in files:
        if animal_id in batch2:
            marker = "x"
            lw = 2
            s = 15
        else:
            marker = "o"
            lw = 0.5
            s = 20

        stim = session_dataframe_injections.loc[
            session_dataframe_injections.animal_id == animal_id, "Stimulus"
        ].values
        stim = stim[0] if len(stim) else None

        if stim == "warming":
            color = red
        elif stim == "cooling":
            color = blue
        else:
            color = "grey"

        alpha_vals = session_dataframe_injections.loc[
            session_dataframe_injections.animal_id == animal_id, "effectsize"
        ].values
        alpha = float(alpha_vals[0]) if len(alpha_vals) else 0.0
        if alpha < 0 or np.isnan(alpha):
            alpha = 0.0

        mat_path = raw_dir / animal_id / "probe_points.mat"
        if not mat_path.exists():
            continue

        probe_points = sio.loadmat(mat_path)
        probe_points = probe_points["pointList"][0][0][0][0][0]
        probe_df = pd.DataFrame(dict(x=probe_points[:, 2], y=probe_points[:, 1], z=probe_points[:, 0]))

        # outline
        ax.scatter(probe_df.x.values[-1], probe_df.y.values[-1],
                   s=s, edgecolor=color, facecolor="white",
                   marker=marker, lw=lw)
        # filled
        ax.scatter(probe_df.x.values[-1], probe_df.y.values[-1],
                   s=s, color=color, alpha=alpha,
                   marker=marker, lw=lw)

    sns.despine(fig, ax, trim=True)

    if save_dir is None:
        save_dir = base / "reports" / "figures"
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    save_path = save_dir / f"{save_name}.png"
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_effectsize_colorbar(
    config: Mapping[str, Any],
    save_name: str = "effectsize_colorbar",
    save_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """Plot the legacy effect size colorbar (cold/warm/sound) and save."""
    red = [0.8784, 0.0863, 0.1686]
    blue = [0, 0.0032, 0.6471]

    fig, ax_list = plt.subplots(3, 1, figsize=(0.75, 0.375))

    ax_list[0].set_ylabel("cold", fontsize=7, rotation=0, labelpad=15)
    ax_list[1].set_ylabel("warm", fontsize=7, rotation=0, labelpad=15)
    ax_list[2].set_ylabel("sound", fontsize=7, rotation=0, labelpad=15)

    for ax in ax_list:
        ax.set_yticks([])
    ax_list[0].set_xticks([])
    ax_list[1].set_xticks([])
    ax_list[2].set_xticks([0, 0.5, 1])
    ax_list[2].set_xticklabels([0, 50, 100])

    N = 51
    from_x = np.linspace(0, 1.0, N)
    to_x = from_x + 0.02
    for i in range(N):
        alpha = i / (N - 1)
        ax_list[0].axvspan(from_x[i], to_x[i], color=blue, alpha=alpha, linewidth=0)
        ax_list[1].axvspan(from_x[i], to_x[i], color=red, alpha=alpha, linewidth=0)
        ax_list[2].axvspan(from_x[i], to_x[i], color="grey", alpha=alpha, linewidth=0)

    ax_list[0].set_title("effectsize (%)", fontsize=7)
    for ax in ax_list:
        ax.set_xlim(0, 1)

    plt.tight_layout()

    base = Path(config["paths"]["project_root"])
    if save_dir is None:
        save_dir = base / "reports" / "figures"
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    save_path = save_dir / f"{save_name}.png"
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return save_path


# =============================================================================
# OUTLINE PLOTTING (for Allen structure masks)
# =============================================================================

def get_all_edges(bool_img: np.ndarray) -> np.ndarray:
    """
    Get all edges where value changes from True->False in a 2D boolean image.

    Returns an array of shape (n_edges, 2, 2).
    """
    edges: List[np.ndarray] = []
    ii, jj = np.nonzero(bool_img)
    for i, j in zip(ii, jj):
        # North
        if j == bool_img.shape[1] - 1 or not bool_img[i, j + 1]:
            edges.append(np.array([[i, j + 1], [i + 1, j + 1]]))
        # East
        if i == bool_img.shape[0] - 1 or not bool_img[i + 1, j]:
            edges.append(np.array([[i + 1, j], [i + 1, j + 1]]))
        # South
        if j == 0 or not bool_img[i, j - 1]:
            edges.append(np.array([[i, j], [i + 1, j]]))
        # West
        if i == 0 or not bool_img[i - 1, j]:
            edges.append(np.array([[i, j], [i, j + 1]]))

    if not edges:
        return np.zeros((0, 2, 2))
    return np.array(edges)


def close_loop_edges(edges: np.ndarray) -> List[np.ndarray]:
    """
    Combine edges from get_all_edges to closed loops around objects.
    """
    loop_list: List[np.ndarray] = []
    edges = np.array(edges)
    while edges.size != 0:
        loop = [edges[0, 0], edges[0, 1]]
        edges = np.delete(edges, 0, axis=0)

        while edges.size != 0:
            ij = np.nonzero((edges == loop[-1]).all(axis=2))
            if ij[0].size > 0:
                i = ij[0][0]
                j = ij[1][0]
            else:
                loop.append(loop[0])
                break

            loop.append(edges[i, (j + 1) % 2, :])
            edges = np.delete(edges, i, axis=0)

        loop_list.append(np.array(loop))

    return loop_list


def plot_outlines(bool_img: np.ndarray, ax: Optional[plt.Axes] = None, **kwargs) -> None:
    """Plot object outlines for a 2D boolean image."""
    if ax is None:
        ax = plt.gca()

    edges = get_all_edges(bool_img=bool_img)
    edges = edges - 0.5  # convert pixel indices to coordinates
    outlines = close_loop_edges(edges=edges)
    cl = LineCollection(outlines, **kwargs)
    ax.add_collection(cl)


def move_legend(ax: plt.Axes, new_loc: Tuple[float, float], **kws) -> None:
    """Move an existing legend to a new location."""
    old_legend = ax.legend_
    if old_legend is None:
        return
    handles = old_legend.legendHandles
    labels = [t.get_text() for t in old_legend.get_texts()]
    title = old_legend.get_title().get_text()
    ax.legend(handles, labels, bbox_to_anchor=new_loc, title=title, **kws)


__all__ = [
    # layout helpers
    "placeAxesOnGrid",
    "cleanAxes",
    # lick raster legacy
    "resolve_animal_session_indices",
    "plot_legacy_lickraster_panel",
    # injection session helpers
    "build_injection_session_dataframe",
    "annotate_injection_effects",
    # group-level plots
    "rates",
    "plot_percent_correct_trajectories",
    "plot_rate_trajectories",
    "plot_rate_trajectories_batch2",
    # probe/effect plots
    "plot_ap_effect_scatter",
    "plot_probe_tip_locations",
    "plot_probe_tip_locations_sagittal",
    "plot_effectsize_colorbar",
    # outlines
    "plot_outlines",
    "get_all_edges",
    "close_loop_edges",
    # misc
    "move_legend",
]


