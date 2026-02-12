"""
plotting_engine.py

High-level plotting "pipeline" that:
- reads config.yaml
- loads injection session metadata
- loads per-session processed outputs (lick raster, firstlicks, temp traces, rates)
- builds a session dataframe
- generates the main legacy figures + injection summary figures

Usage
-----
python plotting_engine.py path/to/config.yaml
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml

from data_IO import (
    load_processed_lick_session,
    load_processed_rates_session,
    load_mouse_connectivity_resources,
)

from plotting_helper import (
    plot_legacy_lickraster_panel,
    rates,
    annotate_injection_effects,
    plot_percent_correct_trajectories,
    plot_rate_trajectories,
    plot_rate_trajectories_batch2,
    plot_ap_effect_scatter,
    plot_probe_tip_locations,
    plot_probe_tip_locations_sagittal,
    plot_effectsize_colorbar,
)


# -----------------------------------------------------------------------------
# Small helpers
# -----------------------------------------------------------------------------

def _parse_sessions_cell(value: Any) -> List[str]:
    """Parse a 'Testing sessions' cell that may be list-like text."""
    if isinstance(value, str):
        s = value.strip()
        if s.startswith("[") and s.endswith("]"):
            s = s[1:-1]
        s = s.replace("'", "").replace('"', "")
        parts = [p.strip() for p in s.split(",") if p.strip()]
        return parts
    if isinstance(value, (list, tuple, np.ndarray)):
        return [str(v).strip() for v in value]
    return []


def _resolve_project_root(config_path: Path, cfg: Dict[str, Any]) -> Path:
    project_root_cfg = cfg.get("paths", {}).get("project_root", ".")
    pr = Path(project_root_cfg)
    if pr.is_absolute():
        return pr
    return (config_path.parent / pr).resolve()


def _resolve_processed_dir(project_root: Path, cfg: Dict[str, Any]) -> Path:
    # Prefer repo-relative path
    p1 = project_root / cfg.get("paths", {}).get("processed_dir", "data/processed")
    if p1.exists():
        return p1

    # Fallback to processing-pipeline path (data_root/processed_subdir)
    data_root = Path(cfg.get("data_root", ""))
    p2 = data_root / cfg.get("processed_subdir", "processed")
    if data_root and p2.exists():
        return p2

    # If neither exists, return the preferred one (and let caller error nicely)
    return p1


def _resolve_raw_dir(project_root: Path, cfg: Dict[str, Any]) -> Path:
    p1 = project_root / cfg.get("paths", {}).get("raw_dir", "data/raw")
    if p1.exists():
        return p1

    data_root = Path(cfg.get("data_root", ""))
    p2 = data_root / cfg.get("raw_subdir", "raw")
    if data_root and p2.exists():
        return p2

    return p1


def _get_exclude_animals(cfg: Dict[str, Any]) -> List[str]:
    excl = cfg.get("exclude", [])
    if isinstance(excl, dict):
        return list(excl.get("animals", []))
    if isinstance(excl, list):
        return list(excl)
    return []


# -----------------------------------------------------------------------------
# Main plotting pipeline
# -----------------------------------------------------------------------------

def run_plotting_engine(config_path: str | Path) -> pd.DataFrame:
    """
    Run the full plotting pipeline.

    Returns
    -------
    data_df : pd.DataFrame
        Session-level dataframe (one row per animal×session).
    """
    config_path = Path(config_path).resolve()

    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    project_root = _resolve_project_root(config_path, cfg)

    # Make project_root absolute inside cfg so helper functions that use it behave correctly
    cfg.setdefault("paths", {})
    cfg["paths"]["project_root"] = str(project_root)

    # Resolve paths
    meta_path = project_root / cfg["paths"].get("meta_path", "src/data/Injections_Sessions.csv")
    processed_dir = _resolve_processed_dir(project_root, cfg)
    raw_dir = _resolve_raw_dir(project_root, cfg)

    if not meta_path.exists():
        raise FileNotFoundError(f"Meta (injection sessions) file not found: {meta_path}")

    if not processed_dir.exists():
        raise FileNotFoundError(f"Processed directory not found: {processed_dir}")

    # Save root for figures
    figures_root = project_root / "reports" / "figures"
    figures_root.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # Load injection-session metadata
    # -------------------------------------------------------------------------
    injection_sessions = pd.read_csv(meta_path)

    # optional exclude list in config
    exclude_animals = _get_exclude_animals(cfg)
    if "Animal_ID" in injection_sessions.columns and exclude_animals:
        injection_sessions = injection_sessions.loc[~injection_sessions.Animal_ID.isin(exclude_animals)]

    # -------------------------------------------------------------------------
    # Load processed per-session outputs
    # -------------------------------------------------------------------------
    licks: List[np.ndarray] = []
    first_licks_tot: List[np.ndarray] = []
    first_licks_trials_tot: List[np.ndarray] = []
    traces_tot: List[np.ndarray] = []
    data_df_rows: List[Dict[str, Any]] = []

    for _, row in injection_sessions.iterrows():
        animal_id = str(row.get("Animal_ID", row.get("animal_id", ""))).strip()
        if not animal_id:
            continue

        sessions_raw = row.get("Testing sessions", row.get("sessions", []))
        sessions = _parse_sessions_cell(sessions_raw)

        for session_id in sessions:
            # session ids can be '12' or '012' etc
            try:
                session_id_int = int(str(session_id))
            except Exception:
                # keep raw string if non-numeric
                session_id_int = session_id

            # ---- load session outputs ----
            raster, fl_times, fl_trials, temp_traces = load_processed_lick_session(
                processed_dir=processed_dir,
                animal_id=animal_id,
                session_id=session_id_int,
            )

            hr, fr = load_processed_rates_session(
                processed_dir=processed_dir,
                animal_id=animal_id,
                session_id=session_id_int,
            )

            licks.append(raster)
            first_licks_tot.append(fl_times)
            first_licks_trials_tot.append(fl_trials)
            traces_tot.append(temp_traces)

            data_df_rows.append(
                dict(
                    animal_id=animal_id,
                    session_id=session_id_int,
                    hr=float(hr),
                    fr=float(fr),
                )
            )

    data_df = pd.DataFrame(data_df_rows)

    # If the injection sheet contains stimulus labels, keep them (annotation helper will also fill)
    if "Stimulus" in injection_sessions.columns and "Animal_ID" in injection_sessions.columns:
        stim_map = dict(zip(injection_sessions["Animal_ID"].astype(str), injection_sessions["Stimulus"]))
        data_df["Stimulus"] = data_df["animal_id"].astype(str).map(stim_map)

    # -------------------------------------------------------------------------
    # Legacy lick raster panels (3 animals × 3 days)
    # -------------------------------------------------------------------------
    # Default triplet list (can be extended/overridden via config)
    animal_triplets = cfg.get("plotting", {}).get(
        "animal_triplets",
        [
            ["SNA-061775", "JPCM-02742", "SNA-061777"],
        ],
    )

    session_indices = cfg.get("plotting", {}).get("lick_raster_session_indices", [0])

    for triplet in animal_triplets:
        for sidx in session_indices:
            try:
                out = plot_legacy_lickraster_panel(
                    animal_ids=triplet,
                    licks=licks,
                    first_licks_tot=first_licks_tot,
                    first_licks_trials_tot=first_licks_trials_tot,
                    traces_tot=traces_tot,
                    data_df=data_df,
                    figures_root=figures_root,
                    session_idx=int(sidx),
                )
                print(f"[OK] lick raster panel saved → {out}")
            except Exception as e:
                print(f"[WARN] lick raster panel skipped for {triplet} session_idx={sidx}: {e}")

    # -------------------------------------------------------------------------
    # Group-level % correct plot (legacy)
    # -------------------------------------------------------------------------
    try:
        rates(
            data_df,
            show=False,
            savepath=figures_root / "rates" / "rates.png",
        )
        print(f"[OK] rates plot saved → {figures_root / 'rates' / 'rates.png'}")
    except Exception as e:
        print(f"[WARN] rates plot failed: {e}")

    # -------------------------------------------------------------------------
    # Injection effect annotation + summary plots
    # -------------------------------------------------------------------------
    try:
        session_dataframe_injections = annotate_injection_effects(
            session_df=data_df,
            injection_sessions=injection_sessions,
            percent_correct_mode="hr_minus_fr",
        )

        # percent correct trajectories
        p1 = plot_percent_correct_trajectories(
            session_dataframe_injections,
            cfg,
            save_name="percent_correct_overdays",
            save_dir=figures_root,
        )
        print(f"[OK] percent correct trajectories saved → {p1}")

        # HR/FR trajectories
        p2 = plot_rate_trajectories(
            session_dataframe_injections,
            cfg,
            save_name="rates_cooling_warming_acoustic",
            save_dir=figures_root,
        )
        print(f"[OK] rate trajectories saved → {p2}")

        p3 = plot_rate_trajectories_batch2(
            session_dataframe_injections,
            cfg,
            save_name="rates_cooling_warming_acoustic_batch2",
            save_dir=figures_root,
        )
        print(f"[OK] batch2 rate trajectories saved → {p3}")

        # Effect size colorbar
        p4 = plot_effectsize_colorbar(cfg, save_name="effectsize_colorbar", save_dir=figures_root)
        print(f"[OK] effect size colorbar saved → {p4}")

    except Exception as e:
        print(f"[WARN] injection summary plots failed: {e}")
        session_dataframe_injections = data_df

    # -------------------------------------------------------------------------
    # Probe-tip effect plots
    # -------------------------------------------------------------------------
    # Batch2 animals (used for marker differences)
    default_batch2 = [
        "JPCM-06669", "JPCM-06699",
        "JPCM-06671", "JPCM-06573", "JPCM-06609", "JPCM-06611", "JPCM-06697",
    ]
    batch2 = cfg.get("plotting", {}).get("batch2_animals", default_batch2)

    files = session_dataframe_injections["animal_id"].astype(str).unique().tolist()

    # AP vs effect scatter (does NOT require allensdk)
    try:
        dat, save_path = plot_ap_effect_scatter(
            files=files,
            session_dataframe_injections=session_dataframe_injections,
            config=cfg,
            batch2=batch2,
            save_name="effect_AP_scatter",
            save_dir=figures_root,
        )
        print(f"[OK] AP effect scatter saved → {save_path}")
    except Exception as e:
        print(f"[WARN] AP effect scatter skipped: {e}")

    # Structure outline tip plots (requires allensdk + sharp-track files)
    try:
        # Load connectivity resources (AllenSDK)
        mcc, template, template_info, annot, annot_info, structure_tree, annotation_raw = load_mouse_connectivity_resources(
            cfg,
            project_root=project_root,
        )

        structure_selection = cfg.get("plotting", {}).get("structure_selection", ["VPL", "PoT",])
        masks = {}

        p5 = plot_probe_tip_locations(
            structure_selection=structure_selection,
            structure_tree=structure_tree,
            mcc=mcc,
            masks=masks,
            session_dataframe_injections=session_dataframe_injections,
            files=files,
            config=cfg,
            save_name="probe_tip_locations_injection",
            save_dir=figures_root,
        )
        print(f"[OK] probe tip locations (coronal) saved → {p5}")

        p6 = plot_probe_tip_locations_sagittal(
            structure_selection=structure_selection,
            structure_tree=structure_tree,
            mcc=mcc,
            masks=masks,
            session_dataframe_injections=session_dataframe_injections,
            files=files,
            batch2=batch2,
            config=cfg,
            save_name="probe_tip_locations_sagittal",
            save_dir=figures_root,
        )
        print(f"[OK] probe tip locations (sagittal) saved → {p6}")

    except Exception as e:
        print(f"[WARN] probe tip location plots skipped (missing allensdk / reference files?): {e}")

    return data_df


# -----------------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        raise RuntimeError("Usage: python plotting_engine.py <config.yaml>")

    run_plotting_engine(sys.argv[1])
