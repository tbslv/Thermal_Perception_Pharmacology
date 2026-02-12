"""
data_IO.py

I/O utilities for the behaviour pipeline.

This file contains:
- loaders for processed per-session outputs (lick raster, first-lick latency, temperature traces, rates)
- generic helpers for merging saved per-animal numpy/csv products
- Allen Mouse Connectivity + SHARP-Track reference loader (optional; requires allensdk)

This is a cleaned + more robust version of the original script you uploaded.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import os
import numpy as np
import pandas as pd
import h5py


# =============================================================================
# PROCESSED SESSION LOADERS
# =============================================================================

def _session_dir(processed_dir: Union[str, Path], animal_id: str, session_id: Union[str, int]) -> Path:
    """Resolve a processed session folder: <processed_dir>/<animal_id>/sessionXXX."""
    base_dir = Path(processed_dir) / str(animal_id)
    return base_dir / f"session{str(session_id).zfill(3)}"


def load_processed_lick_session(
    processed_dir: Union[str, Path],
    animal_id: str,
    session_id: Union[str, int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load processed lick raster, first-lick latency, and temperature traces for one session.

    Returns
    -------
    lick_raster : np.ndarray
    firstlicks : np.ndarray
        First lick times (same units as raster index, usually ms offset within window)
    firstlickstrials : np.ndarray
        Trial indices corresponding to each firstlick
    temp_traces : np.ndarray
    """
    session_dir = _session_dir(processed_dir, animal_id, session_id)

    lick_raster_path = session_dir / "lick_raster.npy"
    if not lick_raster_path.exists():
        raise FileNotFoundError(f"Missing lick_raster.npy in {session_dir}")

    lick_raster = np.load(lick_raster_path, allow_pickle=True)

    firstlick_path = session_dir / "firstlick_latency.npy"
    if not firstlick_path.exists():
        raise FileNotFoundError(f"Missing firstlick_latency.npy in {session_dir}")

    firstlicks_tot = np.load(firstlick_path, allow_pickle=True)

    # ---- handle formats ----
    if firstlicks_tot.ndim == 1:
        # Legacy format: latency per trial, NaN = no lick
        firstlickstrials = np.where(~np.isnan(firstlicks_tot))[0]
        firstlicks = firstlicks_tot[firstlickstrials]

    elif firstlicks_tot.ndim == 2 and firstlicks_tot.shape[1] == 2:
        # New format: [time, trial]
        firstlicks = firstlicks_tot[:, 0].astype(float)
        firstlickstrials = firstlicks_tot[:, 1].astype(int)

    else:
        # Unknown: best-effort flatten
        flat = np.array(firstlicks_tot).reshape(-1)
        firstlickstrials = np.arange(flat.shape[0])
        firstlicks = flat.astype(float)

    # ---- temperature traces ----
    temp_path = session_dir / "temp_traces.npy"
    if not temp_path.exists():
        raise FileNotFoundError(f"Missing temp_traces.npy in {session_dir}")

    temp_traces = np.load(temp_path, allow_pickle=True)

    return lick_raster, np.asarray(firstlicks), np.asarray(firstlickstrials), temp_traces


def load_processed_rates_session(
    processed_dir: Union[str, Path],
    animal_id: str,
    session_id: Union[str, int],
    return_full: bool = False,
) -> Union[Tuple[float, float], Tuple[float, float, np.ndarray]]:
    """
    Load processed hit-rate (HR) and false-alarm rate (FR) for one session.

    IMPORTANT
    ---------
    Your processing script saves `rates.npy` as the full output of bh.calculate_rates:
        (Hit_Rate, Miss_Rate, CR_Rate, FA_Rate, Lick_Frequency, ...)

    So FR is *index 3* (FA_Rate) in that format.

    This loader supports:
    - [hr, fr] (size 2)
    - full calculate_rates output (size >= 4) => hr=rates[0], fr=rates[3]
    """
    session_dir = _session_dir(processed_dir, animal_id, session_id)

    rates_path = session_dir / "rates.npy"
    if not rates_path.exists():
        raise FileNotFoundError(f"Missing rates.npy in {session_dir}")

    rates = np.load(rates_path, allow_pickle=True)
    rates = np.array(rates).squeeze()

    # flatten if necessary
    if rates.ndim > 1:
        rates = rates.reshape(-1)

    if rates.size >= 4:
        hr = float(rates[0])
        fr = float(rates[3])  # FA rate
    elif rates.size >= 2:
        hr = float(rates[0])
        fr = float(rates[1])
    else:
        raise ValueError(f"Unrecognized rates.npy format in {session_dir}: shape {rates.shape}")

    if return_full:
        return hr, fr, rates
    return hr, fr


# =============================================================================
# GENERIC MERGE / LOAD HELPERS
# =============================================================================

def load_data(tmp_folder: Union[str, Path], filename: str):
    """
    Load a numpy (.npy) or CSV file from `tmp_folder`.

    Notes
    -----
    - For CSV, we assume there is an 'index' column and sort by it if present.
    """
    tmp_folder = Path(tmp_folder)
    path = tmp_folder / filename

    if filename.lower().endswith(".npy"):
        return np.load(path, allow_pickle=True)

    # CSV fallback
    df = pd.read_csv(path, index_col=0)
    if "index" in df.columns:
        df = df.sort_values("index")
    return df


def merge_data(start_dir: Union[str, Path], list_of_animals, filename: str):
    """
    Merge per-animal files under start_dir/<animal>/<filename> into one array/dataframe.

    If filename is .npy: concatenates numpy arrays along axis 0.
    Else: concatenates pandas DataFrames.
    """
    start_dir = Path(start_dir)
    data_files = []

    for animal in list_of_animals:
        tmp_folder = start_dir / str(animal)
        data_files.append(load_data(tmp_folder, filename))

    if filename.lower().endswith(".npy"):
        return np.concatenate(data_files)
    return pd.concat(data_files)


# =============================================================================
# RAW H5 LOADER (legacy helper)
# =============================================================================

def load_h5_new(data_path: Union[str, Path]):
    """
    Load the "new" h5 layout (group 'data' with datasets such as 'time', 'stim', 'catch', ...).

    Returns
    -------
    time, finished_late, temp_out, temp_in, all_stimuli, catch_stimuli, reward, lick, free_reward
    """
    data_path = Path(data_path)
    with h5py.File(data_path, "r") as dfile:
        data = dfile["data"]

        def read(name: str) -> np.ndarray:
            arr = np.array(data[name])
            # common shape: (1, N)
            if arr.ndim > 1 and arr.shape[0] == 1:
                arr = arr[0]
            return arr

        time = read("time")
        finished_late = read("finished late")
        temp_out = read("temp out")
        temp_in = read("temp in")
        all_stimuli = read("stim")
        catch_stimuli = read("catch")
        reward = read("reward")
        lick = read("lick")
        free_reward = read("free reward")

    return (
        time,
        finished_late,
        temp_out,
        temp_in,
        all_stimuli,
        catch_stimuli,
        reward,
        lick,
        free_reward,
    )


# =============================================================================
# ALLEN CONNECTIVITY + SHARP-TRACK RESOURCES (optional)
# =============================================================================

def load_mouse_connectivity_resources(
    config: Dict[str, Any],
    project_root: Optional[Union[str, Path]] = None,
):
    """
    Load Allen Mouse Connectivity template & annotation volumes and SHARP-Track reference files.

    This is the function defined in develops.ipynb, with added robustness:
    - accepts config keys under either `paths` or `Paths`
    - imports allensdk lazily (so the rest of the pipeline can run without it)

    Parameters
    ----------
    config:
        Parsed config.yaml dictionary.
    project_root:
        If provided, overrides config['paths']['project_root'].

    Returns
    -------
    mcc, template, template_info, annot, annot_info, structure_tree, annotation_raw
    """
    try:
        from allensdk.core.mouse_connectivity_cache import MouseConnectivityCache  # type: ignore
    except Exception as e:
        raise ImportError(
            "allensdk is required for load_mouse_connectivity_resources "
            "(pip install allensdk)."
        ) from e

    paths = config.get("paths") or config.get("Paths") or {}
    if project_root is None:
        project_root = paths.get("project_root", ".")
    base = Path(project_root)

    # data_root for sharp-track reference files lives inside the repo (src/data) in your config
    data_root_rel = paths.get("data_root", "src/data")
    data_root = base / data_root_rel

    # Allen connectivity cache
    connectivity = config.get("connectivity", {})
    manifest_file = connectivity.get("manifest_file", "mouse_connectivity_manifest.json")
    resolution = int(connectivity.get("resolution", 10))

    mcc = MouseConnectivityCache(resolution=resolution, manifest_file=manifest_file)
    template, template_info = mcc.get_template_volume()
    annot, annot_info = mcc.get_annotation_volume()

    # SHARP-track reference files
    sharp = config.get("sharp_track", {})
    structure_tree_path = data_root / sharp.get("structure_tree", "structure_tree_safe_2017.csv")
    annotation_path = data_root / sharp.get("annotation_volume", "annotation_volume_10um_by_index.npy")

    structure_tree = pd.read_csv(structure_tree_path)
    annotation_raw = np.load(annotation_path)

    return (
        mcc,
        template,
        template_info,
        annot,
        annot_info,
        structure_tree,
        annotation_raw,
    )
