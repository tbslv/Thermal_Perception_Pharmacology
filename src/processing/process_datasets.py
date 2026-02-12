#!/usr/bin/env python3
"""
process_data.py

Copy/paste ready script.

Usage:
    python process_data.py --config config.yaml

What it does:
- Scans data_root/raw for animal folders (skips README).
- For each animal/session finds data.h5 and processes:
    - Loads h5 (supports both old and new formats)
    - Detects onsets (stim, catch, lick) with bh.detect_peaks
    - Separates stimulus onsets from catch onsets with bh.separate_stim
    - Filters out onsets that don't have enough room for the requested pre/post windows
    - Builds lick raster with bh.lickraster
    - Extracts first-lick latency per valid stimulus trial (in seconds)
    - Extracts temperature traces (temp_in around stimulus onset)
    - Computes rates using bh.calculate_rates
    - Saves outputs per session under data_root/processed/<animal_id>/
- Aggregates a global dataframe saved as session_dataframe.csv under processed root.

Notes:
- Requires behavior_helper.py, data_IO.py (if used), plotting_helper.py in PYTHONPATH or same folder.
- Parallel processing per-session via ProcessPoolExecutor.
"""

import argparse
import yaml
import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import traceback
import h5py
import json

# Try to import your helpers (they were uploaded by you)
try:
    import behavior_helper as bh
except Exception as e:
    print("Failed to import behavior_helper.py:", e)
    raise

# --------------------------
# Helper: robust h5 loader
# --------------------------
def load_h5_new(data_path):
    
    """Load the 'new' h5 layout you posted earlier. Returns same shape as original loader.
    Returns: time, finished_late, temp_out, temp_in, all_stimuli, catch_stimuli, reward, lick, free_reward
    Each element is a numpy array (or list-of-arrays); we convert to 1D numpy arrays when possible.
    """
    
    with h5py.File(data_path, 'r') as dfile:
        data = dfile['data']
        def read(name):
            try:
                arr = np.array(data[name])
            except Exception:
                # fallback: if dataset is of shape (1, N)
                arr = np.array(data[name])
            return arr
        time = read('time')
        finished_late = read('finished late')
        temp_out = read('temp out')
        temp_in = read('temp in')
        all_stimuli = read('stim')
        catch_stimuli = read('catch')
        reward = read('reward')
        lick = read('lick')
        free_reward = read('free reward')

    # ensure 1D numpy arrays in case they are nested lists-of-arrays
    def ensure_1d(x):
        x = np.array(x)
        if x.ndim > 1 and x.shape[0] == 1:
            x = x[0]
        return x

    return (ensure_1d(time), ensure_1d(finished_late), ensure_1d(temp_out),
            ensure_1d(temp_in), ensure_1d(all_stimuli), ensure_1d(catch_stimuli),
            ensure_1d(reward), ensure_1d(lick), ensure_1d(free_reward))


# --------------------------
# Utility functions
# --------------------------
def find_sessions_for_animal(animal_path, metadata):
    """
    Return list of session IDs (zero-padded strings) for one animal.

    Priority:
    1) Read 'Testing sessions' from metadata (authoritative)
    2) Fallback: scan animal/data/sessionXXX folders
    """

    animal_id = Path(animal_path).name

    # -------------------------
    # 1) METADATA (PRIMARY)
    # -------------------------
    if metadata is not None and "Testing sessions" in metadata.columns:
        row = metadata.loc[metadata["Animal_ID"] == animal_id]

        if not row.empty:
            sessions_raw = row.iloc[0]["Testing sessions"]

            # Case 1: already a list / array
            if isinstance(sessions_raw, (list, tuple)):
                return [str(s).zfill(3) for s in sessions_raw]

            # Case 2: string like "['1', '2', '3']"
            if isinstance(sessions_raw, str):
                sessions = (
                    sessions_raw.strip()[1:-1]
                    .replace("'", "")
                    .replace('"', "")
                    .split(",")
                )
                return [s.strip().zfill(3) for s in sessions if s.strip()]

    # -------------------------
    # 2) FALLBACK: SCAN FOLDERS
    # -------------------------
    data_dir = Path(animal_path) / "data"
    sessions = []

    if data_dir.exists():
        for p in data_dir.iterdir():
            if p.is_dir() and p.name.lower().startswith("session"):
                digits = "".join(c for c in p.name if c.isdigit())
                if digits:
                    sessions.append(digits.zfill(3))

    return sorted(sessions)



def ensure_dir(p):
    Path(p).mkdir(parents=True, exist_ok=True)


def time_to_samples(time_array):
    """
    Compute sample rate and return samples per second.
    time_array is expected as a 1D increasing time array in seconds (or ms).
    We compute dt = median(diff(time)), assume time in seconds if dt < 1, otherwise ms.
    Returns: dt (seconds per sample), samplerate (samples per second), units ('s' or 'ms')
    """
    time = np.array(time_array)
    if time.size < 2:
        return 1.0, 1.0, 's'
    dt = np.median(np.diff(time))
    # if dt > 1, probably time is in milliseconds
    units = 's' if dt < 1.0 else 'ms'
    if units == 'ms':
        dt = dt / 1000.0  # convert to seconds
    samplerate = 1.0 / dt if dt > 0 else 1.0
    return dt, samplerate, units


def filter_valid_onsets(onsets, pre_samples, post_samples, signal_len):
    """
    Keep only those onsets that have sufficient samples before/after
    onsets: array-like of onset indices (integers)
    pre_samples, post_samples: ints
    signal_len: int length of signal array
    """
    onsets = np.array(onsets, dtype=int)
    valid = (onsets - pre_samples >= 0) & (onsets + post_samples < signal_len)
    return onsets[valid]


# --------------------------
# Per-session processing
# --------------------------
def process_session(args):
    """
    Process one session. This function is safe to be executed in parallel processes.
    args should be a tuple/dict with:
        animal_id, session_id, data_path, output_dir, cfg
    Returns a dict with keys: success, animal_id, session_id, message, session_record (pd.Series)
    """
    animal_id = args['animal_id']
    session_id = args['session_id']
    data_path = args['data_path']
    output_dir = Path(args['output_dir'])
    cfg = args['cfg']

    try:
        # Load data (try behavior_helper loader first)
        if animal_id[:4] != 'JPCM':
            np_data = bh.load_h5data(data_path)
            time, temp_out, temp_in, lick_in, stim, catch, lick = bh.read_data(np_data)
            # sometimes bh.read_data returns multiple shapes - ensure 1D arrays
            time = np.array(time).squeeze()
            temp_in = np.array(temp_in).squeeze()
            stim = np.array(stim).squeeze()
            catch = np.array(catch).squeeze()
            lick = np.array(lick).squeeze()
        else:
            # fallback to your new loader
            t, finished_late, temp_out, temp_in, all_stimuli, catch_stimuli, reward, lick, free_reward = load_h5_new(data_path)
            time = np.array(t).squeeze()
            temp_in = np.array(temp_in).squeeze()
            stim = np.array(all_stimuli).squeeze()
            catch = np.array(catch_stimuli).squeeze()
            lick = np.array(lick).squeeze()

        # Prevent trivial cases
        if time.size < 2:
            raise ValueError("Time array too short")

        # compute sample conversion
        dt, samplerate, units = time_to_samples(time)
        # convert window lengths to samples
        lick_window_samples = int(round(cfg['lick_raster']['windowlength_s'] * samplerate))
        lick_pre_samples = int(round(cfg['lick_raster']['pre_s'] * samplerate))

        temp_pre_samples = int(round(cfg['temp_trace']['pre_s'] * samplerate))
        temp_post_samples = int(round(cfg['temp_trace']['post_s'] * samplerate))

        # Detect peaks / onsets
        # detect_peaks signature: bh.detect_peaks(time, signal, threshold, ...)
        # returns: info, onset_times, onset_indices  -- you used this pattern earlier
        _, stim_onset, stim_onset_inx = bh.detect_peaks(time, stim, 0.5, check_func=None, check_conditions=None)
        _, catch_onset, catch_onset_inx = bh.detect_peaks(time, catch, 0.5, check_func=None, check_conditions=None)
        _, lick_onset, lick_onset_inx = bh.detect_peaks(time, lick, 0.5, check_func=None, check_conditions=None)
        
        stim_onset_inx = np.array(stim_onset_inx)
        catch_onset_inx = np.array(catch_onset_inx)
  
        # separate stimulus onsets using helper
        stimulus_onset_inx = bh.separate_stim(stim_onset_inx, catch_onset_inx)
        stimulus_onset_inx = stimulus_onset_inx[:50]
        catch_onset_inx = catch_onset_inx[:50]
        
        print("n stim trials:", len(stimulus_onset_inx))
        print("n catch trials:", len(catch_onset_inx))
        print("n lick onsets:", len(lick_onset_inx))

        # Filter onsets too close to edges based on raster and temp windows
        # for lick raster we need lick_pre_samples before and (lick_window_samples - lick_pre_samples) after
        #lick_post_samples = lick_window_samples - lick_pre_samples
       # stimulus_onset_inx = filter_valid_onsets(stimulus_onset_inx, lick_pre_samples, lick_post_samples, len(time))
        #catch_onset_inx = filter_valid_onsets(catch_onset_inx, lick_pre_samples, lick_post_samples, len(time))

        # Also filter for temp traces (ensure there's enough samples around onset)
        #stimulus_onset_inx = filter_valid_onsets(stimulus_onset_inx, temp_pre_samples, temp_post_samples, len(temp_in))
        #catch_onset_inx = filter_valid_onsets(catch_onset_inx, temp_pre_samples, temp_post_samples, len(temp_in))

        # If session has too few trials, record warning/skip depending on cfg
        n_stim_trials = len(stimulus_onset_inx)
        n_catch_trials = len(catch_onset_inx)
        if n_stim_trials < cfg['processing']['min_trials_required']:
            return {
                'success': False,
                'animal_id': animal_id,
                'session_id': session_id,
                'message': f"Too few valid stimulus trials: {n_stim_trials}",
                'session_record': None
            }

        # Calculate rates (your function expects arrays)
        result = bh.calculate_rates(stimulus_onset_inx, catch_onset_inx, stim_onset_inx, time, lick, lick_onset_inx)
        # result is whatever calculate_rates returns. Save it as numpy array
        rates_arr = np.array(result)
        
        # Ensure time is in milliseconds
        if np.max(time) < 1000:
            time = time * 1000


        # Build lick raster using your helper
        raster_stim,raster_catch = bh.lickraster (stimulus_onset_inx,
                                     catch_onset_inx, 
                                     time,lick,
                                     lick_onset_inx,
                                     windowlength = 18,
                                    pre=5)
        

        first_licks = []
        first_licks_trials = []
        
        for x in range(50):
            if sum(np.where(raster_stim == 1)[0] == x)==0:
                continue
            else:
                first_licks_tmp = np.where(raster_stim == 1)[1][np.where(raster_stim == 1)[0] == x][0]
                if first_licks_tmp.size>0 and first_licks_tmp < 7000:
                    #first_licks_trials.append(x)
                    first_licks.append([first_licks_tmp,x])
        
        temp_traces = []
        t=[temp_traces.append(temp_in[stimulus_onset_inx[i]-5000:
                    int(stimulus_onset_inx[i]+12500)]) 
                    for i in range(stimulus_onset_inx.shape[0])]
        #traces_tot.append(temp_traces)  # shape: (n_trials, samples) if regular
        

        # Prepare output folder
        outdir = output_dir / animal_id / f"session{str(session_id).zfill(3)}"
        ensure_dir(outdir)

        # Save outputs (npy files)
        if cfg['save']['save_npy']:
            np.save(outdir / cfg['filenames']['rates_file'], rates_arr)
            np.save(outdir / cfg['filenames']['firstlick_file'], first_licks)
            np.save(outdir / cfg['filenames']['lick_raster_file'], raster_stim)
            np.save(outdir / cfg['filenames']['temp_traces_file'], temp_traces)

        # Build session record for aggregated dataframe
        session_record = {
            'animal_id': animal_id,
            'session_id': session_id,
            'n_stim_trials': int(n_stim_trials),
            'n_catch_trials': int(n_catch_trials),
            'rates_shape': rates_arr.shape,
            'hr': float(result[0]) if len(result) > 0 else np.nan,
            'fr': float(result[3]) if len(result) > 3 else np.nan,
 #           'firstlick_mean_s': float(np.nanmean(first_lick_latency_s)) if np.any(~np.isnan(first_lick_latency_s)) else np.nan,
  #          'firstlick_median_s': float(np.nanmedian(first_lick_latency_s)) if np.any(~np.isnan(first_lick_latency_s)) else np.nan,
            'data_path': str(data_path),
            'output_dir': str(outdir)
        }

        return {
            'success': True,
            'animal_id': animal_id,
            'session_id': session_id,
            'message': 'OK',
            'session_record': session_record
        }

    except Exception as e:
        tb = traceback.format_exc()
        return {
            'success': False,
            'animal_id': animal_id,
            'session_id': session_id,
            'message': f"EXCEPTION: {e}\n{tb}",
            'session_record': None
        }


# --------------------------
# Main orchestration
# --------------------------
def main(config_path):
    # Load YAML
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)

    data_root = Path(cfg['data_root'])
    raw_root = data_root / cfg['raw_subdir']
    processed_root = data_root / cfg['processed_subdir']
    ensure_dir(processed_root)

    # Try to load metadata if present
    metadata = None
    for fn in cfg.get('metadata_filenames', []):
        fp = raw_root.parent / fn
        if fp.exists():
            if fn.lower().endswith('.csv'):
                metadata = pd.read_csv(fp)
            elif fn.lower().endswith(('.xls', '.xlsx')):
                metadata = pd.read_excel(fp)
            break

    # Find animals
    animals = [p for p in sorted(raw_root.iterdir()) if p.is_dir() and p.name.lower() != 'readme']

    # Build list of sessions to process
    tasks = []
    for animal_path in animals:
        animal_id = animal_path.name
        sessions = find_sessions_for_animal(animal_path, metadata=metadata)
        if len(sessions) == 0:
            # No sessions found; but maybe there are session directories - find data.h5 files
            for data_file in (animal_path / 'data').glob('session*/data.h5'):
                session_name = data_file.parent.name  # e.g. 'session001'
                digits = ''.join([c for c in session_name if c.isdigit()]).zfill(3)
                sessions.append(digits)

        sessions = sorted(set(sessions))
        for session in sessions:
            data_path = animal_path / 'data' / f"session{session}" / 'data.h5'
            if not data_path.exists():
                # skip missing
                continue
            out_session_dir = processed_root / animal_id / f"session{str(session).zfill(3)}"
            if out_session_dir.exists() and not cfg.get('overwrite_existing_processed_sessions', False):
                # skip already processed
                continue
            tasks.append({
                'animal_id': animal_id,
                'session_id': session,
                'data_path': str(data_path),
                'output_dir': str(processed_root),
                'cfg': cfg
            })

    # Execute tasks in parallel
    results = []
    if len(tasks) == 0:
        print("No sessions to process.")
        return

    max_workers = cfg.get('parallel', {}).get('max_workers', multiprocessing.cpu_count())
    parallel_enabled = cfg.get('parallel', {}).get('enabled', True)

    if parallel_enabled and max_workers > 1:
        print(f"Processing {len(tasks)} sessions with {max_workers} workers...")
        with ProcessPoolExecutor(max_workers=max_workers) as exe:
            futures = {exe.submit(process_session, t): t for t in tasks}
            for fut in as_completed(futures):
                res = fut.result()
                results.append(res)
                if res['success']:
                    print(f"[OK] {res['animal_id']} session {res['session_id']}")
                else:
                    print(f"[ERR] {res['animal_id']} session {res['session_id']}: {res['message']}")
    else:
        print(f"Processing {len(tasks)} sessions serially...")
        for t in tasks:
            res = process_session(t)
            results.append(res)
            if res['success']:
                print(f"[OK] {res['animal_id']} session {res['session_id']}")
            else:
                print(f"[ERR] {res['animal_id']} session {res['session_id']}: {res['message']}")

    # Aggregate results to dataframe
    records = [r['session_record'] for r in results if r['success'] and r['session_record'] is not None]
    if len(records) > 0:
        df = pd.DataFrame(records)
        # Save aggregated dataframe
        df_path = processed_root / cfg['filenames']['session_df']
        df.to_csv(df_path, index=False)
        print(f"Saved aggregated dataframe to {df_path}")
    else:
        print("No successful session records to save.")
        
    # ------------------------
    # SAVE SKIPPED / FAILED SESSIONS
    # ------------------------
    skipped = [r for r in results if not r['success']]

    if skipped:
        skipped_df = pd.DataFrame(skipped)

        skipped_path = processed_root / "skipped_sessions.csv"
        skipped_df.to_csv(skipped_path, index=False)

        print(f"Saved skipped sessions log to {skipped_path}")
    else:
        print("No skipped sessions.")


    # Print summary
    n_ok = sum(1 for r in results if r['success'])
    n_err = len(results) - n_ok
    print(f"Processing finished. Success: {n_ok}, Failures: {n_err}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "-c", default="config.yaml", help="Path to YAML config file")
    args = parser.parse_args()
    main(args.config)
