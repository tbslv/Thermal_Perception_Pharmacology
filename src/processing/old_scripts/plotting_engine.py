from pathlib import Path
import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from data_IO import load_processed_lick_session,load_processed_rates_session
from plotting_helper import placeAxesOnGrid, cleanAxes, plot_legacy_lickraster_panel

import seaborn as sns

from matplotlib.ticker import MaxNLocator,FixedLocator,FixedFormatter,AutoMinorLocator

from plotting_helper import rates
# -------------------------------------------------
# PLOTTING ENGINE (LEGACY-COMPATIBLE)
# -------------------------------------------------
def run_plotting_engine(config_path):

    # ------------------------
    # LOAD CONFIG
    # ------------------------
    config_path = Path(config_path).resolve()

    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    # ------------------------
    # RESOLVE PROJECT ROOT
    # ------------------------
    project_root = (config_path.parent / cfg["paths"]["project_root"]).resolve()

    meta_path = project_root / cfg["paths"]["meta_path"]
    processed_dir = project_root / cfg["paths"]["processed_dir"]

    if not meta_path.exists():
        raise FileNotFoundError(f"Meta file not found: {meta_path}")

    if not processed_dir.exists():
        raise FileNotFoundError(f"Processed dir not found: {processed_dir}")
        
    # ------------------------
    # SAVE PATH
    # ------------------------    
    figures_root = project_root / "reports" / "figures"
    figures_root.mkdir(parents=True, exist_ok=True)

    # ------------------------
    # LOAD META
    # ------------------------
    meta = pd.read_csv(meta_path)
    meta = meta.loc[~meta.Animal_ID.isin(['JPO-002298','JPCM-06670'])]

    # ------------------------
    # RECONSTRUCT LEGACY CONTAINERS
    # ------------------------
    licks = []
    first_licks_tot = []
    first_licks_trials_tot = []
    data_df_rows = []
    traces_tot = []

    for _, row in meta.iterrows():

        animal_id = row["Animal_ID"]
        sessions_raw = row["Testing sessions"]
       
        if isinstance(sessions_raw, str):
            sessions = (
                sessions_raw[1:-1]
                .replace("'", "")
                .split(",")
            )
            sessions = [s.strip() for s in sessions]
        else:
            sessions = sessions_raw
            
        #print(sessions)

        for session_id in sessions:
            #try:
            raster, fl_times, fl_trials, rtemp_traces = load_processed_lick_session(
                                                        processed_dir,
                                                        animal_id,
                                                        session_id,
                                                            )
            
            hr, fr = load_processed_rates_session(
                        processed_dir=processed_dir,
                        animal_id = animal_id,
                        session_id=session_id
                    )

            licks.append(raster)
            first_licks_tot.append(fl_times)
            first_licks_trials_tot.append(fl_trials)
            traces_tot.append(rtemp_traces)

            data_df_rows.append({
                "animal_id": animal_id,
                "session_id": session_id,
                "hr":hr,
                "fr":fr
            })

            #except FileNotFoundError:
             #   continue

    data_df = pd.DataFrame(data_df_rows)
    print(data_df.columns)

    # ------------------------
    # LEGACY PLOTTING CODE (UNCHANGED LOGIC)
    # ------------------------
    all_ani = np.arange(0, data_df.shape[0], 3)

    animal_triplets = [
        ["SNA-061775", "JPCM-02742", "SNA-061777"],
    ]

    for animals in animal_triplets:
        plot_legacy_lickraster_panel(
            animal_ids=animals,
            licks=licks,
            first_licks_tot=first_licks_tot,
            first_licks_trials_tot=first_licks_trials_tot,
            traces_tot=traces_tot,
            data_df=data_df,
            figures_root=figures_root,
            session_idx=0,  # or 1, 2, ...
        )
        
    fig, ax = rates(
    data_df,
    show=False,
    savepath=figures_root /"rates"/ 'rates.png')
    
# -------------------------------------------------
# ENTRY POINT
# -------------------------------------------------
if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        raise RuntimeError(
            "Usage: python plotting_engine.py <config.yaml>"
        )

    run_plotting_engine(sys.argv[1])
