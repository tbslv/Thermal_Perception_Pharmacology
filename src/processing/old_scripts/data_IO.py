import os 
import numpy as np 
import pandas as pd 
import h5py
from pathlib import Path
import numpy as np

from pathlib import Path
import numpy as np

def load_processed_lick_session(processed_dir, animal_id, session_id):
    """
    Load processed lick raster, first-lick latency,
    and temperature traces for one session.
    """

    base_dir = Path(processed_dir) / animal_id

    # ---- robust session folder resolution ----

    session_dir = base_dir / f"session{str(session_id).zfill(3)}"

    # ---- lick data ----
    lick_raster_path = session_dir / "lick_raster.npy"
    if not lick_raster_path.exists():
        raise FileNotFoundError(f"Missing lick_raster.npy in {session_dir}")

    lick_raster = np.load(lick_raster_path)
    
    firstlicks_tot = np.load(session_dir / "firstlick_latency.npy")
    if firstlicks_tot.ndim == 1:
        # Legacy format: latency per trial, NaN = no lick
        firstlickstrials = np.where(~np.isnan(firstlicks_tot))[0]
        firstlicks = firstlicks_tot[firstlickstrials]

    elif firstlicks_tot.ndim == 2 and firstlicks_tot.shape[1] == 2:
        # New format: [time, trial]
        firstlicks = firstlicks_tot[:, 0].astype(float)
        firstlickstrials = firstlicks_tot[:, 1].astype(int)

    # ---- temperature traces ----
    temp_traces = np.load(session_dir / "temp_traces.npy",allow_pickle=True)

    return lick_raster, firstlicks, firstlickstrials, temp_traces

from pathlib import Path
import numpy as np


def load_processed_rates_session(processed_dir, animal_id, session_id):
    """
    Load processed hit-rate (HR) and false-alarm rate (FR)
    for one session.

    Returns
    -------
    hr : float
        Hit rate
    fr : float
        False alarm rate
    """

    base_dir = Path(processed_dir) / animal_id
    session_dir = base_dir / f"session{str(session_id).zfill(3)}"

    rates_path = session_dir / "rates.npy"
    if not rates_path.exists():
        raise FileNotFoundError(f"Missing rates.npy in {session_dir}")

    rates = np.load(rates_path)

    # ---- handle formats ----
    if rates.ndim == 1 and rates.size >= 2:
        # legacy / simple format: [hr, fr]
        hr = float(rates[0])
        fr = float(rates[1])

    elif rates.ndim == 2:
        # assume first row HR, second row FR
        hr = float(np.squeeze(rates[0])[0])
        fr = float(np.squeeze(rates[1])[0])

    else:
        raise ValueError(
            f"Unrecognized rates.npy format in {session_dir}: shape {rates.shape}"
        )

    return hr, fr


def load_data(tmp_folder,filename=None):
    
    if filename[-3:] == 'npy':
        var= np.load(os.path.join(tmp_folder,filename),allow_pickle=True)
    else:
        var= pd.read_csv(os.path.join(tmp_folder,filename),index_col=0)
        var=var.sort_values('index')
        
    return var

def merge_data (start_dir,list_of_animals,filename=None):
    
    '''
    
    function to merge  animal specific files. call with:
    
    start_dir = r'F:\Reduced_Datasets_v1\animal_data\wt'
    
    filenames:
    binned_data_name = 'VPL_pop_250.0ms_data.npy'
    temp_traces_name = 'VPL_pop_amp_traces.npy'
    metadata_name = 'VPL_pop_metadata.csv'
    raster_name = 'VPL_pop_rasters.npy'
    sdf_name = 'VPL_pop_sdf.npy'
    popstats_name = 'VPL_pop_stats.csv'
    
    '''
    data_files = []
    
    for i in range(len(list_of_animals)):
        
        tmp_folder = os.path.join(start_dir,list_of_animals[i]) 
            
        data_tmp = load_data(tmp_folder,filename)
        data_files.append(data_tmp)
        
    if filename[-3:] == 'npy':
        data = np.concatenate(data_files)
    else:
        data= pd.concat(data_files)
         
        
    return data


def load_h5_new(data_path):
    
    # Data file load
    dfile=[]
    for i in range(1):
        dfile.append(h5py.File(data_path,'r'))
        data = [d['data'] for d in dfile]

    time = [d['time'] for d in data]
    finished_late = [d['finished late'] for d in data]
    temp_out = [d['temp out'] for d in data]
    temp_in = [d['temp in'] for d in data]
    all_stimuli = [d['stim'] for d in data]
    catch_stimuli = [d['catch'] for d in data]
    reward = [d['reward'] for d in data]
    lick = [d['lick'] for d in data]
    free_reward = [d['free reward'] for d in data]
    
    return time,finished_late,temp_out,temp_in,all_stimuli,catch_stimuli,reward,lick,free_reward


import numpy as np
import pandas as pd
from pathlib import Path
from allensdk.core.mouse_connectivity_cache import MouseConnectivityCache


import numpy as np
import pandas as pd
from pathlib import Path
from allensdk.core.mouse_connectivity_cache import MouseConnectivityCache


def load_mouse_connectivity_resources(config):
    """
    Load Allen Mouse Connectivity template & annotation volumes
    and SHARP-Track reference files from src/data.

    Parameters
    ----------
    config : dict
        Parsed config.yaml dictionary.

    Returns
    -------
    mcc : MouseConnectivityCache
    template : np.ndarray
    template_info : dict
    annot : np.ndarray
    annot_info : dict
    structure_tree : pandas.DataFrame
    annotation_raw : np.ndarray
    """
    base = Path(config['Paths']['project_root'])
    data_root = base / config['paths']['data_root']

    # ---- Allen connectivity cache ----
    manifest_file = config['connectivity']['manifest_file']


    mcc = MouseConnectivityCache(
        resolution=config['connectivity']['resolution'],
        manifest_file=manifest_file
    )

    template, template_info = mcc.get_template_volume()
    annot, annot_info = mcc.get_annotation_volume()

    # ---- SHARP-track reference files ----
    structure_tree_path = data_root / config['sharp_track']['structure_tree']
    annotation_path = data_root / config['sharp_track']['annotation_volume']



    structure_tree = pd.read_csv(structure_tree_path)
    annotation_raw = np.load(annotation_path)

    return (
        mcc,
        template,
        template_info,
        annot,
        annot_info,
        structure_tree,
        annotation_raw
    )
