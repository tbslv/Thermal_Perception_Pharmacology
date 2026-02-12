import numpy as np
from pathlib import Path
import os
import h5py
import matplotlib.pyplot as plt
import pylab as pl
import pandas as pd
import pickle
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42
#%matplotlib inline
#%matplotlib
#%matplotlib PyQt5

import seaborn as sns

import h5py

exclude_lines = ['base directory ',
'data directory ',
'active',
'running ',
'clean tubes',
'd timeout',
'd timeout',
'd penalty',
'd reward',
'n reward',
'idx stim',
'timeout wi',
'stim type',
'dStimOne dur',
'dStimOne delay',
'dStimTwo dur',
'dStimTwo delay',
]


def process_settings(path, exclude_lines = exclude_lines):
    """
    Processes a settings file to extract and format specified key-value pairs.
    
    Args:
        path (str): The path to the settings file.
        include_lines (list): List of lines to include in the output.
    
    Returns:
        pd.DataFrame: A dataframe with the extracted and formatted settings.
    """
    test_settings = []
    
    # Read the file and collect lines that don't include specific unwanted substrings
    with open(path, mode='r') as file_object:
        for line in file_object.readlines():
            line = line.strip()
            if "square shape" not in line and "stim shape" not in line:
                test_settings.append(line)
    
    # Filter the content based on include_lines
    filtered_content = [line for line in test_settings if
                        not any(word in line for word in exclude_lines)]
    
    # Convert the filtered content to key-value pairs
    data = [line.split(' = ', 1) for line in filtered_content]
    
    # Modify the first entry to replace the key
    if data:
        data[0] = ['Setup', data[0][0]]
    
    # Extract column names and values
    columns = [data[x][0] for x in range(len(data))]
    vals = [data[x][1] for x in range(len(data))]
    
    # Clean the values
    vals_clean = [
        ' '.join(vals[x].split(' ')[1:])[:-1] if len(vals[x].split(' ')) > 1 else vals[x][1:-1]
        for x in range(len(vals))
    ]
    
    # Create the dataframe
    info = pd.DataFrame(columns=np.array(columns))
    info.loc[0, :] = np.array(vals_clean).T
    
    return info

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
    square = [d['square'] for d in data]
    
    return time,finished_late,temp_out,temp_in,all_stimuli,catch_stimuli,reward,lick,free_reward,square

def list_files(dir):
    r = []
    for root, dirs, files in os.walk(dir):
        for name in files:
            r.append(os.path.join(root, name))
    return r 

def save_data(filename, data):
    with open(filename, 'wb') as f:
        pickle.dump(data, f, -1)  # create pickle-files, using the highest pickle-protocol


def load_data(filename):
    with open(filename, 'rb') as f:
        data = pickle.load(f)  # load data with pickle
    return data

def load_h5data (path):
    hf = h5py.File(path,'r')
    data = hf.get('data')
    np_data = np.array(data)
    
    return np_data

# This function reads multidimensiol array of h5 import. before USE check which parameter are required.
def read_data(np_data):
    number_of_time_points = len(np_data)

    time = np.zeros([number_of_time_points])
    temp_out = np.zeros([number_of_time_points])
    temp_in = np.zeros([number_of_time_points])
    lick_in = np.zeros([number_of_time_points])
    stim = np.zeros([number_of_time_points])
    catch = np.zeros([number_of_time_points])
    lick = np.zeros([number_of_time_points])
    
    for i in range(number_of_time_points):
        time[i] = np_data[i][0]
        temp_out[i] = np_data[i][2]
        temp_in[i] = np_data[i][3]
        lick_in[i] = np_data[i][4]
        stim[i] = np_data[i][5]
        catch[i] = np_data[i][6]
        lick[i] = np_data[i][7]
        #reward = np.zeros([number_of_time_points])
        #light = np.zeros([number_of_time_points])
        #backlight = np.zeros([number_of_time_points])
        
    return time, temp_out, temp_in, lick_in, stim, catch, lick

def detect_peaks( time, data, threshold, check_func=None, check_conditions=None):

    if not check_conditions:
        check_conditions = dict()
        
    value_list = list()
    index_list = list()
    info = list()  # dummy for returning data on detected events

    # initialize:
    dir = 0
    min_inx = 0
    max_inx = 0
    min_value = data[0]
    max_value = min_value
    trough_inx = 0

    # loop through the new read data
    for index, value in enumerate(data):

        # rising?
        if dir > 0:
            # if the new value is bigger than the old maximum: set it as new maximum
            if max_value < value:
                max_inx = index  # maximum element
                max_value = value

            # otherwise, if the maximum value is bigger than the new value plus the threshold:
            # this is a local maximum!
            elif max_value >= value + threshold:
                # there was a peak:
                event_inx = max_inx

                # check and update event with this magic function
  
                value_list.append( time[event_inx] )
                index_list.append( event_inx )

                # change direction:
                min_inx = index  # minimum element
                min_value = value
                dir = -1

        # falling?
        elif dir < 0:
            if value < min_value:
                min_inx = index  # minimum element
                min_value = value
                trough_inx = index

            elif value >= min_value + threshold:
                # there was a trough:
                # change direction:
                max_inx = index  # maximum element
                max_value = value
                dir = 1

        # don't know!
        else:
            if max_value >= value + threshold:
                dir = -1  # falling
            elif value >= min_value + threshold:
                dir = 1  # rising

            if max_value < value:
                max_inx = index  # maximum element
                max_value = value

            elif value < min_value:
                min_inx = index  # minimum element
                min_value = value
                trough_inx = index
    data = np.array(value_list) if len(value_list) else []
    index = np.array(index_list) if len(index_list) else []
    return info, data , index

# the stim columin in dataframe combines real stimulus trials and catch trials. separate stimulus from catch trials! 


def separate_stim(stim_onset_inx, catch_onset_inx):
    """
    Return stim_onset indices that are not also in catch_onset_inx.
    Works if stim_onset_inx / catch_onset_inx are lists or numpy arrays.
    """
    stim_arr = np.array(stim_onset_inx, copy=False)
    catch_set = set(np.array(catch_onset_inx, copy=False).tolist())
    mask = np.array([v not in catch_set for v in stim_arr], dtype=bool)
    return stim_arr[mask]

def PSTH (stimulus_onset_inx,stim_onset_inx):
    
    bin_width = 100
    counts = [0] * bin_width
    lick_array= np.zeros([len(stim_onset_inx),len(counts)])
    first_lick_array= np.zeros([len(stim_onset_inx),len(counts)])
    
    hit_window = np.arange(-1000,3500,1)
    hit_window_s = hit_window/1000
    lick_trial = np.zeros([len(hit_window),len(stimulus_onset_inx)])

    lick_bool = np.zeros(len(lick))
    lick_bool[lick_onset_inx] = 1
    first_licks = []
    
    
    for index, timepoint in enumerate(stimulus_onset_inx):
        cut_interval = stimulus_onset_inx[index] + hit_window
        lick_trial[:,index] = lick_bool[cut_interval]
        tmpCounts, tmpEdges = np.histogram(lick_onset_inx, bins = bin_width, range = (stimulus_onset_inx[index]-1000, stimulus_onset_inx[index]+3500))
        counts = tmpCounts
        lick_array[index,:] = counts
        
        for i in lick_onset_inx:
            if i in cut_interval:
                first_licks.append(i)
                break
    
    for index, timepoint in enumerate(stimulus_onset_inx):
        tmpCounts, tmpEdges = np.histogram(first_licks, bins = bin_width, range = (stimulus_onset_inx[index]-1000, stimulus_onset_inx[index]+3500))
        counts = tmpCounts
        first_lick_array[index,:] = counts
    
    

    return  lick_array, first_lick_array, lick_trial, lick_bool

def plot_PSTH (lick_array_input, root, first_lick = False):
    
    if first_lick == True:
    
        fig, ax = plt.subplots()

        ax.plot(np.linspace(-1000,3500,100),lick_array_input.sum(0))
        ax.axvline(x=0, ymin=0, ymax = max(lick_array_input.sum(0)), linewidth=2, color='k')
        plt.ylabel('# Licks')
        plt.xlabel('Time [s]')
        plt.title('PSTH First Lick')
        ax.fill_between(np.linspace(-1000,3500,100), lick_array_input.sum(0))
        plt.xlim([-1000,3500])
        #ax.set_xticks(np.arange(-1000, 3500, 1))
        ax.set_xticklabels(np.arange(-1, 3.5, 0.5))
        plt.savefig(root + 'First_Lick_PSTH.png')
        plt.show()
        
    if first_lick == False:
    
        fig, ax = plt.subplots()

        ax.plot(np.linspace(-1000,3500,100),lick_array_input.sum(0))
        ax.axvline(x=0, ymin=0, ymax = max(lick_array_input.sum(0)), linewidth=2, color='k')
        plt.ylabel('# Licks')
        plt.xlabel('Time [s]')
        plt.title('PSTH Total Lick')
        ax.fill_between(np.linspace(-1000,3500,100), lick_array_input.sum(0))
        plt.xlim([-1000,3500])
        #ax.set_xticks(np.arange(-1000, 3500, 1))
        ax.set_xticklabels(np.arange(-1, 3.5, 0.5))
        plt.savefig(root + 'Lick_PSTH.png')
        plt.show()
        
    return fig

def calculate_rates (stimulus_onset_inx,catch_onset_inx, stim_onset_inx, time,lick,lick_onset_inx,start=0,end=2000):
    hit_window = np.arange(start,end,1)
    lick_trial = np.zeros([len(hit_window),len(stimulus_onset_inx)])

    lick_bool = np.zeros(lick.shape[0])
    lick_bool[lick_onset_inx] = 1
    
    Lick_Frequency = lick_bool.sum(0)/len(time)/1000
    
    for index, timepoint in enumerate(stimulus_onset_inx):
        cut_interval = stimulus_onset_inx[index] + hit_window
        lick_trial[:,index] = lick_bool[cut_interval]
        
    total_licks_stim = lick_trial.sum(0)
    Relative_Lickrate_Stimulus = total_licks_stim.sum(0)/(len(stimulus_onset_inx)*2)
    Total_Licks_Stimulus = total_licks_stim.sum(0)
    #Relative_Lickfrequency = 

    hit_window_catch = np.arange(start,end,1)
    lick_trial_catch = np.zeros([len(hit_window),len(catch_onset_inx)])

    lick_bool = np.zeros(len(lick))
    lick_bool[lick_onset_inx] = 1

    for index, timepoint in enumerate(catch_onset_inx):
        cut_interval = catch_onset_inx[index] + hit_window
        lick_trial_catch[:,index] = lick_bool[cut_interval]
    #$print(np.where(total_licks_stim != 0)[0])
    
    hits = total_licks_stim[np.where(total_licks_stim != 0)]
    misses = total_licks_stim[np.where(total_licks_stim == 0)]
    
    if len(total_licks_stim)>0:
        Hit_Rate = len(hits)/len(total_licks_stim)
        Miss_Rate = len(misses)/len(total_licks_stim)
    else:
        Hit_Rate = 0
        Miss_Rate = 0
        
    total_licks_catch = lick_trial_catch.sum(0)
    Relative_Lickrate_Catch = total_licks_catch.sum(0)/(len(catch_onset_inx)*2)
    Total_Licks_Catch = total_licks_catch.sum(0)
    
    correct_rejections = total_licks_catch[np.where(total_licks_catch == 0)]
    false_alarm = total_licks_catch[np.where(total_licks_catch != 0)]
    # ----------------------------
    # HANDLE SESSIONS WITH NO CATCH TRIALS
    # ----------------------------
    if len(catch_onset_inx) == 0:
        CR_Rate = 0
        FA_Rate = 0
        Relative_Lickrate_Catch = 0
        total_licks_catch = np.array([0])
    else:
        Relative_Lickrate_Catch = total_licks_catch.sum(0) / (len(catch_onset_inx) * 2)
        CR_Rate = len(correct_rejections) / len(total_licks_catch)
        FA_Rate = len(false_alarm) / len(total_licks_catch)

        #print ('hits =' + str(len(hits)))
        #print ('misses =' + str(len(misses)))
    
    
    return Hit_Rate, Miss_Rate, CR_Rate, FA_Rate, Lick_Frequency, Relative_Lickrate_Stimulus, Relative_Lickrate_Catch, Total_Licks_Stimulus, Total_Licks_Catch


def lickraster (stimulus_onset_inx,catch_onset_inx, time,lick,lick_onset_inx,windowlength = 10,pre=5):

    windowlength = windowlength*1000
    pre = pre*1000
    
    # -------------------------------------------------
    # FIX TIME UNITS (CRITICAL)
    # -------------------------------------------------
    # bh.lickraster expects time in milliseconds
    if np.nanmax(time) < 1000:
        time = time * 1000


    hit_window = np.arange(-pre,windowlength-pre,1)
    lick_trial = np.zeros([len(hit_window),len(stimulus_onset_inx)])

    lick_bool = np.zeros(len(lick))
    lick_bool[lick_onset_inx] = 1
    
    
    for index, timepoint in enumerate(stimulus_onset_inx):
        #print(index)
        cut_interval = stimulus_onset_inx[index] + hit_window
        try:
            lick_trial[:,index] = lick_bool[cut_interval]
        except:
            continue


    hit_window_catch = np.arange(-pre,windowlength-pre,1)
    lick_trial_catch = np.zeros([len(hit_window),len(catch_onset_inx)])

    lick_bool = np.zeros(len(lick))
    lick_bool[lick_onset_inx] = 1

    for index, timepoint in enumerate(catch_onset_inx):
        cut_interval = catch_onset_inx[index] + hit_window
        try:
            lick_trial_catch[:,index] = lick_bool[cut_interval]
        except:
            continue
  

    return lick_trial.T , lick_trial_catch.T




#########################################################################################################

#  PLOTTING   ##  PLOTTING   ##  PLOTTING   ##  PLOTTING   ##  PLOTTING   ##  PLOTTING   ##  PLOTTING   #

#########################################################################################################

def placeAxesOnGrid(fig,dim=[1,1],xspan=[0,1],yspan=[0,1],wspace=None,hspace=None,):
    '''
    Takes a figure with a gridspec defined and places an array of sub-axes on a portion of the gridspec
    
    Takes as arguments:
        fig: figure handle - required
        dim: number of rows and columns in the subaxes - defaults to 1x1
        xspan: fraction of figure that the subaxes subtends in the x-direction (0 = left edge, 1 = right edge)
        yspan: fraction of figure that the subaxes subtends in the y-direction (0 = top edge, 1 = bottom edge)
        wspace and hspace: white space between subaxes in vertical and horizontal directions, respectively
        
    returns:
        subaxes handles
        
    written by doug ollerenshaw
    '''
    import matplotlib.gridspec as gridspec

    outer_grid = gridspec.GridSpec(100,100)
    inner_grid = gridspec.GridSpecFromSubplotSpec(dim[0],dim[1],
                                                  subplot_spec=outer_grid[int(100*yspan[0]):int(100*yspan[1]),int(100*xspan[0]):int(100*xspan[1])],
                                                  wspace=wspace, hspace=hspace)
    

    #NOTE: A cleaner way to do this is with list comprehension:
    # inner_ax = [[0 for ii in range(dim[1])] for ii in range(dim[0])]
    inner_ax = dim[0]*[dim[1]*[fig]] #filling the list with figure objects prevents an error when it they are later replaced by axis handles
    inner_ax = np.array(inner_ax)
    idx = 0
    for row in range(dim[0]):
        for col in range(dim[1]):
            inner_ax[row][col] = plt.Subplot(fig, inner_grid[idx])
            fig.add_subplot(inner_ax[row,col])
            idx += 1

    inner_ax = np.array(inner_ax).squeeze().tolist() #remove redundant dimension
    return inner_ax
def cleanAxes(ax,bottomLabels=False,leftLabels=False,rightLabels=False,topLabels=False,total=False):
    ax.tick_params(axis='both',labelsize=10)
    ax.spines['top'].set_visible(False);
    ax.yaxis.set_ticks_position('left');
    ax.spines['right'].set_visible(False);
    ax.xaxis.set_ticks_position('bottom')
    if not bottomLabels or topLabels:
        ax.set_xticklabels([])
    if not leftLabels or rightLabels:
        ax.set_yticklabels([])
    if rightLabels:
        ax.spines['right'].set_visible(True);
        ax.spines['left'].set_visible(False);
        ax.yaxis.set_ticks_position('right');
    if total:
        ax.set_frame_on(False);
        ax.set_xticklabels('',visible=False);
        ax.set_xticks([]);
        ax.set_yticklabels('',visible=False);
        ax.set_yticks([])


def licks_stim(path = '/Volumes/NO NAME/TL/batch_01_cooling/Analysis/', animal ='6', session = '13', stimnumber= 0,plot = True):
    
    raster = np.load(os.path.join(path,'Licks/{}_{}_stimulus.npy'.format(animal,session)))
    raster_catch = np.load(os.path.join(path,'Licks/{}_{}_catch.npy'.format(animal,session)))
    shape = np.loadtxt(os.path.join(path,'Licks/{}_{}_stimulus_shape.txt'.format(animal,session)))
    rates = np.load(os.path.join(path,'Rates/{}_{}_rates.pkl'.format(animal,session)))

    licks = []
    licks_catch = []

    for i in range(shape[0].astype(int)):
        try:
            licks.append(len(raster[2][(raster[2] == stimnumber) & (raster[0] == i)]))
        except:
            licks.append(len(raster[1][raster[0] == i]))

    for i in range(shape[0].astype(int)*2):

        licks_catch.append(len(raster_catch[1][raster_catch[0] == i]))
    if plot:
        
        fig,ax = plt.subplots(figsize=(16,6))
        ax.bar(np.linspace(0,shape[0].astype(int),shape[0].astype(int)),licks)
        ax.bar(np.linspace(0,shape[0].astype(int),shape[0].astype(int)*2),licks_catch)

        plt.show()
    return

def licks_over_time(path = '/Volumes/NO NAME/TL/batch_01_cooling/Analysis/', animal ='6', session = '13', plot = True,samplingrate = 1000,binsize = 3):
    
    licks = np.load(os.path.join(path,'LicksOverTime/{}_{}_licks_over_time.npy'.format(animal,session)))
    size  = np.load(os.path.join(path,'LicksOverTime/{}_{}_size.npy'.format(animal,session)))
    
    if plot:
        
        fig,ax = plt.subplots(figsize=(16,6))
        sns.distplot(licks/samplingrate/60,kde=False,bins= np.arange(0,size/samplingrate/60,binsize))
        ax.set_xlim(0,size/samplingrate/60)
        plt.show()
    return licks

def performance_over_time(overview,animal = ['6'],session = ['12','13','14']):

    amps_final = pd.DataFrame([])
    amps_selection = pd.DataFrame([])

    for inx, val in enumerate(overview['session_id'].values):
        if val in session:
            amps_selection = amps_selection.append(overview.iloc[inx])
    for inx, val in enumerate(amps_selection['animal_id'].values):
        if val in animal:
            amps_final = amps_final.append(amps_selection.iloc[inx])
    #print(amps_final['rates'].values)
    rates_path = amps_final['rates'].values

    selection = pd.DataFrame([])
    for i in range(len(rates_path)):

        selection_tmp = pd.read_pickle(rates_path[i])
        for i in range(len(selection_tmp['session_id'])):
            if len(selection_tmp.loc[i,'session_id']) == 1:
                selection_tmp.loc[i,'session_id'] = '0'+ selection_tmp.loc[i,'session_id']
        selection = selection.append(selection_tmp)
        amps = np.unique(selection['Amp_Diff'])
        #print(selection)

    fig,ax = plt.subplots(figsize = (8,8))
    for i in range(amps.shape[0]):
        selection_plot = selection[selection['Amp_Diff'] == amps[i]]
       
        ax = sns.lineplot(x = 'session_id', y = 'Rates',data = selection_plot,label = selection_plot['Amp_Diff'].values[0],alpha = 1)
        sns.scatterplot(x = 'session_id', y = 'Rates',data = selection_plot,legend = False,alpha = 1)

        #ax.axhline(75)
    ax.axhspan(ymin=75,ymax=100,xmax=len(session),color = 'green', alpha = 0.2)
    ax.axhspan(ymin=0,ymax=20,xmax=len(session),color = 'green', alpha = 0.2)
    plt.legend()
    plt.xlim()
    plt.show()
    
    return selection

def licks_stim(path = '/Volumes/NO NAME/TL/batch_01_cooling/Analysis/', animal ='6', session = '13', stimnumber= 0,plot = True):
    
    raster = np.load(os.path.join(path,'Licks/{}_{}_stimulus.npy'.format(animal,session)))
    raster_catch = np.load(os.path.join(path,'Licks/{}_{}_catch.npy'.format(animal,session)))
    shape = np.loadtxt(os.path.join(path,'Licks/{}_{}_stimulus_shape.txt'.format(animal,session)))
    rates = np.load(os.path.join(path,'Rates/{}_{}_rates.pkl'.format(animal,session)))

    licks = []
    licks_catch = []

    for i in range(shape[0].astype(int)):
        try:
            licks.append(len(raster[2][(raster[2] == stimnumber) & (raster[0] == i)]))
        except:
            licks.append(len(raster[1][raster[0] == i]))

    for i in range(shape[0].astype(int)*2):

        licks_catch.append(len(raster_catch[1][raster_catch[0] == i]))
    if plot:
        
        fig,ax = plt.subplots(figsize=(16,6))
        ax.bar(np.linspace(0,shape[0].astype(int),shape[0].astype(int)),licks)
        ax.bar(np.linspace(0,shape[0].astype(int),shape[0].astype(int)*2),licks_catch)

        plt.show()
    return

def licks_over_time(path = '/Volumes/NO NAME/TL/batch_01_cooling/Analysis/', animal ='6', session = '13', plot = True,samplingrate = 1000,binsize = 3):
    
    licks = np.load(os.path.join(path,'LicksOverTime/{}_{}_licks_over_time.npy'.format(animal,session)))
    size  = np.load(os.path.join(path,'LicksOverTime/{}_{}_size.npy'.format(animal,session)))
