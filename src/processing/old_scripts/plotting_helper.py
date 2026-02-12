import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
import matplotlib.gridspec as gridspec
from pathlib import Path


# -------------------------------------------------
# AXIS LAYOUT HELPERS
# -------------------------------------------------
def placeAxesOnGrid(
    fig,
    dim=(1, 1),
    xspan=(0, 1),
    yspan=(0, 1),
    wspace=None,
    hspace=None,
):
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

    axes = []
    for idx in range(dim[0] * dim[1]):
        ax = plt.Subplot(fig, inner_grid[idx])
        fig.add_subplot(ax)
        axes.append(ax)

    return axes


def cleanAxes(ax, total=False):
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if total:
        ax.set_frame_on(False)


# -------------------------------------------------
# MULTI-DAY LICK RASTER (CONFIG-DRIVEN)
# -------------------------------------------------

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import rcParams
from matplotlib.ticker import AutoMinorLocator


import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import rcParams
from matplotlib.ticker import AutoMinorLocator

def resolve_animal_session_indices(data_df, animal_ids, session_idx=0):
    """
    For each animal_id, return the global index of the session to plot.

    Parameters
    ----------
    data_df : pd.DataFrame
    animal_ids : list[str]
        Exactly 3 animal IDs, plotted left → right
    session_idx : int
        Which session per animal to take (default = first)

    Returns
    -------
    indices : list[int]
        Length-3 list of indices into licks / traces_tot / etc.
    """

    indices = []

    for aid in animal_ids:
        rows = data_df.index[data_df["animal_id"] == aid].tolist()

        if len(rows) < session_idx + 3:
            raise ValueError(
                f"Animal {aid} does not have enough sessions "
                f"(needs ≥ {session_idx + 3})"
            )

        indices.append(rows[session_idx])

    return indices

def plot_legacy_lickraster_panel(
    animal_ids,
    licks,
    first_licks_tot,
    first_licks_trials_tot,
    traces_tot,
    data_df,
    figures_root,
    session_idx=0,
):
    """
    Reproduce legacy 3-session lick raster + temperature panel exactly.

    Parameters
    ----------
    licks, first_licks_tot, first_licks_trials_tot, traces_tot : list
        Legacy-aligned containers (same indexing).
    data_df : pd.DataFrame
        Must contain animal_id and session_id.
    start_idx : int
        Index of the first session in the 3-session block.
    figures_root : Path
        Root directory for saving figures.
    """
    from plotting_helper import resolve_animal_session_indices

    assert len(animal_ids) == 3, "Exactly 3 animal_ids required"

    animals = resolve_animal_session_indices(
        data_df,
        animal_ids,
        session_idx=session_idx,
    )
     

    # ------------------------
    # STYLE (UNCHANGED)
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

    from plotting_helper import placeAxesOnGrid, cleanAxes

    ax1 = placeAxesOnGrid(fig, dim=(1, 3), yspan=(0, .15), xspan=(0, 1))
    ax2 = placeAxesOnGrid(fig, dim=(1, 3), yspan=(.18, .38), xspan=(0, 1))
    ax2_1 = placeAxesOnGrid(fig, dim=(1, 3), yspan=(.4, .6), xspan=(0, 1))
    ax2_2 = placeAxesOnGrid(fig, dim=(1, 3), yspan=(.62, .82), xspan=(0, 1))

    sns.despine(fig, offset=1)

    # ------------------------
    # TEMPERATURE TRACES
    # ------------------------
    [ax1[i].axhline(32, color="black", ls="--", lw=0.5) for i in range(3)]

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

        for ax, idx in zip(
            [ax2, ax2_1, ax2_2],
            [animal, animal + 1, animal + 2],
        ):
            ax[i].scatter(
                np.where(np.vstack(licks[idx])[:50, :] == 1)[1],
                np.where(np.vstack(licks[idx])[:50, :] == 1)[0],
                s=size,
                color="lightgrey",
                marker=".",
            )
            ax[i].scatter(
                first_licks_tot[idx],
                first_licks_trials_tot[idx],
                s=size,
                color=colors[i],
            )

            ax[i].axvline(5000, color="black", ls="--", lw=0.5)
            ax[i].set_xlim(3000, 15000)

        ax1[i].set_xlim(3000, 15000)
        ax1[i].set_ylim(26, 43)
        ax1[i].set_xticks([])
        ax1[i].set_yticks([])
        
        ax1[i].spines['bottom'].set_visible(False)
        ax1[i].spines['right'].set_visible(False)
        ax1[i].spines['top'].set_visible(False)
        ax1[i].spines['left'].set_visible(False)
        ax2[i].spines['bottom'].set_visible(False)
        ax2[i].spines['right'].set_visible(False)
        ax2[i].spines['top'].set_visible(False)#
        ax2_1[i].spines['bottom'].set_visible(False)
        ax2_1[i].spines['right'].set_visible(False)
        ax2_1[i].spines['top'].set_visible(False)#
        ax2_2[i].spines['right'].set_visible(False)
        ax2_2[i].spines['top'].set_visible(False)

        if i ==0:
            ax2[i].spines['bottom'].set_visible(False)
            ax2_1[i].spines['bottom'].set_visible(False)
            
        ax2[i].set_xlim(3000,15000)
        ax2[i].set_xticks([])
        ax2_1[i].set_xlim(3000,15000)
        ax2_1[i].set_xticks([])


        if i == 0:
            
            ax2[i].set_yticks([0,25,50],minor=True)
            ax2[i].set_yticklabels([],color=blue,rotation=0,minor=False)
            ax2[i].set_yticklabels(['','1',''],color='black',rotation=0,minor=True)
            ax2[i].tick_params(axis='y', which='minor', left=False)
            ax2[i].set_ylim(0,50)

            ax2_1[i].set_yticks([0,25,50],minor=True)
            ax2_1[i].set_yticklabels([],color=blue,rotation=0,minor=False)
            ax2_1[i].set_yticklabels(['','2',''],color='black',rotation=0,minor=True)
            ax2_1[i].tick_params(axis='y', which='minor', left=False)
            ax2_1[i].set_ylim(0,50)

            ax2_2[i].set_yticks([0,25,50],minor=True)
            ax2_2[i].set_yticklabels([],color=blue,rotation=0,minor=False)
            ax2_2[i].set_yticklabels(['','3',''],color='black',rotation=0,minor=True)
            ax2_2[i].tick_params(axis='y', which='minor', left=False)
            ax2_2[i].set_ylim(0,50)
            ax2_1[i].set_ylabel('day')
        else:
            cleanAxes(ax2[i], total=True)
            cleanAxes(ax2_1[i], total=True)
            ax2_2[i].spines['left'].set_visible(False)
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
    #animal_id = data_df.iloc[start_idx]["animal_id"]
    #session_ids = data_df.iloc[start_idx:start_idx + 3]["session_id"].astype(str).tolist()

    save_dir = figures_root /"lickraster"/ "_vs_".join(animal_ids)
    save_dir.mkdir(parents=True, exist_ok=True)

    save_path = save_dir / f"session{session_idx:02d}_lickraster.png"
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    
    
    
import matplotlib.pyplot as plt
from matplotlib import rcParams
import seaborn as sns
import behavior_helper as bh


def rates(data_df, show=True, savepath=None):
    """
    Plot % correct (HR - FR) rates for Cooling, Warming, and Acoustic groups.

    Parameters
    ----------
    data_df : pandas.DataFrame
        Must contain columns:
        ['animal_id', 'hr', 'fr']
        Rows should already be ordered by condition
        (e.g. Ringer / Muscimol / Ringer).
    show : bool
        Whether to call plt.show()
    savepath : str or None
        If provided, saves figure to this path.
    """

    # ---- compute percent correct ----
    data_df = data_df.copy()
    data_df.loc[:, 'percent_corr'] = (data_df.hr + (1- data_df.fr))/2

    print('*** VPL ***')

    # ---- styling ----
    red = [0.8784, 0.0863, 0.1686]
    blue = [0, 0.0032, 0.6471]

    plt.style.use('default')
    rcParams['font.family'] = 'Arial'
    rcParams['axes.linewidth'] = .5
    rcParams['lines.linewidth'] = .5
    rcParams['font.size'] = 7
    rcParams['figure.dpi'] = 300
    rcParams['xtick.labelsize'] = 7
    rcParams['ytick.labelsize'] = 7
    rcParams["errorbar.capsize"] = 3
    rcParams['xtick.major.width'] = .5
    rcParams["xtick.minor.width"] = .5
    rcParams['ytick.major.width'] = .5
    rcParams["ytick.minor.width"] = .5

    # ---- figure / axes ----
    fig = plt.figure(figsize=(4.5, 1.5))
    ax_list = bh.placeAxesOnGrid(fig, dim=(1, 3), yspan=(0, 1), wspace=.4)

    # ======================
    # Cooling
    # ======================
    for ani in ['SNA-061774', 'SNA-061775', 'SNA-061776',
                'JPCM-02879', 'JPCM-02881', 'JPCM-02882']:
        ax_list[0].plot(
            [0, 1, 2],
            data_df.loc[data_df.animal_id == ani, 'percent_corr'],
            color=blue, marker='o', markersize=2, alpha=.75, lw=.5
        )

    for ani in ['JPCM-06669', 'JPCM-06699']:
        ax_list[0].plot(
            [0, 1],
            data_df.loc[data_df.animal_id == ani, 'percent_corr'],
            color=blue, marker='x', markersize=2, alpha=.75, lw=.5
        )

    ax_list[0].set_title('Cooling (n=8)', color=blue, fontsize=7)

    # ======================
    # Warming
    # ======================
    for ani in ['JPO-002300', 'SNA-064220', 'JPO-002302',
                'JPO-002299', 'JPCM-02742', 'JPCM-02736']:
        ax_list[1].plot(
            [0, 1, 2],
            data_df.loc[data_df.animal_id == ani, 'percent_corr'],
            color=red, marker='o', markersize=2, alpha=.75, lw=.5
        )

    for ani in ['JPCM-06671', 'JPCM-06573', 'JPCM-06609',
                'JPCM-06611', 'JPCM-06697']:
        ax_list[1].plot(
            [0, 1],
            data_df.loc[data_df.animal_id == ani, 'percent_corr'],
            color=red, marker='x', markersize=2, alpha=.75, lw=.5
        )

    ax_list[1].set_title('Warming (n=11)', color=red, fontsize=7)

    # ======================
    # Acoustic
    # ======================
    for ani in ['SNA-061777', 'SNA-056313', 'SNA-056316']:
        ax_list[2].plot(
            [0, 1, 2],
            data_df.loc[data_df.animal_id == ani, 'percent_corr'],
            color='grey', marker='o', markersize=2, alpha=.75, lw=.5
        )

    ax_list[2].set_title('Acoustic (n=3)', color='grey', fontsize=7)

    # ---- axis formatting ----
    for i in range(3):
        ax_list[i].set_ylim(-.1, 1.1)
        ax_list[i].set_yticks([0, .5, 1])
        ax_list[i].set_xticks([0, 1, 2])
        ax_list[i].set_xticklabels(['Ringer', 'Muscimol', 'Ringer'])

        if i == 0:
            ax_list[i].set_ylabel('% correct', labelpad=1.5)
            ax_list[i].set_yticklabels(['0', '50', '100'])
        else:
            ax_list[i].set_yticklabels(['', '', ''])

    sns.despine()
    #plt.tight_layout()

    if savepath is not None:
        savepath = Path(savepath)
        savepath.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(savepath, format=savepath.suffix[1:])

    if show:
        plt.show()

    return fig, ax_list


def move_legend(ax, new_loc, **kws):
    old_legend = ax.legend_
    handles = old_legend.legendHandles
    labels = [t.get_text() for t in old_legend.get_texts()]
    title = old_legend.get_title().get_text()
    ax.legend(handles, labels,bbox_to_anchor=new_loc, title=title, **kws)
    
from matplotlib.collections import LineCollection
def get_all_edges(bool_img):
    """
    Get a list of all edges (where the value changes from True to False) in the 2D boolean image.
    The returned array edges has he dimension (n, 2, 2).
    Edge i connects the pixels edges[i, 0, :] and edges[i, 1, :].
    Note that the indices of a pixel also denote the coordinates of its lower left corner.
    """
    edges = []
    ii, jj = np.nonzero(bool_img)
    for i, j in zip(ii, jj):
        # North
        if j == bool_img.shape[1]-1 or not bool_img[i, j+1]:
            edges.append(np.array([[i, j+1],
                                   [i+1, j+1]]))
        # East
        if i == bool_img.shape[0]-1 or not bool_img[i+1, j]:
            edges.append(np.array([[i+1, j],
                                   [i+1, j+1]]))
        # South
        if j == 0 or not bool_img[i, j-1]:
            edges.append(np.array([[i, j],
                                   [i+1, j]]))
        # West
        if i == 0 or not bool_img[i-1, j]:
            edges.append(np.array([[i, j],
                                   [i, j+1]]))

    if not edges:
        return np.zeros((0, 2, 2))
    else:
        return np.array(edges)


def close_loop_edges(edges):
    """
    Combine thee edges defined by 'get_all_edges' to closed loops around objects.
    If there are multiple disconnected objects a list of closed loops is returned.
    Note that it's expected that all the edges are part of exactly one loop (but not necessarily the same one).
    """

    loop_list = []
    while edges.size != 0:

        loop = [edges[0, 0], edges[0, 1]]  # Start with first edge
        edges = np.delete(edges, 0, axis=0)

        while edges.size != 0:
            # Get next edge (=edge with common node)
            ij = np.nonzero((edges == loop[-1]).all(axis=2))
            if ij[0].size > 0:
                i = ij[0][0]
                j = ij[1][0]
            else:
                loop.append(loop[0])
                # Uncomment to to make the start of the loop invisible when plotting
                # loop.append(loop[1])
                break

            loop.append(edges[i, (j + 1) % 2, :])
            edges = np.delete(edges, i, axis=0)

        loop_list.append(np.array(loop))

    return loop_list


def plot_outlines(bool_img, ax=None, **kwargs):
    if ax is None:
        ax = plt.gca()

    edges = get_all_edges(bool_img=bool_img)
    edges = edges - 0.5  # convert indices to coordinates; TODO adjust according to image extent
    outlines = close_loop_edges(edges=edges)
    cl = LineCollection(outlines, **kwargs)
    ax.add_collection(cl)


array = np.zeros((20, 20))
array[4:7, 3:8] = 1
array[4:7, 12:15] = 1
array[7:15, 7:15] = 1
array[12:14, 13:14] = 0

