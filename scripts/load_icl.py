# %% Setup

from functools import partial

import numpy as np
import matplotlib.pyplot as plt

import server_utils as su
import icl_tasks
from icl_model import ICLModel
from icl_utils import true_dist, uniform_block, ngram
import icl_sweeps as isw
import icl_utils
import plotting as tpl
import automata as auto
import networkx as nx
import util
# import geometry as geo

SAVE_DIR = su.SAVE_DIR          # $SCRATCH/icl_results, or $ICL_RESULTS if set

# %% Load: leave keys out to match any value

task_args = {'task': icl_tasks.ExhaustiveRelationTask,
             'k': 4,
             'd': 2,
             'edges': 2,
             'index': [5,6,7,12],
        #      'index': list(range(10)),
        #      'd': 2,
        #      'degree': 0.9,
        #       'connected': None,
        #       'samps': 100,
                # 'control': [True, False],
                'control': False,
                # 'scramble': 'remap',
                # 'group': {'action', 'node'},
                'share_toks': False,
        }

mod_args = {'model': ICLModel,
        #     'model_name': ['Qwen/Qwen3.8-27B', 'google/gemma-4-31B-it', 'thinkingmachines/Inkling-2-Mini'],
            'model_name': ['Qwen/Qwen3.5-35B-A3B-Base', 'google/gemma-4-31B', 'thinkingmachines/Inkling-2-Mini'],
            'think': False,
        }

# %% Check what a prompt says for a task, without a model (symbols shown as w1, w2, ...)

# su.fetch_results()      # on the laptop: copy new results over from the cluster first
records, prm = su.load_experiments(task_args, mod_args, SAVE_DIR=SAVE_DIR)
isw.varying(prm);         # what differs between the runs, and over what values

# %% Which runs: fix everything except the grid (and line) dimensions

these = {}
these |= {'explicitness': 0}
these |= {'model_name': 'Qwen/Qwen3.5-35B-A3B-Base'}
# these |= {'share_toks': False}
these |= {'group': {'action','node'}}
# these |= {'index': 0}
these |= {'num_trials': [16*[None]]}

# these |= {'scramble'}

rows = 'index'
# rows = 'show'

# cols = 'group'
cols = 'scramble'

# lines = 'num_trials'
lines = None

kl = True                # -KL(Y || model) instead of -cross-entropy (0 = the true distribution)
# kl = False

# isw.varying(prm, isw.select(prm, these));     # what's left varying after `these`

# %% Held-out log-likelihood of each block

refs = {
        # 'uniform': uniform_block,
        # 'true': true_dist,
        'bigram': partial(ngram, order=1, alpha=0.5),
        # 'kernel': partial(icl_utils.cue_ref, weights=(1,1,1))
        }

def plot_perf(ax, tr, color):

    heldout = tr['final']*tr['hidden']
    answer = tr[heldout].groupby(['block'])
    correct = np.array(answer['top_any'].apply(list).tolist()) == np.array(answer['word'].apply(list).tolist())

    ax.plot(correct.mean(-1), c=color)

def plot_probs(ax, tr, color):

    heldout = tr['final']*tr['hidden']
    ll = np.array(tr[heldout].groupby('block')['ll'].apply(list).tolist())
    why  = np.array(tr[heldout].groupby('block')['y'].apply(list).tolist())

    pr = np.exp((ll*why).sum(-1))

    ax.plot(np.median(pr, axis=-1), c=color)
    ax.plot(pr, c=color, alpha=0.1)

def plot_all(ax, tr, color):

    blocks = np.unique(tr['block'])
    for b in blocks:
        heldout = tr['hidden']*(tr['block']==b)
        answer = tr[heldout].groupby(['trial'])
        correct = np.array(answer['top_any'].apply(list).tolist()) == np.array(answer['word'].apply(list).tolist())
        ax.plot(correct.mean(-1), c=color, alpha=0.5 + b/(2*len(blocks)))

def plot_trial_probs(ax, tr, color):

    blocks = np.unique(tr['block'])
    b = np.max(blocks)
    heldout = tr['hidden']*(tr['block']==b)
    ll = np.array(tr[heldout].groupby('trial')['ll'].apply(list).tolist())
    why  = np.array(tr[heldout].groupby('trial')['y'].apply(list).tolist())
    
    pr = np.exp((ll*why).sum(-1))

    ax.plot(np.mean(pr, axis=-1), c=color)
    ax.plot(pr, c=color, alpha=0.1)

def plot_perf_category(ax, tr, color):
    last_block = tr.groupby('sample')['block'].transform('max')
    xs, ys = [], []
    for i, rows in tr.sort_values('t').groupby('sample'):
        cat, blk, word = rows['category'].tolist(), rows['block'].tolist(), rows['word'].tolist()
        name, trial, top = rows['name'].tolist(), rows['trial'].tolist(), rows['top_any'].tolist()
        final = (rows['block'] == last_block.loc[rows.index]).tolist()
        here = {}                                        # (block, category) -> its word
        for t in range(len(cat)):
            here.setdefault((blk[t], cat[t]), word[t])
        follows = {}                                     # (cat, cat) -> {next cat: count}, so far
        for t in range(len(cat)):
            if t >= 2:
                key = (cat[t - 2], cat[t - 1])
                answer = name[t] != 'delim' and t + 1 < len(name) and name[t + 1] == 'delim'
                if final[t] and answer:                  # a trial's answer in the final block
                    seen = follows.get(key, {})
                    c = max(seen, key=seen.get) if seen else None
                    p = here.get((blk[t], c)) if c is not None else None
                    xs.append(trial[t] + 1)
                    ys.append(np.nan if p is None else float(top[t] == p))
                follows.setdefault(key, {})
                follows[key][cat[t]] = follows[key].get(cat[t], 0) + 1
    xs, ys = np.array(xs), np.array(ys)
    trials = np.unique(xs)
    acc = [np.nanmean(ys[xs == x]) if np.isfinite(ys[xs == x]).any() else np.nan for x in trials]
    ax.plot(trials, acc, c=color)

    heldout = tr['hidden']*(tr['block']==tr['block'].max())
    answer = tr[heldout].groupby(['trial'])
    correct = np.array(answer['top_any'].apply(list).tolist()) == np.array(answer['word'].apply(list).tolist())
    ax.plot(trials, correct.mean(-1),'--', c=color)

# def heldout_ll(trace):

#     perf = trace['top_any'] == trace['word']

isw.plot_grid(records, prm, 
              plot_trial_probs,
              rows=rows, cols=cols, hue=lines,
              where=these, refs=refs)

# isw.plot_heldout(records, prm, hue=lines, rows=rows, cols=cols, 
#                  where=these, refs=refs, kl=kl,
#                  err='iqr', traces=0.1, renorm=False)
plt.ylim([0,1])
plt.show()

# %% The trial-by-trial curves (plot_icl), one run per panel
# Only rows and cols can vary here, so if `lines` is set, fix it to one value:
these_icl = these
# these_icl = these | {lines: (None, None)}

isw.plot_runs(records, prm, rows=rows, cols=cols, 
              where=these_icl | {'model_name': 'Qwen/Qwen3.8-27B'},
              n_trl=4000, refs=refs,
              kl=kl, renorm=True)
plt.show()

#%%

#%%

# deez = {'hint': 0, 'model_name': 'Qwen/Qwen3.8-27B', 'share_toks': False, 'num_trials': [16*[16]]}
deez = {
        # 'model_name': 'google/gemma-4-31B-it',
        # 'model_name': 'google/gemma-4-31B',
        # 'model_name': 'Qwen/Qwen3.8-27B',
        'model_name': 'Qwen/Qwen3.5-35B-A3B-Base',
        # 'index': 2,
        # 'describe_task': False,
        # 'num_trials': [1*[None]]
        # 'tokens': icl_utils.Vocabulary('nouns'),
        # 'target': 0,
        # 'geometry': geo.Geometry({'action','node'}, within=2, between=0.5, beta=2),
        # 'show': [{'node'}],
        # 'show': None,
        'group': {'action','node'},
        # 'group': {'block'},
        # 'group': None,
        # 'control': False,
        'index': 7,
        'scramble': None,
        # 'control': False,
        }

refs = {
        # 'uniform': uniform_block,
        # 'true': true_dist,
        'bigram': partial(ngram, order=1, alpha=0.5),
        # 'kernel': partial(icl_utils.cue_ref, weights=(0,1,0))
        }

idx = isw.select(prm, these | deez)

foo = isw.trace(records[idx[0]])

#%%

G = auto.as_graph(records[idx[0]]['metrics']['data']['automaton'][0])
tpl.draw_multigraph(G, 'action')


#%%
# isw.plot_heldout_targets(records, prm, separate=True,
#                  where=these | deez, refs=refs, kl=kl,
#                  err='iqr', traces=0.7, renorm=False)

isw.plot_node_probs(records, prm, prob=True,
                 where=these | deez, over='vocab',
                 err='iqr', traces=0.1)

# isw.plot_heldout(records, prm, hue=lines, rows=rows, cols=cols, 
#                  where=these | deez, refs=refs, kl=kl,keep='fixed samples',
#                  err='iqr', traces=0.5, renorm=False)
# plt.ylim([-3,0.1])
plt.show()

#%%

heldout = foo['final']*foo['hidden']

answer = foo[heldout].groupby(['block'])

correct = np.array(answer['top_any'].apply(list).tolist()) == np.array(answer['word'].apply(list).tolist())

# ba = np.array(foo[heldout].groupby(['block'])['kl_iso'].apply(list).tolist())

#%%

ba = util.group_mean((foo['top_any']==foo['word'])[heldout], foo['block'][heldout])

#%%

edge = np.array([foo['name'][np.roll(heldout,-1)].to_numpy(), 
                 foo['name'][np.roll(heldout,0)].to_numpy(),
                 foo['block'].to_numpy(),
                 ], dtype=str).T


#%%

blk = 3
didit = np.where(foo['ll'][heldout][foo['block'][heldout]==blk] > -0.1)[0]

print(np.array(foo['ll'][heldout][foo['block'][heldout]==blk])[didit])

#%%
dis = 0

G = auto.as_graph(records[idx[0]]['metrics']['data']['automaton'][didit[dis]])
lbl = records[idx[0]]['metrics']['data']['code'][didit[dis]][blk]
G = nx.relabel_nodes(G, {i:n for i,n in enumerate(lbl[-4:])})
tpl.draw_multigraph(G, 'action', with_labels=True)

T = np.array(records[idx[0]]['metrics']['data']['blocks'][didit[dis]][blk])
print(T[-1])
