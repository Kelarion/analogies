#%%
from functools import partial

import numpy as np
import matplotlib.pyplot as plt

import server_utils as su
import icl_tasks
from icl_model import ICLModel, get_lm
from icl_utils import true_dist, uniform_block, ngram
import icl_sweeps as isw
import icl_utils
import plotting as tpl
import automata as auto
import networkx as nx
import util
# import graph_pairs
# import geometry as geo

from icl_probe import Recorder, Patch, at, decoder_layers, interchange

SAVE_DIR = su.SAVE_DIR          # $SCRATCH/icl_results, or $ICL_RESULTS if set

#%%

model = ICLModel(model_name='Qwen/Qwen3.5-35B-A3B-Base', 
                 mode='raw', think=False, k_hide=1,
                 tokens=icl_utils.Vocabulary('words', content=True), 
                 equiv=True, 
                 group={'action', 'node'}, 
                 categories={'kmeans100'},
                 block_delim='\n', seed=0)

lm = get_lm(model.model_name)

#%%
task = icl_tasks.ExhaustiveRelationTask(k=4, d=2, edges=2, index=12,
                                        all_edges=True,   # a graph per sample:
                                        num_trials=16 * [None], 
                                        # share_toks={'action'},
                                        samps=1, 
                                        seed=0)  # no usable swap

episodes, _ = model.bind_all(lm, task.sample()['episodes'])    # words as a run would choose them
n_layers = len(decoder_layers(lm.hf_model))

#%% Sanity check

anchor = at(('user', -1), -2) 

# pair = list(graph_pairs.counterfactuals(episodes[0], 'swap', reorder=True, separate=('structural',)))[0]
pair = list(graph_pairs.counterfactuals(episodes[0], 'reorder', separate=('positional',)))[0]
source = pair.source
base = pair.base

ls = model.render(lm, source)
lb = model.render(lm, base)

#%%

rec = Recorder(['resid_post'], layers=None, where=anchor)

_, ans_source, _ = model.score(lm, source, ls, probe=rec)
src = rec.last
_, ans_base, _ = model.score(lm, base, lb)

#%%
anchor = at( slice(None), slice(None))

Z = []

rec = Recorder(['resid_post'], layers=None, where=anchor)
seq = model.render(lm, episodes[0])

logp, ans, top = model.score(lm, episodes[0], seq, probe=rec)

