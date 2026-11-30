import os
import socket
import fnmatch
from contextlib import contextmanager

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # src/.. = repo root


# -- clusters ------------------------------------------------------------------------------------
# Where sweeps can run is described in clusters.toml at the repo root (see the comments there):
# per cluster its ssh host, the repo's path, its big storage, its #SBATCH options, and whether its
# compute nodes can download. Every sweep function takes cluster=NAME; left out, it's the cluster
# this code is running on, else the file's default.

class Cluster:
    """One section of clusters.toml."""
    def __init__(self, name, host=None, repo='~/analogies', scratch='$SCRATCH', hostnames=(),
                 internet=True, download_host=None, max_parallel=8, sbatch=None, cpu_sbatch=None):
        self.name, self.host, self.repo, self.scratch = name, host or name, repo, scratch
        self.hostnames, self.internet = list(hostnames), internet
        self.download_host = download_host or self.host
        self.max_parallel, self.sbatch, self.cpu_sbatch = max_parallel, sbatch or {}, cpu_sbatch or {}

    def directives(self, which='sbatch', overrides=None):
        """Its #SBATCH lines for the GPU jobs ('sbatch') or the CPU download job ('cpu_sbatch'),
        with `overrides` ({option: value}, None to drop an option) on top."""
        opts = {**getattr(self, which), **(overrides or {})}
        return '\n'.join(f'#SBATCH --{k}={v}' for k, v in opts.items() if v is not None)

    def __repr__(self):
        return f'Cluster({self.name!r}, host={self.host!r})'


def _load_clusters():
    path = os.path.join(REPO_DIR, 'clusters.toml')
    if not os.path.exists(path):           # the setup from before clusters.toml: Mila, by env vars
        c = Cluster('mila', host=os.environ.get('ICL_REMOTE_HOST', 'mila'),
                    repo=os.environ.get('ICL_REMOTE_REPO', '~/analogies'))
        return {'mila': c}, 'mila'
    import tomllib
    with open(path, 'rb') as f:
        cfg = tomllib.load(f)
    default = cfg.pop('default', None)
    clusters = {name: Cluster(name, **opts) for name, opts in cfg.items()}
    return clusters, default or next(iter(clusters))


CLUSTERS, DEFAULT_CLUSTER = _load_clusters()


def _cluster_here():
    """The cluster this code is running on ($ICL_CLUSTER, else by host name), or None."""
    name = os.environ.get('ICL_CLUSTER')
    if name:
        return CLUSTERS[name]
    names = {socket.gethostname(), socket.getfqdn()}
    for c in CLUSTERS.values():
        if any(fnmatch.fnmatch(n, pat) for n in names for pat in c.hostnames):
            return c
    return None


HERE = _cluster_here()
_ACTIVE = None


def get_cluster(cluster=None):
    """A Cluster from its name (or itself): by default the one here, else the file's default."""
    if isinstance(cluster, Cluster):
        return cluster
    if cluster is None:
        return HERE or CLUSTERS[DEFAULT_CLUSTER]
    if cluster not in CLUSTERS:
        raise KeyError(f'no cluster {cluster!r} in clusters.toml (have: {", ".join(CLUSTERS)})')
    return CLUSTERS[cluster]


@contextmanager
def _on(cluster):
    """Make `cluster` the one the helpers below talk to (its host, repo and storage)."""
    global _ACTIVE
    prev, _ACTIVE = _ACTIVE, get_cluster(cluster)
    try:
        yield _ACTIVE
    finally:
        _ACTIVE = prev


def _cl():
    return _ACTIVE or get_cluster()


def _is_remote(remote, cl):
    """Whether to reach `cl` over ssh: unless told, whenever it isn't the cluster we're on."""
    return (cl is not HERE) if remote is None else remote


# Where things live here: on a cluster, under its big storage; elsewhere (the laptop) under ~.
# SAVE_DIR: results (Experiment.save_experiment / load_experiments).
# SWEEP_DIR: one folder per submitted sweep: its task/model pickles, job script and logs.
_BASE = os.path.expandvars(HERE.scratch) if HERE else os.environ.get('SCRATCH', os.path.expanduser('~'))
SAVE_DIR = os.environ.get('ICL_RESULTS', os.path.join(_BASE, 'icl_results')) + '/'
SWEEP_DIR = os.environ.get('ICL_SWEEPS', os.path.join(_BASE, 'icl_sweeps'))
JOB_TEMPLATE = os.path.join(REPO_DIR, 'jobs', 'array_template.sh')
WORKER = os.path.join(REPO_DIR, 'jobs', 'run_experiment.py')
DOWNLOAD_TEMPLATE = os.path.join(REPO_DIR, 'jobs', 'download_template.sh')
PREREQUISITE_TEMPLATE = os.path.join(REPO_DIR, 'jobs', 'prerequisite_template.sh')
WEIGHTS = 'jobs/weights.py'          # relative to the repo, run on the cluster
NLTK_DATA = 'jobs/nltk_data.py'      # the NLTK data the code uses: checked, and installed if missing
STATUS = 'jobs/sweep_status.py'

# What the jobs run, so what must match between here and the cluster when submitting from here.
# Anything else (sweep definitions like icl_runs.py, notebooks, plots) can differ freely.
CODE_PATHS = ('src', 'jobs', 'pyproject.toml', 'uv.lock')

import sys
import time
import json
import collections
import hashlib
import re
import shlex
import shutil
import glob
import importlib
import pickle as pkl
import subprocess
import copy
import math
import functools
from dataclasses import dataclass, fields, is_dataclass

import numpy as np
import torch
import torch.optim as optim
from tqdm import tqdm
import itertools as itt

import util

class Build:
    """
    A deferred constructor call, for task_args / mod_args values that are expensive to make:

        'grammar': Build(auto.FSA, Build(auto.cycle, 5), length=1)

    stands for auto.FSA(auto.cycle(5), length=1). Nothing is built when the sweep is
    defined or submitted: Task and Model call build() on their fields when they are
    constructed, i.e. inside the job (nested Builds first). The un-built Build is what is
    recorded in .args, hashed into the save name, and matched by load_experiments, via its
    repr, which spells out the call: automata.FSA(automata.cycle(5), length=1).
    """
    def __init__(self, func, *args, **kwargs):
        self.func, self.args, self.kwargs = func, args, kwargs

    def build(self):
        return self.func(*resolve(self.args), **resolve(self.kwargs))

    def __repr__(self):
        name = f'{self.func.__module__}.{self.func.__qualname__}'
        parts = [_build_repr(a) for a in self.args]
        parts += [f'{k}={_build_repr(v)}' for k, v in sorted(self.kwargs.items())]
        return f'{name}({", ".join(parts)})'

    def __eq__(self, other):              # by what it would build: see canon
        return isinstance(other, Build) and _key(self) == _key(other)

    def __hash__(self):
        return hash(_key(self))


def _build_repr(v):
    if isinstance(v, np.ndarray):
        return f'array({v.tolist()!r})'           # numpy's own repr truncates large arrays
    if isinstance(v, (list, tuple)):
        inner = ', '.join(_build_repr(x) for x in v)
        return f'[{inner}]' if isinstance(v, list) else f'({inner})'
    if isinstance(v, dict):
        return '{' + ', '.join(f'{k!r}: {_build_repr(x)}' for k, x in sorted(v.items(), key=repr)) + '}'
    if isinstance(v, type) or (callable(v) and hasattr(v, '__qualname__')):
        return f'{v.__module__}.{v.__qualname__}'
    return repr(v)


def contains_build(v):
    if isinstance(v, Build):
        return True
    if isinstance(v, (list, tuple)):
        return any(contains_build(x) for x in v)
    if isinstance(v, dict):
        return any(contains_build(x) for x in v.values())
    return False


def resolve(v):
    """v with every Build in it (including inside lists, tuples and dicts) built."""
    if isinstance(v, Build):
        return v.build()
    if isinstance(v, (list, tuple)) and contains_build(v):
        return type(v)(resolve(x) for x in v)
    if isinstance(v, dict) and contains_build(v):
        return {k: resolve(x) for k, x in v.items()}
    return v


class Parameter(np.lib.mixins.NDArrayOperatorsMixin):
    """
    Define an parameter and its range using symbolic expressions. Can be used to 
    define dependencies between iterators by abusing python's native syntax. 

    For example, to iterate k over integers from 1 to 5, and to make j go from 
    1 to 2^k, you'd write:

    1 << k << 5
    1 << j << 2**k
    """

    def __init__(self):

        self.funcs = []
        self.value = None
        self.root_instance = True

        self.checks = [] # logical functions of the parameter (constraints via `|`)

    def generate_values(self):
        """
        This function needs to be implemented in descendent classes, 
        it should return an interable
        """

        raise NotImplementedError

    def __iter__(self):

        return ParamSet(self).__iter__()

    def __bool__(self):

        return bool(np.all([c() for c in self.checks]))

    def __eq__(self, other):

        if isinstance(other, Parameter):
            return id(self) == id(other)
        else:
            return False

    def __hash__(self):

        return id(self)

    def __deepcopy__(self, memo):
        """
        Custom behavior for deepcopy, so root refers to original instance
        """

        clss = self.__class__
        result = clss.__new__(clss)
        memo[id(self)] = result
        for k,v in self.__dict__.items():
            if k in ['roots', 'checks']:
                setattr(result, k, v)
            elif k in ['funcs']:
                setattr(result, k, copy.copy(v))
            else:
                setattr(result, k, copy.deepcopy(v, memo))
        result.root_instance = False

        return result

    def __call__(self, *vals):

        if len(vals) == len(self.roots):
            for r,v in zip(self.roots, vals):
                r.value = v

        if self.root_instance:
            return self.value

        for f, args, kwargs in self.funcs:
            arrgs = []
            for arg in args:
                if isinstance(arg, Parameter):
                    arrgs.append(arg())
                else:
                    arrgs.append(arg)
            ret = f(*tuple(arrgs), **kwargs)

        return ret

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        """
        Keep track of functions, which will be applied to value
        """

        # logics = ['greater', 'less', 'greater_than', 'less_than', 'equal']

        if method == '__call__':

            clone = copy.deepcopy(self)

            ## Union the roots of Parameter inputs
            for this_inp in inputs:
                if isinstance(this_inp, Parameter):
                    if this_inp.root_instance:
                        clone.roots = clone.roots | {this_inp}
                    else:
                        clone.roots = clone.roots | this_inp.roots

            clone.funcs += [(ufunc, inputs, kwargs)]

            return clone

        else:
            return NotImplemented

    def __or__(self, other):
        # print('or')

        if isinstance(other, tuple):
            self.checks.extend(other)
        else:
            self.checks.append(other)

        return self

    def __rshift__(self, other):

        if self.root_instance:
            return ParamSet(self) >> other
        elif isinstance(other, Parameter):
            if other.root_instance:
                return ParamSet(other) << self
            else:
                return ParamSet(self) >> other
        elif isinstance(other,ParamSet):
            return other >> self
        else:
            return ParamSet(self) >> other

    def __lshift__(self, other):

        if self.root_instance:
            return ParamSet(self) << other
        elif isinstance(other, Parameter):
            if other.root_instance:
                return ParamSet(other) >> self
            else:
                return ParamSet(self) << other
        elif isinstance(other,ParamSet):
            return other >> self
        else:
            return ParamSet(self) << other

    def __rrshift__(self, other):

        if self.root_instance:
            return ParamSet(self) << other
        elif isinstance(other, Parameter):
            if other.root_instance:
                return ParamSet(other) >> self
            else:
                return ParamSet(self) << other
        elif isinstance(other,ParamSet):
            return other >> self
        else:
            return ParamSet(self) << other

    def __rlshift__(self, other):

        if self.root_instance:
            return ParamSet(self) >> other
        elif isinstance(other, Parameter):
            if other.root_instance:
                return ParamSet(other) << self
            else:
                return ParamSet(self) >> other
        elif isinstance(other,ParamSet):
            return other >> self
        else:
            return ParamSet(self) >> other


## Clothing
class Set(Parameter):
    """
    A parameter which takes values from a pre-defined set
    """

    def __init__(self, values):

        super(Set, self).__init__()

        self.values = values

        roots = set()
        for val in values:
            roots = roots | _param_roots(val)

        if len(roots) > 0:
            self.roots = roots
        else:
            self.roots = {self}

    def generate_values(self):

        return [_eval_params(v) for v in self.values]


def _param_roots(v):
    """The root parameters a value depends on, looking inside lists, tuples and dicts
    (so Set([[k, 2 * k]]) depends on k)."""
    if isinstance(v, Parameter):
        return set(v.roots)
    if isinstance(v, (list, tuple)):
        return set().union(*(_param_roots(x) for x in v)) if v else set()
    if isinstance(v, dict):
        return set().union(*(_param_roots(x) for x in v.values())) if v else set()
    return set()


def _eval_params(v):
    """v with every parameter in it (inside lists, tuples and dicts too) evaluated."""
    if isinstance(v, Parameter):
        return v()
    if isinstance(v, (list, tuple)):
        return type(v)(_eval_params(x) for x in v)
    if isinstance(v, dict):
        return {k: _eval_params(x) for k, x in v.items()}
    return v


class Integer(Parameter):

    def __init__(self, num=None, step=None):

        super(Integer, self).__init__()

        self.num = num
        self.step = step

        self.roots = {self} # base parameter, without any functions applied

    def generate_values(self, lb, ub):

        if self.step is not None:
            step = self.step
        elif self.num is not None:
            # `num` sets the step via floor-division; clamp to >=1 so that asking
            # for more points than the integer span gives the whole span rather
            # than a zero step (np.arange ZeroDivisionError).
            step = max(1, int((ub - lb) // self.num))
        else:
            raise ValueError('Need to define either step size or number')

        return np.arange(lb, ub+1, step)


class Real(Parameter):

    def __init__(self, num=None, step=None):

        super(Real, self).__init__()

        self.num = num
        self.step = step

        self.roots = {self} # base parameter, without any functions applied

    def generate_values(self, lb, ub):

        if self.num is not None:
            num = self.num
        elif self.step is not None:
            num = int((ub - lb) // self.step)
        else:
            raise ValueError('Need to define either step size or number')

        return np.linspace(lb, ub, num=num) 


## utility classes that should be hidden to user
class ParamSet:
    """
    A set of values of a parameter
    """

    def __init__(self, param):

        self.param = param

        self.lb = None 
        self.ub = None 

    def __iter__(self):

        ## Disallow iteration with parametric bounds
        if isinstance(self.lb, Parameter) or isinstance(self.ub, Parameter):
            raise TypeError('Not iterable: range depends on other parameters')

        return ParamIter(self).__iter__()

    def init_values(self):
        """
        Return the set of values which satisfy constraints
        """

        # a parameter derived from others (2 * k, k + 1): its one value, given theirs
        if not self.param.root_instance and self.lb is None and self.ub is None:
            values = [self.param()]
        elif isinstance(self.param, Set):
            values = self.param.generate_values()

        else:
            if isinstance(self.lb, Parameter):
                lb = self.lb()
            else:
                lb = self.lb

            if isinstance(self.ub, Parameter):
                ub = self.ub()
            else:
                ub = self.ub

            values = self.param.generate_values(lb, ub)

        if len(values) == 0:          # e.g. a range whose bounds cross for this outer value
            return iter(())
        self.param.value = values[0]

        if self.param.root_instance:
            return filter(self.valid , values) 
        else:
            return values.__iter__()


    def dependencies(self):
        """
        Return a set of all parameters which constrain this set
        """

        deps = self.param.roots - {self.param}
        for c in self.param.checks:
            deps = deps | c.roots - {self.param}

        if isinstance(self.lb, Parameter):
            deps = deps | self.lb.roots
            
        if isinstance(self.ub, Parameter):
            deps = deps | self.ub.roots

        return deps 

    def valid(self, val):

        # if self.param not in self.param.roots:
        #     raise Exception('Can only check constraints on root parameters')
        # else:
        self.param.value = val

        return bool(np.all([c() for c in self.param.checks]))

    def __bool__(self):
        return bool(np.all([c() for c in self.param.checks]))

    def __rshift__(self, other):
        # print('rshift')
        self.lb = other

        return self

    def __lshift__(self, other):
        # print('lshift')
        self.ub = other

        return self

    def __rrshift__(self, other):
        # print('rrshift')
        self.ub = other

        return self

    def __rlshift__(self, other):
        # print('rlshift')
        self.lb = other

        return self

    def __mod__(self, other):

        if isinstance(other, ParamIter):
            return ParamIter(self, *other.sets)
        elif isinstance(other, ParamSet):
            return ParamIter(self, other)
        elif isinstance(other, Parameter):
            return ParamIter(self, ParamSet(other))
        else:
            raise Exception('Multiplication not defined for %s'%type(other))

    def __rmod__(self, other):

        if isinstance(other, ParamIter):
            return ParamIter(self, *other.sets)
        elif isinstance(other, ParamSet):
            return ParamIter(self, other)
        elif isinstance(other, Parameter):
            return ParamIter(self, ParamSet(other))
        else:
            raise Exception('Multiplication not defined for %s'%type(other))

    def __or__(self, other):
        # print('or')

        if isinstance(other, tuple):
            self.param.checks.extend(other)
        else:
            self.param.checks.append(other)

        return self

class ParamIter:
    """
    Iterator over the product of parameter sets
    """

    def __init__(self, *sets):

        self.sets = sets

    def __iter__(self):

        params = [s.param for s in self.sets]

        ## Construct a partial order of parameter dependencies
        self.couplings = {i: set() for i in range(len(self.sets))}
        for i,s in enumerate(self.sets):

            for dep in s.dependencies():
                if dep in params:
                    j = params.index(dep)
                    self.couplings[j].add(i)
                else:
                    raise Exception('Constraining parameters not included!')

        ## coupling graph needs to be acyclic
        if util.is_cyclic(self.couplings):
            raise Exception("Parameters have cyclic dependencies, that's bad (`^`)")

        self.order = util.topsort(self.couplings)
        self.inv_ord = np.argsort(self.order)

        return self._combos(0, [None] * len(self.order))

    def _combos(self, depth, current):
        """Nested for loops over the sets in dependency order. Each set's values are made
        once the sets it depends on hold their current values, so a range that is empty
        for some outer value skips just that value."""
        if depth == len(self.order):
            yield tuple(current[i] for i in self.inv_ord)
            return
        s = self.sets[self.order[depth]]
        for val in s.init_values():
            if s.param.root_instance:
                s.param.value = val       # what the sets below see
            current[depth] = val
            yield from self._combos(depth + 1, current)

    def __mod__(self, other):

        ## Support products between paramter sets, parameters, lists, and tuples

        if isinstance(other, ParamIter):
            return ParamIter(*self.sets, *other.sets)
        elif isinstance(other, ParamSet):
            return ParamIter(*self.sets, other)
        elif isinstance(other, Parameter):
            return ParamIter(*self.sets, ParamSet(other))
        else:
            raise Exception('Multiplication not defined for %s'%type(other))

    def __rmod__(self, other):

        ## Support products between paramter sets, parameters, lists, and tuples

        if isinstance(other, ParamIter):
            return ParamIter(*self.sets, *other.sets)
        elif isinstance(other, ParamSet):
            return ParamIter(*self.sets, other)
        elif isinstance(other, Parameter):
            return ParamIter(*self.sets, ParamSet(other))
        else:
            raise Exception('Multiplication not defined for %s'%type(other))


##############################################################################
########### Utility functions ################################################
##############################################################################

def _plain(v):
    """numpy scalars as Python ones, also inside lists, tuples and dicts."""
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, (list, tuple)):
        return type(v)(_plain(x) for x in v)
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    return v


def parse_params(dictionary, forbidden_keys=None):
    """
    This takes dict with variable values, and outputs each combination
    """

    if forbidden_keys is None:
        forbidden_keys = []

    variable_prms = {}
    matched_prms = {}
    fixed_prms = {}
    for k,v in dictionary.items():
        if k in forbidden_keys:
            continue
        if isinstance(v, Parameter):
            variable_prms[k] = ParamSet(v)
        elif isinstance(v, ParamSet):
            variable_prms[k] = v
        elif type(v) is list:
            variable_prms[k] = ParamSet(Set(v))
        elif type(v) is tuple:
            matched_prms[k] = v 
        else:
            fixed_prms[k] = v

    ### Handle variables
    if len(matched_prms)>0: 
        if len(np.unique([len(v) for v in matched_prms.values()]))>1:
            raise ValueError('Tuple arguments must all be the same length you dingus!')
        tup_keys = tuple(matched_prms.keys())
        tup_vals = list(zip(*matched_prms.values()))
    else:
        tup_keys = ()
        tup_vals = [()]

    ## The same parameter under several keys ('k': k, 'edges': k) takes one value: sweep
    ## it under the first key, and copy that value to the others
    alias, first = {}, {}
    for k, ps in list(variable_prms.items()):
        p = ps.param
        if p.root_instance and id(p) in first:
            alias[k] = first[id(p)]
            del variable_prms[k]
        elif p.root_instance:
            first[id(p)] = k

    if len(variable_prms)>0:
        var_k, var_v = zip(*variable_prms.items())
    else:
        var_k = ()
        var_v = ()

    ## Make experiment dictionaries (iterators yield numpy scalars: hand out plain Python
    ## values, swept, matched and fixed alike, so the jobs and the saved args see the
    ## same types whichever way a value was given)
    out_dicts = []
    fixed_prms = _plain(fixed_prms)
    for var_vals in ParamIter(*var_v):
        var_vals = tuple(_plain(v) for v in var_vals)
        for mch_vals in tup_vals:
            d = dict(zip(var_k+tup_keys, var_vals+_plain(mch_vals)), **fixed_prms)
            d.update({k: d[src] for k, src in alias.items()})
            out_dicts.append({k: d[k] for k in dictionary if k in d})   # in the given order

    return out_dicts


def _remote(cmd, capture=True, host=None):
    """Run `cmd` in a login shell on the current cluster's host (or `host`), so its environment
    ($SCRATCH, PATH, ...) is set."""
    host = host or _cl().host
    out = subprocess.run(['ssh', host, 'bash -lc ' + shlex.quote(cmd)],
                         capture_output=capture, text=True)
    if out.returncode:
        raise RuntimeError(f'on {host}: {cmd}\n{out.stderr if capture else ""}')
    return out.stdout.strip() if capture else None


def _scratch_sh():
    """Shell snippets, run on the cluster, for its storage, results and sweeps folders."""
    s = _cl().scratch
    return s, '${ICL_RESULTS:-' + s + '/icl_results}', '${ICL_SWEEPS:-' + s + '/icl_sweeps}'


def _code_id(cwd=REPO_DIR):
    """The committed state of CODE_PATHS: git's hash of each at HEAD ('-' if absent)."""
    ids = []
    for p in CODE_PATHS:
        r = subprocess.run(['git', 'rev-parse', f'HEAD:{p}'], cwd=cwd, capture_output=True, text=True)
        ids.append(r.stdout.strip() if r.returncode == 0 else '-')
    return ' '.join(ids)


_CODE_ID_SH = ('for p in ' + ' '.join(CODE_PATHS) + '; do git rev-parse HEAD:$p 2>/dev/null || echo -; done '
               "| paste -sd' '; git status --porcelain --untracked-files=no -- "
               + ' '.join(CODE_PATHS) + ' | wc -l')     # the same, run in the cluster's checkout


def _git(*args, cwd=REPO_DIR):
    return subprocess.run(['git', *args], cwd=cwd, capture_output=True, text=True).stdout.strip()


def send_to_server(task_args, mod_args, run_remote=True, verbose=False,
                   name=None, max_parallel=None, template=None, remote=None, check_commit=True,
                   ensure_weights=True, ensure_prerequisites=True, ensure_data=True,
                   per_job=1, exclude=None,
                   dry_run=False, attach=(), cluster=None, sbatch=None, where=None,
                   validate=True, rehearse=None):
    """
    Submit every task x model combination as one Slurm job array.

    Any values which are list-type are combined independently; tuple-type values are
    matched 1-1 (see parse_params). Only the arguments are pickled; tasks and models are
    built inside the jobs.

    Each call gets its own folder <sweeps>/<name or timestamp>/ with the task_i / model_j
    pickles, the job script and the logs, so a new sweep can't overwrite the inputs of one
    still in the queue. Array task k runs task k % n_task with model k // n_task (see
    jobs/run_experiment.py); results go to the cluster's SAVE_DIR.

    cluster: which cluster in clusters.toml to run on: by default the one this is running on,
        else the file's default. Its section gives the #SBATCH options, storage and so on.
    validate: before anything is written or submitted (and in dry runs), construct every task
        and model the sweep uses, so argument mistakes caught at construction (a misspelled
        option, an inconsistent setting) stop it here instead of failing every job. True for
        both; 'models' for models only (tasks can be slow to construct, e.g. building graphs);
        False to skip.
    rehearse: also run up to this many of the sweep's combinations here without the model's
        weights (see rehearsal.py), chosen to cover every value of every setting the sweep varies,
        on their first 2 samples: loading code, tokenizer, chat template, pools, prompts and
        geometry run for real, so mistakes there show up before anything is queued. True for 20.
    where: which task x model combinations to run, for settings that only make sense together:
        a function where(task, model) -> bool, given each combination's arguments as dicts (with
        the classes' defaults filled in, so every field is there). E.g. a geometry only for
        tasks with more than one block:
            where=lambda t, m: m['geometry'] is None or len(t['num_trials']) > 1
        The combinations kept go to the sweep's combos.json.
    sbatch: #SBATCH options for this sweep's jobs over the cluster's, e.g. {'time': '1-12:00:00'}
        for longer runs (None as a value drops one of the cluster's options).
    remote: None submits with sbatch here when here is that cluster, else over ssh to its
        host (pickles written here, copied over with rsync). True/False forces it.
    check_commit: when submitting remotely, refuse unless the cluster's checkout has the
        same committed code as here (CODE_PATHS: src/, jobs/, pyproject.toml, uv.lock), since
        the jobs run the cluster's code on pickles made here. Other files, like the sweep
        definitions, needn't be committed or synced at all.
    Each sweep folder gets a definition.txt: task_args, mod_args, these options and the code
    commit, so a sweep's record doesn't depend on the definition being committed.
    ensure_weights: if the model class has a model_name field, check that each model in the
        sweep is fully in the cluster's Hugging Face cache. For any that isn't: on clusters
        whose compute nodes have internet, first submit a CPU job that downloads it, and make
        the array wait for that job to succeed; on the others, download it now, before
        submitting, on the cluster's download_host.
    ensure_data: check that the NLTK data the code uses (jobs/nltk_data.py) is installed on the
        cluster, and install what's missing first (on download_host): jobs can't fetch it on
        clusters whose compute nodes have no internet.
    ensure_prerequisites: if the task or model class has a `prerequisites(args)` classmethod
        (e.g. icl_model.ICLModel: the stored token categories its geometry names), check each
        file it declares for the sweep's combinations on the cluster; for any that is missing
        or stale, first submit a job that makes it (jobs/prerequisite_template.sh; after the
        download, if any), and make the array wait for those too. Each such job is named after
        its file and runs as a singleton, so concurrent sweeps make a file only once. With
        run_remote=False they are made here instead, before the first array task.
    per_job: combinations each array task runs, one after another in one process, so the
        model is loaded once per job instead of once per combination. Loading a large model
        can take longer than a short experiment, and many jobs loading at once strain the
        shared filesystem: for short runs, pick per_job so a job lasts tens of minutes.
        Consecutive combinations share a model, so a job loads one (or two, at a boundary).
    exclude: nodes to keep the jobs off, e.g. ['cn-g028'] for a node with known problems.
    run_remote=False runs the first array task here instead, for debugging.
    max_parallel caps how many array tasks run at once (default: the cluster's).
    dry_run: say what would be submitted (combinations, missing weights and prerequisites, on
        the cluster if remote) and stop, writing and submitting nothing.
    attach: files to copy into the sweep folder alongside the pickles (e.g. the spec file
        `sweeps send` read the arguments from), so the folder records how it was made.
    """
    with _on(cluster) as cl:
        return _send(task_args, mod_args, run_remote, verbose, name,
                     max_parallel or cl.max_parallel, template,
                     run_remote and _is_remote(remote, cl), check_commit, ensure_weights,
                     ensure_prerequisites, per_job, exclude, dry_run, attach, sbatch, ensure_data,
                     where, validate, rehearse)


def _send(task_args, mod_args, run_remote, verbose, name, max_parallel, template, remote,
          check_commit, ensure_weights, ensure_prerequisites, per_job, exclude, dry_run, attach,
          sbatch=None, ensure_data=True, where=None, validate=True, rehearse=None):
    """send_to_server, for the cluster _on() made current."""
    cl = _cl()
    tasks = parse_params(task_args, forbidden_keys=['task'])
    models = parse_params(mod_args, forbidden_keys=['model'])
    for args in tasks + models:         # a value with no stable save name: fail here, not in
        canon(args)                     # every job when it saves
    n_task, n_all = len(tasks), len(tasks) * len(models)
    pairs = _filter_combinations(task_args, tasks, mod_args, models, where)
    n_tot = n_all if pairs is None else len(pairs)
    kept = (f'{n_tot} of {n_all} combinations (where=)' if pairs is not None
            else f'{n_task} tasks x {len(models)} models = {n_tot} combinations')
    if pairs is not None:          # only the models and tasks some combination still uses
        models_used = [models[i] for i in sorted({mi for _, mi in pairs})]
        tasks_used = [tasks[i] for i in sorted({ti for ti, _ in pairs})]
    else:
        models_used, tasks_used = models, tasks
    n_jobs = -(-n_tot // per_job)
    if validate:
        problems = _validate(task_args, tasks_used if validate is True else [], mod_args, models_used)
        if problems and not dry_run:
            raise ValueError(f'{problems} setting(s) of the sweep fail when constructed (above): '
                             'nothing was submitted')
    if rehearse:
        import rehearsal
        bad = rehearsal.rehearse(task_args, tasks, mod_args, models, pairs,
                                 n=20 if rehearse is True else int(rehearse))
        if bad and not dry_run:
            raise ValueError(f'{bad} rehearsed combination(s) failed (above): nothing was submitted')
    name = name or time.strftime('%Y%m%d-%H%M%S')

    if remote:
        here = _code_id()
        if _git('status', '--porcelain', '--untracked-files=no', '--', *CODE_PATHS):
            print('warning: uncommitted changes to the code here (src/, jobs/, ...); the jobs '
                  'run the cluster\'s code, so they won\'t see them')
        sc, res_sh, sw_sh = _scratch_sh()
        info = _remote(f'echo {sc}; echo {res_sh}; echo {sw_sh}; '
                       f'cd {cl.repo} && pwd && {_CODE_ID_SH}').splitlines()
        scratch, results, sweeps, repo, there, there_dirty = info[-6:]   # past any login chatter
        if check_commit and here != there:
            raise RuntimeError('the code the jobs run (' + ', '.join(CODE_PATHS) + ') differs '
                               'between here and the cluster at their latest commits: push here '
                               'and pull there first (or check_commit=False). Other files, like '
                               'the sweep definitions, needn\'t match.')
        if int(there_dirty.strip() or 0):
            print('warning: the cluster\'s checkout has uncommitted changes to the code; '
                  'the jobs will run them')
        sweep = os.path.join(sweeps, name)
    else:
        scratch, repo, results = _BASE, REPO_DIR, SAVE_DIR.rstrip('/')
        sweep = os.path.join(SWEEP_DIR, name)

    local = os.path.join(SWEEP_DIR, name)        # where the files are written
    if os.path.exists(local):
        raise FileExistsError(f'{local} already exists; pick another name')
    if dry_run:
        names = _model_names(mod_args, models_used) if ensure_weights else []
        missing = _missing_weights(names, scratch, repo, remote) if names else {}
        prereqs = _prerequisites(task_args, tasks_used, mod_args, models_used) if ensure_prerequisites else []
        needed = _missing_prerequisites(prereqs, repo, remote) if prereqs else {}
        where_to = f'{cl.name} ({cl.host}):{sweep}' if remote else f'{cl.name}: {sweep}'
        print(f'Dry run: {kept}, '
              f'in {n_jobs} array tasks of up to {per_job}, {max_parallel} at once, into {where_to}')
        how = 'in a CPU job' if cl.internet else f'now, on {cl.download_host}'
        for m, why in missing.items():
            print(f'  would download first ({how}): {m}  ({why})')
        for p, why in needed.values():
            print(f'  would make first: {p["what"]}  ({why})')
        if names and not missing:
            print(f'  weights cached: {", ".join(names)}')
        if prereqs and not needed:
            print(f'  prerequisites present: {len(prereqs)}')
        if ensure_data and run_remote:
            nltk_missing = _missing_nltk(repo, remote)
            print(f'  would install NLTK data first: {", ".join(nltk_missing)}' if nltk_missing
                  else '  NLTK data installed')
        return None
    if ensure_data and run_remote:
        _ensure_nltk(repo, remote)
    os.makedirs(os.path.join(local, 'logs'))

    for i, args in enumerate(tasks):
        with open(os.path.join(local, 'task_%d.pkl' % i), 'wb') as f:
            pkl.dump({'task': task_args['task'], 'args': args}, f)
    for j, args in enumerate(models):
        with open(os.path.join(local, 'model_%d.pkl' % j), 'wb') as f:
            pkl.dump({'model': mod_args['model'], 'args': args}, f)
    for path_ in attach:
        shutil.copy(path_, os.path.join(local, os.path.basename(path_)))
    with open(os.path.join(local, 'sweep.json'), 'w') as f:
        json.dump({'n_task': n_task, 'n_tot': n_tot, 'per_job': per_job, 'cluster': cl.name}, f)
    if pairs is not None:              # the worker and sweep_status follow these (task, model) pairs
        with open(os.path.join(local, 'combos.json'), 'w') as f:
            json.dump(pairs, f)
    _write_definition(local, task_args, mod_args,
                      dict(cluster=cl.name, per_job=per_job, max_parallel=max_parallel,
                           exclude=exclude, remote=remote, ensure_weights=ensure_weights,
                           sbatch=sbatch, where=_describe(where), kept=kept))
    if verbose:
        print(f'{kept}, in {n_jobs} jobs of up to {per_job}, in {sweep} on {cl.name}')

    prereqs = (_prerequisites(task_args, tasks, mod_args, models) if ensure_prerequisites else [])
    if not run_remote:
        for p, why in _missing_prerequisites(prereqs, REPO_DIR, False).values():
            print(f'Making first, here: {p["what"]} ({why})')
            subprocess.check_call([sys.executable, *p['make']], cwd=REPO_DIR)
        print('Running the first job here...')
        subprocess.check_call([sys.executable, WORKER, '0', str(n_task), local,
                               str(per_job), str(n_tot)])
        return local

    fill = dict(last=n_jobs - 1, n_tot=n_tot, per_job=per_job, n_task=n_task, sweep_dir=sweep,
                repo=repo, scratch=scratch, results=results, max_parallel=max_parallel,
                sbatch=cl.directives('sbatch', sbatch), cpu_sbatch=cl.directives('cpu_sbatch'))
    with open(template or JOB_TEMPLATE) as f:
        script = f.read().format(**fill)
    with open(os.path.join(local, 'job_script.sh'), 'w') as f:
        f.write(script)

    names = _model_names(mod_args, models_used) if ensure_weights else []
    missing = _missing_weights(names, scratch, repo, remote) if names else {}
    if missing and not cl.internet:     # compute nodes can't download: do it now, outside Slurm
        _download_now(missing, scratch, repo, remote)
        missing = _missing_weights(names, scratch, repo, remote)
        if missing:
            raise RuntimeError(f'still not complete after downloading on {cl.download_host}: {missing}')
    if missing:
        with open(DOWNLOAD_TEMPLATE) as f:
            script = f.read().format(models=' '.join(shlex.quote(m) for m in missing), **fill)
        with open(os.path.join(local, 'download.sh'), 'w') as f:
            f.write(script)

    needed = _missing_prerequisites(prereqs, repo, remote) if prereqs else {}
    if needed:
        with open(PREREQUISITE_TEMPLATE) as f:
            template_ = f.read()
        for k, (p, _) in enumerate(needed.values()):
            with open(os.path.join(local, f'prerequisite_{k}.sh'), 'w') as f:
                f.write(template_.format(command=' '.join(shlex.quote(a) for a in p['make']),
                                         what=p['what'], log=f'prerequisite_{k}', **fill))

    if remote:
        _remote(f'mkdir -p {sweep}')
        subprocess.run(['rsync', '-a', local + '/', f'{cl.host}:{sweep}/'], check=True)

    after = []
    if missing:
        after.append(_sbatch(os.path.join(sweep, 'download.sh'), remote))
        for m, why in missing.items():
            print(f'Not cached on the cluster: {m}\n    ({why})')
        print(f'Downloading first (job {after[0]}); the array starts once that succeeds.')
    for k, (p, why) in enumerate(needed.values()):
        name_ = 'prep-' + hashlib.md5(p['key'].encode()).hexdigest()[:10]
        job_ = _sbatch(os.path.join(sweep, f'prerequisite_{k}.sh'), remote, after=after[:1],
                       extra=[f'--job-name={name_}'], singleton=True)
        print(f'Not on the cluster: {p["what"]}\n    ({why})\n    making it first (job {job_}, '
              f'log {sweep}/logs/prerequisite_{k}.out)')
        after.append(job_)
    extra = [f'--exclude={",".join(exclude)}'] if exclude else []
    job = _sbatch(os.path.join(sweep, 'job_script.sh'), remote, after=after, extra=extra)
    _record_job(sweep, job, remote)
    print(f'Submitted batch job {job} ({n_jobs} array tasks) on {cl.name}')
    return sweep


def _in_repo(cmd, repo, remote, host=None, capture=True):
    """Run a shell command in the repo's checkout on the current cluster (over ssh if remote,
    on `host` if given); its output if captured."""
    full = f'cd {repo} && {cmd}'
    if remote:
        return _remote(full, capture=capture, host=host)
    r = subprocess.run(['bash', '-c', full], capture_output=capture, text=True)
    if r.returncode:
        raise RuntimeError(f'{cmd}: ' + ((r.stderr or '').strip().splitlines() or ['failed'])[-1])
    return r.stdout


def _missing_nltk(repo, remote):
    """The NLTK packages jobs/nltk_data.py lists that aren't installed on the current cluster."""
    return json.loads(_in_repo(f'.venv/bin/python {NLTK_DATA} check', repo, remote).strip().splitlines()[-1])


def _ensure_nltk(repo, remote):
    """Install any missing NLTK data on the current cluster before its jobs need it: on its
    download_host over ssh, or here when here is that cluster."""
    need = _missing_nltk(repo, remote)
    if not need:
        return
    cl = _cl()
    print(f'NLTK data not installed on {cl.name}: {", ".join(need)}; installing now'
          + (f', on {cl.download_host}' if remote else ''), flush=True)
    _in_repo(f'.venv/bin/python {NLTK_DATA} download', repo, remote,
             host=cl.download_host if remote else None, capture=False)


def _download_now(missing, scratch, repo, remote):
    """Download model weights before submitting, for clusters whose compute nodes have no
    internet: on its download_host over ssh, or here when here is that cluster."""
    cl = _cl()
    names = ' '.join(shlex.quote(m) for m in missing)
    cmd = (f'cd {repo} && HF_HOME={scratch}/.cache/huggingface '
           f'HF_TOKEN_PATH=$HOME/.cache/huggingface/token .venv/bin/python {WEIGHTS} download {names}')
    for m, why in missing.items():
        print(f'Not cached on {cl.name}: {m}\n    ({why})')
    where = cl.download_host if remote else socket.gethostname()
    print(f"{cl.name}'s compute nodes have no internet: downloading now, on {where} "
          '(this can take a while for large models)...', flush=True)
    if remote:
        _remote(cmd, capture=False, host=cl.download_host)
    else:
        subprocess.run(['bash', '-c', cmd], check=True)


def _write_definition(folder, task_args, mod_args, options):
    """A readable record of what a sweep was asked to run: definition.txt in its folder."""
    commit = _git('rev-parse', 'HEAD') or '?'
    dirty = bool(_git('status', '--porcelain', '--untracked-files=no', '--', *CODE_PATHS))
    fmt = lambda d: '{\n' + ''.join(f'    {k!r}: {v!r},\n' for k, v in d.items()) + '}'
    with open(os.path.join(folder, 'definition.txt'), 'w') as f:
        f.write(f"# submitted {time.strftime('%Y-%m-%d %H:%M:%S')} from {socket.gethostname()}\n"
                f"# code here: {commit}" + (' + uncommitted changes' if dirty else '') + '\n'
                f'task_args = {fmt(task_args)}\n\nmod_args = {fmt(mod_args)}\n\n'
                f'options = {options!r}\n')


def _defaults(cls):
    """{field: default} for a dataclass's fields that have one."""
    from dataclasses import fields, MISSING
    out = {}
    for f in fields(cls):
        if f.default is not MISSING:
            out[f.name] = f.default
        elif f.default_factory is not MISSING:
            out[f.name] = f.default_factory()
    return out


def _validate(task_args, tasks, mod_args, models):
    """Construct every model and task setting of a sweep, as its jobs would first thing, and report
    the ones that raise, grouped by error. Returns how many failed."""
    t0, failures = time.time(), collections.defaultdict(list)
    for what, cls, settings in (('model', mod_args['model'], models), ('task', task_args['task'], tasks)):
        for i, args in enumerate(settings):
            try:
                cls(**args)
            except Exception as e:
                failures[(what, f'{type(e).__name__}: {e}'.splitlines()[0][:200])].append(args)
    took = time.time() - t0
    checked = f'{len(models)} model and {len(tasks)} task settings' if tasks else f'{len(models)} model settings'
    if not failures:
        print(f'  constructed all {checked} without errors ({took:.1f}s)')
        return 0
    n = sum(len(v) for v in failures.values())
    print(f'  {n} of the {len(models) + len(tasks)} settings ({checked}) fail when constructed ({took:.1f}s):')
    for (what, err), bad in sorted(failures.items(), key=lambda x: -len(x[1])):
        print(f'    {len(bad)} {what} setting(s): {err}')
        varying = {k for k in bad[0] if len({_canon_str(b.get(k)) for b in bad}) > 1}
        example = {k: v for k, v in bad[0].items() if k not in varying}
        print(f'      e.g. {_short(example)}' + (f'  (varying: {", ".join(sorted(varying))})' if varying else ''))
    return n


def _canon_str(v):
    return repr(sorted(v, key=repr)) if isinstance(v, (set, frozenset)) else repr(v)


def _short(d, width=160):
    text = ', '.join(f'{k}={v!r}' for k, v in d.items())
    return text if len(text) <= width else text[:width] + ' ...'


def _filter_combinations(task_args, tasks, mod_args, models, where):
    """[[task index, model index], ...] of the combinations where(task, model) keeps, by model
    so a job's chunk shares one; None without a where, or when it keeps them all."""
    if where is None:
        return None
    tdef, mdef = _defaults(task_args['task']), _defaults(mod_args['model'])
    pairs = [[ti, mi] for mi, m in enumerate(models) for ti, t in enumerate(tasks)
             if where({**tdef, **t}, {**mdef, **m})]
    if not pairs:
        raise ValueError(f'where= keeps none of the {len(tasks) * len(models)} combinations')
    return None if len(pairs) == len(tasks) * len(models) else pairs


def _describe(fn):
    """A function's source for definition.txt (its name if the source can't be read)."""
    if fn is None:
        return None
    import inspect
    try:
        return inspect.getsource(fn).strip()
    except (OSError, TypeError):
        return getattr(fn, '__qualname__', repr(fn))


def _model_names(mod_args, models):
    """The model_name of every model in the sweep (the field's default where not given),
    or [] if the model class has no model_name field."""
    cls = mod_args['model']
    if not is_dataclass(cls):
        return []
    default = {f.name: f.default for f in fields(cls)}
    if 'model_name' not in default:
        return []
    return sorted({m.get('model_name', default['model_name']) for m in models})


def _missing_weights(names, scratch, repo, remote):
    """{name: why} for the `names` not fully in the cluster's Hugging Face cache (jobs/weights.py)."""
    hf_home = f'{scratch}/.cache/huggingface'
    if remote:
        args = ' '.join(shlex.quote(n) for n in names)
        out = _remote(f'cd {repo} && HF_HOME={hf_home} .venv/bin/python {WEIGHTS} check {args}')
    else:
        out = subprocess.run([sys.executable, os.path.join(repo, WEIGHTS), 'check', *names],
                             capture_output=True, text=True, check=True,
                             env={**os.environ, 'HF_HOME': hf_home}).stdout
    return json.loads(out.strip().splitlines()[-1])


def _prerequisites(task_args, tasks, mod_args, models):
    """What the task and model classes declare their combinations need first (a
    `prerequisites(args)` classmethod returning dicts with 'key', 'check', 'make' and 'what';
    see icl_model.ICLModel), each once."""
    out = {}
    for cls, argsets in ((task_args['task'], tasks), (mod_args['model'], models)):
        declare = getattr(cls, 'prerequisites', None)
        for args in argsets if declare else ():
            for p in declare(args):
                out.setdefault(p['key'], p)
    return list(out.values())


def _missing_prerequisites(prereqs, repo, remote):
    """{key: (prerequisite, why)} for those whose check (a script in the repo and its
    arguments, exiting 0 when the file is there and current) fails on the cluster, or here."""
    out = {}
    for p in prereqs:
        cmd = ' '.join(shlex.quote(a) for a in p['check'])
        if remote:
            lines = _remote(f'cd {repo} && .venv/bin/python {cmd}; echo "exit=$?"').splitlines()
            code, msg = int(lines[-1].split('=', 1)[1]), '\n'.join(lines[:-1]).strip()
        else:
            r = subprocess.run([sys.executable, *p['check']], cwd=repo, capture_output=True, text=True)
            code, msg = r.returncode, (r.stdout + r.stderr).strip()
        if code:
            out[p['key']] = (p, msg.splitlines()[-1] if msg else f'check exited {code}')
    return out


def _sbatch(script, remote, after=None, extra=(), singleton=False):
    """Submit `script`, optionally to start only once the job(s) `after` have succeeded (and,
    with singleton, once no other job of its name is running); returns the job id."""
    after = [after] if isinstance(after, str) else [a for a in (after or []) if a]
    dep = ([f'afterok:{":".join(after)}'] if after else []) + (['singleton'] if singleton else [])
    args = (['sbatch', '--parsable'] + ([f'--dependency={",".join(dep)}'] if dep else [])
            + list(extra) + [script])
    if remote:
        out = _remote(' '.join(shlex.quote(a) for a in args))
    else:
        res = subprocess.run(args, capture_output=True, text=True)
        if res.returncode:
            raise RuntimeError(res.stderr.strip())
        out = res.stdout
    return out.strip().splitlines()[-1].split(';')[0]



def _record_job(sweep, job, remote):
    """Append an array job id to the sweep's jobids file (read by jobs/sweep_status.py)."""
    if remote:
        _remote(f'echo {job} >> {sweep}/jobids')
    else:
        with open(os.path.join(sweep, 'jobids'), 'a') as f:
            f.write(f'{job}\n')


def _cluster_script(args, remote):
    """Run one of the repo's scripts on the cluster (over ssh if remote); its stdout."""
    if remote:
        _, _, sw_sh = _scratch_sh()
        return _remote(f'cd {_cl().repo} && ICL_SWEEPS={sw_sh} .venv/bin/python '
                       + ' '.join(shlex.quote(a) for a in args))
    res = subprocess.run([sys.executable, *args], cwd=REPO_DIR, capture_output=True, text=True,
                         env={**os.environ, 'ICL_SWEEPS': SWEEP_DIR})
    if res.returncode:
        raise RuntimeError(res.stderr.strip().splitlines()[-1] if res.stderr.strip()
                           else f'{args[0]} exited with {res.returncode}')
    return res.stdout


def sweep_status(sweep=None, remote=None, verbose=True, job_ids=None, cluster=None):
    """
    What happened to each array task of a sweep: whether its result was saved, Slurm's
    state, the node and start time, and for the ones that didn't finish, why (from Slurm
    and the task's log). Prints a summary, including failures per node, and returns
    {'sweep', 'n_tot', 'tasks': {index: {...}}, ...}.

    sweep: the folder name send_to_server printed (or name= you gave it), a path, one of the
        sweep's array job ids, or None for the most recent sweep. remote: as in send_to_server (None: decide by whether
        this machine has sbatch). job_ids: the sweep's array job ids, for sweeps submitted
        before they were recorded, if they can't be found automatically (remembered after).
        cluster: where the sweep ran; by default the one recorded with it (for sweeps sent from
        here), else as in send_to_server.
    """
    with _on(cluster or _sweep_cluster(sweep)) as cl:
        return _status(sweep, _is_remote(remote, cl), verbose, job_ids)


def _sweep_cluster(sweep):
    """The cluster a sweep sent from here ran on (its local folder's sweep.json), or None."""
    if not sweep or os.path.isabs(str(sweep)):
        return None
    meta = os.path.join(SWEEP_DIR, str(sweep), 'sweep.json')
    if os.path.exists(meta):
        with open(meta) as f:
            return json.load(f).get('cluster')
    return None


def _status(sweep, remote, verbose, job_ids):
    args = [STATUS, str(sweep) if sweep else ''] + ([f"--job-ids={','.join(map(str, job_ids))}"] if job_ids else [])
    out = _cluster_script(args, remote)
    st = json.loads(out.strip().splitlines()[-1])
    st['tasks'] = {int(i): t for i, t in st['tasks'].items()}
    if verbose:
        _print_status(st)
    return st


def _print_status(st):
    """The summary from jobs/sweep_status.py (this repo's copy), so there's one formatter."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('sweep_status', os.path.join(REPO_DIR, STATUS))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    print(mod.summary(st))


def _ranges(ix):
    """[1, 2, 3, 7] -> '1-3,7' (Slurm's array syntax)"""
    ix, out, start = sorted(ix), [], None
    for a, b in zip(ix, ix[1:] + [None]):
        start = a if start is None else start
        if b != a + 1:
            out.append(f'{start}-{a}' if a != start else f'{a}')
            start = None
    return ','.join(out)


def resubmit_missing(sweep=None, exclude=None, include_errors=False, remote=None, dry_run=False,
                     job_ids=None, per_job=None, max_parallel=None, cluster=None, sbatch=None):
    """
    Resubmit the array tasks of a sweep that didn't save all their results and aren't queued
    or running, as a new array job running the sweep's own job script (same pickles, so the
    results land where the originals' would have). Within a task, combinations that already
    finished are skipped, so only the missing ones run again.

    Tasks that failed for reasons a retry won't fix (a Python error, the time limit, running
    out of memory, missing weights, ...) are listed and left out unless include_errors=True,
    so a bug doesn't burn another round of GPU time. exclude: nodes to keep the reruns off,
    or 'failed' for the nodes where this sweep's tasks failed transiently. job_ids: as in
    sweep_status, for older sweeps whose job ids can't be found automatically.

    per_job: rechunk. With a chunk size different from the sweep's, the combinations that
    never finished (those of tasks that timed out included, since smaller chunks are the fix
    for that) go to a new continuation sweep, <sweep>-r1 (-r2, ...), chunked per_job at a
    time; its name is returned. It is a sweep like any other for sweep_status and
    resubmit_missing, and saves its results to the same place. max_parallel defaults to the
    original sweep's. cluster: as in sweep_status.

    sbatch: #SBATCH options for the reruns over the sweep's, e.g. {'time': '2-00:00:00'}. With a
    new time, tasks that hit the time limit are rerun too (otherwise they're left out, as they'd
    only time out again).
    """
    with _on(cluster or _sweep_cluster(sweep)) as cl:
        return _resubmit(sweep, exclude, include_errors, _is_remote(remote, cl), dry_run, job_ids,
                         per_job, max_parallel, sbatch)


def _resubmit(sweep, exclude, include_errors, remote, dry_run, job_ids, per_job, max_parallel,
              sbatch=None):
    st = _status(sweep, remote, False, job_ids)
    if per_job is not None and per_job != st.get('per_job', 1):
        return _continue_sweep(st, per_job, exclude, include_errors, remote, dry_run,
                               max_parallel or st['max_parallel'] or 8, sbatch)
    for w in st.get('warnings', []):
        print('warning:', w)
    if not st.get('job_ids'):
        print("no Slurm job ids for this sweep, so tasks without a result can't be told apart from "
              "ones still queued or running; give them with job_ids=[...] (see sacct)")
    tasks = st['tasks']
    missing = {i: t for i, t in tasks.items() if not t['done'] and t['cause'] is not None}
    longer = bool(sbatch and sbatch.get('time'))   # a new time limit: timeouts are worth rerunning
    todo = sorted(i for i, t in missing.items()
                  if t['transient'] or include_errors or (longer and t['cause'] == 'time limit'))
    skipped = sorted(set(missing) - set(todo))
    for i in skipped:
        print(f"leaving out {i}: {tasks[i]['cause']} ({(tasks[i]['detail'] or '')[:90]})")
    if any(tasks[i]['cause'] == 'time limit' for i in skipped):
        print("  (timeouts: rerun with more time, sbatch={'time': ...} / --time, or in smaller "
              "chunks, per_job= / --per-job)")
    if any(tasks[i]['cause'] != 'time limit' for i in skipped):
        print('  (fix the cause, then resubmit_missing(..., include_errors=True))')
    if not todo:
        print('nothing to resubmit')
        return None

    if exclude == 'failed':
        exclude = sorted({t['node'] for t in missing.values() if t['transient'] and t['node']})
    spec = _ranges(todo) + (f"%{st['max_parallel']}" if st['max_parallel'] else '')
    extra = [f'--array={spec}'] + ([f'--exclude={",".join(exclude)}'] if exclude else [])
    extra += [f'--{k}={v}' for k, v in (sbatch or {}).items() if v is not None]  # over the script's
    print(f'resubmitting {len(todo)} task(s): {_ranges(todo)}'
          + (f', not on {",".join(exclude)}' if exclude else '')
          + (''.join(f', {k}={v}' for k, v in (sbatch or {}).items()) if sbatch else ''))
    if dry_run:
        return None
    job = _sbatch(os.path.join(st['sweep'], 'job_script.sh'), remote, extra=extra)
    _record_job(st['sweep'], job, remote)
    print(f'Submitted batch job {job}')
    return job


def _continue_sweep(st, per_job, exclude, include_errors, remote, dry_run, max_parallel,
                    sbatch=None):
    """resubmit_missing with a new chunk size: the unfinished combinations of sweep `st` as a
    new sweep, which lists its (task, model) pairs in combos.json and reuses the pickles."""
    tasks = st['tasks']
    failed = {i: t for i, t in tasks.items() if not t['done'] and t['cause'] is not None}
    todo = sorted(i for i, t in failed.items()
                  if t['transient'] or t['cause'] == 'time limit' or include_errors)
    for i in sorted(set(failed) - set(todo)):
        print(f"leaving out {i}: {tasks[i]['cause']} ({(tasks[i]['detail'] or '')[:90]})")
    live = [i for i, t in tasks.items() if not t['done'] and t['cause'] is None]
    if live:
        print(f'left alone, still queued or running: {_ranges(live)}')
    pairs = []
    for i in todo:
        for c in tasks[i]['missing']:
            pairs.append(st['combos'][c] if st['combos'] else [c % st['n_task'], c // st['n_task']])
    pairs.sort(key=lambda p: (p[1], p[0]))              # by model, so chunks share one
    if not pairs:
        print('nothing to resubmit')
        return None
    n_tot = len(pairs)
    n_jobs = -(-n_tot // per_job)

    # where things are on the cluster, and the continuation's name there: <sweep>-r1, -r2, ...
    old = st['sweep']
    base = re.sub(r'-r\d+$', '', old)               # a continuation's continuation counts on
    if remote:
        sc, res_sh, _ = _scratch_sh()
        info = _remote(f'echo {sc}; echo {res_sh}; '
                       f'cd {_cl().repo} && pwd; '
                       f'for k in $(seq 1 99); do [ -e {base}-r$k ] || {{ echo {base}-r$k; break; }}; done'
                       ).splitlines()
        scratch, results, repo, sweep = info[-4:]
    else:
        scratch, results, repo = _BASE, SAVE_DIR.rstrip('/'), REPO_DIR
        sweep = next(f'{base}-r{k}' for k in range(1, 100) if not os.path.exists(f'{base}-r{k}'))
    name = os.path.basename(sweep)
    print(f'{n_tot} unfinished combination(s) from {len(todo)} task(s) of {os.path.basename(old)}: '
          f'resubmitting as {name}, {n_jobs} job(s) of up to {per_job}'
          + (f', not on {",".join(exclude)}' if exclude else ''))
    if dry_run:
        return None

    local = os.path.join(SWEEP_DIR, name)          # written here, as in send_to_server
    os.makedirs(os.path.join(local, 'logs'), exist_ok=True)
    with open(os.path.join(local, 'combos.json'), 'w') as f:
        json.dump(pairs, f)
    with open(os.path.join(local, 'sweep.json'), 'w') as f:
        json.dump({'n_task': st['n_task'], 'n_tot': n_tot, 'per_job': per_job,
                   'continues': os.path.basename(old), 'cluster': _cl().name}, f)
    fill = dict(last=n_jobs - 1, n_tot=n_tot, per_job=per_job, n_task=st['n_task'], sweep_dir=sweep,
                repo=repo, scratch=scratch, results=results, max_parallel=max_parallel,
                sbatch=_cl().directives('sbatch', sbatch), cpu_sbatch=_cl().directives('cpu_sbatch'))
    with open(JOB_TEMPLATE) as f:
        script = f.read().format(**fill)
    with open(os.path.join(local, 'job_script.sh'), 'w') as f:
        f.write(script)

    copy = f'cp {old}/task_*.pkl {old}/model_*.pkl {sweep}/ && echo {name} >> {old}/continued_in'
    if remote:
        _remote(f'mkdir -p {sweep}')
        subprocess.run(['rsync', '-a', local + '/', f'{_cl().host}:{sweep}/'], check=True)
        _remote(copy)
    else:
        subprocess.run(['bash', '-c', copy], check=True)
    if exclude == 'failed':
        exclude = sorted({t['node'] for t in failed.values() if t['transient'] and t['node']})
    extra = [f'--exclude={",".join(exclude)}'] if exclude else []
    job = _sbatch(os.path.join(sweep, 'job_script.sh'), remote, extra=extra)
    _record_job(sweep, job, remote)
    print(f'Submitted batch job {job} ({n_jobs} array tasks); follow it with sweep_status({name!r})')
    return name

def fetch_results(dest=None, cluster=None):
    """Copy a cluster's results into SAVE_DIR here (or `dest`), e.g. for plotting on the
    laptop; cluster='all' for every cluster in clusters.toml. Only new or changed files are
    transferred, and since result files are named by their settings, results from different
    clusters merge without clashing."""
    dest = dest or SAVE_DIR
    os.makedirs(dest, exist_ok=True)
    for name in (CLUSTERS if cluster == 'all' else [cluster]):
        with _on(name) as cl:
            if cl is HERE:
                continue                     # already here
            results = _remote('echo ' + _scratch_sh()[1]).splitlines()[-1]
            print(f'fetching from {cl.name} ({cl.host}:{results})', flush=True)
            subprocess.run(['rsync', '-a', f'{cl.host}:{results}/', dest], check=True)


def get_all_experiments(task_args, model_args, bool_friendly=True):

    ##### Loop over experiment parameters
    #########################################

    exps = []

    all_keys = list(task_args.keys()) + list(model_args.keys())
    params = {k:[] for k in all_keys if k not in ['task', 'model']}
    for this_dset in parse_params(task_args, forbidden_keys=['task']):

        exp_info = {'task':task_args['task'], 'args':this_dset}

        net_idx = 0
        for this_net in parse_params(model_args, forbidden_keys=['model']):

            net_info = {'model':model_args['model'], 'args':this_net}

            exps.append({'task_args':exp_info, 'model_args':net_info})

            for k,v in this_dset.items():
                params[k].append(v)
            for k,v in this_net.items():
                params[k].append(v)

    for k,v in params.items():
        params[k] = _param_array(v)

    return exps, params


def _param_array(col):
    """One parameter's values over a list of runs, as an array (for isw.varying, select, ...).
    Values of different shapes across runs (num_trials [None] in some, [None, None] in
    others; a field some runs don't have) can't be stacked, which numpy>=1.24 refuses
    outright: those get a 1-d object array, one entry per run."""
    try:
        arr = np.array(col)
        if arr.dtype.name == 'object':
            arr = np.array([stringify(v) for v in col])
        return arr
    except ValueError:
        arr = np.empty(len(col), dtype=object)
        for i, v in enumerate(col):
            arr[i] = stringify(v)
        return arr


def stringify(thing):
    """
    because python is doodoo caca  
    """

    whatisit = type(thing)

    # if 'builtin' not in whatisit.__module__:
    #     if '__name__' in dir(thing):
    #         return thing.__name__
    #     else:
    #         return thing.__class__.__name__
    if callable(thing):
        return thing.__name__
    else:
        return thing


def canon(v):
    """
    A JSON-able canonical form of an argument value. A run's save name hashes these
    (super_experiments.arg_digest) and load_experiments matches on them, so two values
    name the same run exactly when they're the same parameter:

      numbers          by value: False, 0, 0.0, -0.0, np.False_, np.int64(0) are all 0
      nan, inf         as tags, so nan is equal to itself
      lists, tuples    alike, and numpy arrays with them
      sets, dicts      tagged, so neither is confused with a list, and with sorted
                       elements and keys (int keys stay distinct from str ones)
      functions, classes   by module and qualified name. Lambdas and functions defined
                       inside other functions are refused: others can share their name
      Build, functools.partial   by what they call, with what
      anything else    by type and repr, if it has its own __eq__. Objects that compare
                       by identity are refused: nothing about them carries over to the
                       next process, so pass them as a Build instead

    Tagged forms are JSON objects ({'set': ...}), which nothing else becomes, so they
    can't collide with a plain value.
    """
    if isinstance(v, np.generic):
        v = v.item()
    if v is None or isinstance(v, str):
        return v
    if isinstance(v, (bool, int)):
        return int(v)
    if isinstance(v, float):
        if math.isnan(v) or math.isinf(v):
            return {'float': repr(v)}
        return int(v) if v.is_integer() else v
    if isinstance(v, np.ndarray):
        v = v.tolist()
    if isinstance(v, (list, tuple)):
        return [canon(x) for x in v]
    if isinstance(v, (set, frozenset)):
        return {'set': sorted((canon(x) for x in v), key=_json)}
    if isinstance(v, dict):
        return {'dict': sorted(([canon(k), canon(x)] for k, x in v.items()), key=_json)}
    if isinstance(v, Build):
        return {'build': canon(v.func), 'args': canon(v.args), 'kwargs': canon(v.kwargs)}
    if isinstance(v, functools.partial):
        return {'partial': canon(v.func), 'args': canon(v.args), 'kwargs': canon(v.keywords)}
    if isinstance(v, type) or (callable(v) and hasattr(v, '__qualname__')):
        name = f'{v.__module__}.{v.__qualname__}'
        if '<lambda>' in name or '<locals>' in name:
            raise ValueError(f"{name} can't be saved under a stable name (any other lambda or "
                             "local function could share it): use a module-level function")
        return {'name': name}
    if type(v).__eq__ is object.__eq__:
        raise TypeError(f"a {type(v).__qualname__} compares by identity, so its runs can't be "
                        f"named or found again: pass it as su.Build(...) instead")
    return {'repr': f'{type(v).__module__}.{type(v).__qualname__}', 'value': repr(v)}


def _json(c):
    return json.dumps(c, sort_keys=True)


def _key(v):
    """A hashable key for comparing values as canon does."""
    return _json(canon(v))


_canon = _key        # what load_experiments matches on: the same as what names the files


def _grid_signatures(param_dict, forbidden):
    """(keys, signatures) for one side (task or model) of a sweep dict.

    Enumerates the sweep grid with parse_params -- so it honors Set/Real/Integer,
    matched tuples, and constraints exactly like get_all_experiments -- and
    returns the SPECIFIED keys plus the set of their (key, canon-value) tuples
    over every combination.  A saved run matches this side iff its args, read on
    those keys, reproduce one of these signatures; keys absent from `param_dict`
    are never looked at, so they are unconstrained."""
    keys = tuple(sorted(k for k in param_dict if k not in forbidden))
    sigs = {tuple((k, _canon(combo[k])) for k in keys)
            for combo in parse_params(param_dict, forbidden_keys=list(forbidden))}
    return keys, sigs


def _run_signature(args, keys):
    """Signature of a saved run's `args` over `keys`, or None if any key is
    absent (so the run can't match -- e.g. it predates a field being queried)."""
    try:
        return tuple((k, _canon(args[k])) for k in keys)
    except KeyError:
        return None


def load_experiments(task_args, model_args, SAVE_DIR=None,
                     reconstitute=False, verbose=True):
    """Load every saved run matching a task/model parameter sweep -- same dict
    interface as get_all_experiments, but robust to missing/renamed folders and
    to PARTIAL specs.

    task_args / model_args carry a 'task'/'model' class plus parameter specs
    (scalars, lists, su.Set/Real/Integer, matched tuples), exactly as passed to
    get_all_experiments and send_to_server.  A saved run is kept iff, on the keys
    PRESENT in the dicts, its stored args reproduce one of the enumerated sweep
    combinations.  Keys omitted from a dict are unconstrained -- so to "load every
    run regardless of posterior_samps", just leave posterior_samps out of
    model_args.

    Unlike the old grid-walk (get_all_experiments + Experiment.load_experiment),
    this never recomputes a folder hash from a live object, so it is immune to the
    two things that orphan runs across cluster sends: numpy/env repr drift and
    dataclass field add/remove.  It keys the search on the class NAMES recorded in
    each arguments_* sidecar, matching both the flat TaskClass/ModelClass layout
    and any older nested-hash folders.

    Returns
    -------
    records : list of dict
        One per matching run: task, model (names), task_args, model_args, folder,
        metrics, and (if reconstitute) task_obj/model_obj.
    prm : dict {name: np.ndarray}
        Every arg name seen, stacked across records (object-dtype stringified,
        like get_all_experiments) for boolean-mask plotting: these = prm['x']==v.
    """
    if SAVE_DIR is None:
        SAVE_DIR = globals()['SAVE_DIR']

    task_cls, model_cls = task_args['task'], model_args['model']
    task_name = task_cls if isinstance(task_cls, str) else task_cls.__name__
    model_name = model_cls if isinstance(model_cls, str) else model_cls.__name__

    tkeys, tsigs = _grid_signatures(task_args, {'task'})
    mkeys, msigs = _grid_signatures(model_args, {'model'})

    # sidecars keyed by class name: the flat TaskClass/ModelClass/ layout, plus
    # older nested TaskClass/<hash>/ModelClass/<hash>/ saves.
    patterns = [os.path.join(SAVE_DIR, task_name, model_name, 'arguments_*.pkl'),
                os.path.join(SAVE_DIR, task_name, '*', model_name, '*',
                             'arguments_*.pkl')]
    sidecars = sorted({p for pat in patterns for p in glob.glob(pat)})

    records = []
    for side in tqdm(sidecars, disable=not verbose):
        try:
            with open(side, 'rb') as f:
                rec = pkl.load(f)
        except Exception:
            continue

        targs, margs = rec.get('task_args', {}), rec.get('model_args', {})
        if _run_signature(targs, tkeys) not in tsigs:
            continue
        if _run_signature(margs, mkeys) not in msigs:
            continue

        # load the sibling metrics file (arguments_X.pkl -> metrics_X.pkl)
        folder = os.path.dirname(side)
        mfile = os.path.join(folder,
            os.path.basename(side).replace('arguments_', 'metrics_', 1))
        try:
            with open(mfile, 'rb') as f:
                metrics = pkl.load(f)
        except Exception:
            continue

        out = {'task': rec.get('task'), 'model': rec.get('model'),
               'task_args': targs, 'model_args': margs,
               'folder': folder, 'metrics': metrics}
        if reconstitute:
            out['task_obj'] = _rebuild(rec.get('task_module'), rec.get('task'), targs)
            out['model_obj'] = _rebuild(rec.get('model_module'), rec.get('model'), margs)
        records.append(out)

    # stack params across records for mask-style filtering downstream
    keys = set()
    for r in records:
        keys |= set(r['task_args']) | set(r['model_args'])
    prm = {}
    for k in keys:
        col = [{**r['task_args'], **r['model_args']}.get(k, None) for r in records]
        prm[k] = _param_array(col)

    if verbose:
        print(f'loaded {len(records)} / {len(sidecars)} runs '
              f'({task_name}/{model_name})')
    return records, prm


def _rebuild(module_name, class_name, args):
    """Reconstitute a Task/Model instance from a sidecar record: import its class
    and call it with the saved (full) args.  Returns None if the class can't be
    found (e.g. it was renamed/moved since the run was saved)."""
    try:
        return getattr(importlib.import_module(module_name), class_name)(**args)
    except Exception:
        return None


def pad_to_dense(M):
    """Appends the minimal required amount of zeroes at the end of each
     array in the jagged array `M`, such that `M` looses its jagedness."""

    shapes = np.array([m.shape for m in M])

    buff = shapes.max(0, keepdims=True) - shapes
    
    Z = []
    for enu, row in enumerate(M):
        
        Z.append(
            np.pad( 
                1.0*row, [(0,s) for s in buff[enu]], mode='constant', constant_values=np.nan 
                )
            )
        
    return np.array(Z)