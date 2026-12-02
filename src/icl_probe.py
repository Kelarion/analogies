"""
Looking inside the model while ChatLM scores a sequence: recording activations now, editing
them later.

A Probe says what to look at (sites, layers, sequence positions). ChatLM attaches it to the
forward pass that scores a trial: the single pass over prompt, reasoning and target that
score() already makes, run on the transformers modules themselves (plain_hf), whether on SDPA
in one pass or in blocks through the KV cache (Inkling 2). Generation is untouched: the
reasoning trace is generated as before and recorded when it is scored. So what is recorded is
the prefill's arithmetic, not the KV-cached steps the model took while generating; for models
that amplify bf16 rounding (Gemma 4) the two can differ noticeably, as the logits already do.

    rec = Recorder(sites=['resid_post'], layers=range(0, 64, 4), where='spans')
    lp, a, ids, top = lm.run_trial(mode, blocks, task_toks, ..., probe=rec)
    r = rec.last                                     # a Recording
    r.get('resid_post', where=('user', 0))           # (n_layers, n_tokens, d_model), float32
    r.get('resid_post', layer=12, where='target')    # (n_tokens, d_model)

In an experiment, give the model a probe; it isn't a field, so save names don't change:

    model = ICLModel(...); model.probe = rec
    sxp.Experiment(task, model).run()
    rec.recordings                                   # one Recording per sample, in order

Sites, at each chosen layer (the model's decoder layers, see decoder_layers):
    'resid_pre'    the layer's input: the residual stream before it
    'resid_post'   the layer's output: the residual stream after it
    'final'        the final hidden states, after the last norm: what score() unembeds (no layer)
    'path'         the output of the layer's submodule `path`, e.g. 'self_attn', 'mlp', as that
                   module returns it (in Gemma, before the post-attention norm)
    'path:in'      that submodule's input, e.g. 'self_attn.o_proj:in': every head's output,
                   concatenated (n_heads * head_dim), before the output projection
Submodule names are the model's own: print(decoder_layers(lm.hf_model)[0]) lists them.

Positions (where=) are positions in the scored sequence: the representation *at* each token.
logp_ctx's rows are the ones *predicting* each token, one earlier (Layout.rows gives those).
    'all'           every position
    'spans'         every token of the blocks' spans and of the target; no prompt text, no
                    reasoning (the default)
    'prompt'        everything before the reasoning: template, prompt text and spans
    'reasoning'     the reasoning trace and what closes it, between the prompt and the target
    'target'        the final completion
    'no_reasoning'  'prompt' and 'target'
    a span key such as ('user', 0); a list of any of these, combined; an array of positions;
    or a function layout -> positions, for anything else (a stride through the reasoning, ...)

Memory: each block's activations are cut to the chosen positions and copied to the CPU inside
the hook, so the GPU holds at most one site's (block x d_model) at a time beyond what scoring
already uses. What grows is CPU memory: len(positions) * d_model * 2 bytes per site and layer,
per trial (Recording.nbytes). Recorder(keep=...) says what to keep across trials.

Editing: a Probe's visit() sees each site's tensor for each block and may return a replacement.
Recorder returns nothing. An intervention is a Probe subclass whose visit returns an edited
tensor; it then changes what score() measures, but not the reasoning, which is generated
before the probe is attached (steering the reasoning would need the hooks during generate).
"""
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial

import numpy as np
import torch


# -- finding the layers -------------------------------------------------------------------

def decoder_layers(hf_model, path=None):
    """The ModuleList of the model's decoder layers: the one named '...layers' with as many
    entries as the text config has layers, wherever the model nests it (Gemma 4 and Inkling 2
    put a text model inside a multimodal one). path: its dotted name, to skip the search."""
    if path is not None:
        return hf_model.get_submodule(path)
    cfg = hf_model.config
    n = (cfg.get_text_config() if hasattr(cfg, 'get_text_config') else cfg).num_hidden_layers
    found, seen = [], set()
    for name, m in hf_model.named_modules():
        if (isinstance(m, torch.nn.ModuleList) and len(m) == n and name.split('.')[-1] == 'layers'
                and id(m) not in seen):
            seen.add(id(m))
            found.append(name)
    if len(found) > 1:
        found = [f for f in found if not any(w in f for w in ('vision', 'audio', 'image'))]
    if len(found) != 1:
        raise ValueError(f"can't tell which ModuleList holds the {n} decoder layers (found "
                         f"{found or 'none'}); pass its name as layer_path=")
    return hf_model.get_submodule(found[0])


def _parse_site(site):
    """(submodule path within the layer, 'in' or 'out') for a site name."""
    if site == 'resid_pre':
        return '', 'in'
    if site == 'resid_post':
        return '', 'out'
    path, _, kind = site.partition(':')
    if kind not in ('', 'in'):
        raise ValueError(f"site {site!r}: only ':in' may follow a submodule path")
    return path, kind or 'out'


# -- where things are -------------------------------------------------------------------

@dataclass
class Layout:
    """
    Where things are in a scored sequence; positions index the sequence score() runs on.
      ids       that sequence (on the CPU)
      spans     [(role, block, start, end)] as build_prompt gives them, plus the target as the
                last block's 'assistant' span (as in run_trial's logp_ctx)
      n_prompt  the prompt's length as built, before any reasoning
      start     where the target starts (after the reasoning, if any)
    """
    ids: torch.Tensor
    spans: list
    n_prompt: int
    start: int

    @property
    def T(self):
        return len(self.ids)

    def keys(self, role=None):
        return [(r, b) for r, b, _, _ in self.spans if role is None or r == role]

    def span(self, key):
        for r, b, s, e in self.spans:
            if (r, b) == tuple(key):
                return s, e
        raise KeyError(f"no span {key!r}; there are {self.keys()}")

    def tokens(self, key):
        """Positions of the span's tokens."""
        return np.arange(*self.span(key))

    def rows(self, key):
        """Positions predicting each of the span's tokens and the one after it, as logp_ctx's
        rows (-1 where nothing predicts: a raw stream's first token)."""
        s, e = self.span(key)
        return np.arange(s - 1, e)

    def _named(self, name):
        T, n0, L = self.T, self.n_prompt, self.start
        if name == 'all':
            return np.arange(T)
        if name == 'spans':
            return np.concatenate([np.arange(s, e) for _, _, s, e in self.spans])
        if name == 'prompt':
            return np.arange(n0)
        if name == 'reasoning':
            return np.arange(n0, L)
        if name == 'target':
            return np.arange(L, T)
        if name == 'no_reasoning':
            return np.concatenate([np.arange(n0), np.arange(L, T)])
        raise ValueError(f"unknown positions {name!r}")

    def positions(self, where):
        """Sorted, unique positions for a where= spec (see the module docstring)."""
        if callable(where):
            pos = where(self)
        elif isinstance(where, str):
            pos = self._named(where)
        elif _is_key(where):
            pos = self.tokens(where)
        elif isinstance(where, (list, set, frozenset, tuple)):
            pos = np.concatenate([self.positions(w) for w in where] or [np.zeros(0, int)])
        else:
            pos = np.asarray(where)
        pos = np.unique(np.asarray(pos, dtype=np.int64))
        if len(pos) and (pos[0] < 0 or pos[-1] >= self.T):
            raise ValueError(f"positions outside the sequence (0..{self.T - 1})")
        return pos


def _is_key(w):
    return (isinstance(w, tuple) and len(w) == 2 and isinstance(w[0], str)
            and isinstance(w[1], (int, np.integer)))


# -- the hooks ------------------------------------------------------------------------------

class _Pass:
    """Bookkeeping for one pass: which positions are wanted, and which block is running."""

    def __init__(self, pos, n):
        self.pos, self.n = pos, n
        self.start, self.blen = 0, None
        self.sel_np, self.sel, self.calls = None, {}, {}

    def block(self, blen):
        """A new block of blen positions starts at self.start."""
        self.blen = blen
        lo, hi = np.searchsorted(self.pos, [self.start, self.start + blen])
        self.sel_np = self.pos[lo:hi] - self.start
        self.sel, self.calls = {}, {}

    def sel_on(self, device):
        if device not in self.sel:
            self.sel[device] = torch.as_tensor(self.sel_np, dtype=torch.long, device=device)
        return self.sel[device]


class Probe:
    """
    What to look at, and the hooks that look. Subclasses say what happens at each site by
    overriding visit (and _begin / _end, around each pass).

    sites       site names (see the module docstring)
    layers      None for every layer; an int or ints (negative counts from the end), or a range
    where       which positions (see the module docstring); fixed for each pass by prepare(),
                which run_trial and answer call with the trial's Layout
    layer_path  the decoder layers' dotted name, if decoder_layers can't find them
    """

    def __init__(self, sites=('resid_post',), layers=None, where='spans', layer_path=None):
        self.sites = [sites] if isinstance(sites, str) else list(sites)
        for s in self.sites:
            if s != 'final':
                _parse_site(s)
        self.layers, self.where, self.layer_path = layers, where, layer_path
        self.layout, self.positions = None, None

    # -- what subclasses override

    def visit(self, key, x, sel):
        """x: the site's tensor for the current block, (1, block, ...), where the model has it;
        sel: indices into the block of the wanted positions (a long tensor on x's device; blocks
        arrive in order, so concatenating each block's x[0, sel] gives the positions in order).
        key: (site, layer), (site, layer, k) for a layer's k-th reuse within a pass (looped
        models), ('final', None). Return None to leave x alone, or a tensor to replace it."""
        return None

    def _begin(self, n, pos):
        pass

    def _end(self, n, pos):
        pass

    # -- set-up

    def prepare(self, layout):
        """Fix the positions for the next pass from the trial's layout."""
        self.layout = layout
        self.positions = layout.positions(self.where)

    def layer_ids(self, n):
        if self.layers is None:
            return list(range(n))
        ls = [self.layers] if isinstance(self.layers, (int, np.integer)) else list(self.layers)
        bad = [l for l in ls if not -n <= l < n]
        if bad:
            raise ValueError(f"layers {bad} out of range for {n} layers")
        return sorted({int(l) % n for l in ls})

    def _positions_for(self, n):
        if self.positions is not None:
            if len(self.positions) and self.positions[-1] >= n:
                raise ValueError(f"positions prepared for a longer sequence than this one ({n})")
            return self.positions
        if isinstance(self.where, str) and self.where == 'all':
            return np.arange(n)
        if not (callable(self.where) or isinstance(self.where, (str, tuple, list, set, frozenset))):
            return np.unique(np.asarray(self.where, dtype=np.int64))
        raise ValueError(f"where={self.where!r} needs the trial's layout: score through run_trial "
                         "or answer, or call prepare() first")

    @contextmanager
    def attached(self, lm, n):
        """The probe's hooks on lm's transformers modules for one scoring pass over n positions
        (one forward, or several in blocks). ChatLM.hidden_states enters this inside plain_hf,
        so the hooks sit on the modules themselves, not on the bridge's wrappers. The prepared
        positions are used once: the next pass needs prepare() again."""
        pos = self._positions_for(n)
        st = _Pass(pos, n)
        layers = decoder_layers(lm.hf_model, self.layer_path)
        top = lm.hf_model.model                     # what hidden_states calls, once per block
        handles = [top.register_forward_pre_hook(partial(self._top_pre, st), with_kwargs=True),
                   top.register_forward_hook(partial(self._top_post, st), with_kwargs=True)]
        try:
            for i in self.layer_ids(len(layers)):
                for site in self.sites:
                    if site == 'final':
                        continue
                    path, kind = _parse_site(site)
                    mod = layers[i].get_submodule(path) if path else layers[i]
                    if kind == 'in':
                        handles.append(mod.register_forward_pre_hook(
                            partial(self._pre, st, (site, i)), with_kwargs=True))
                    else:
                        handles.append(mod.register_forward_hook(
                            partial(self._post, st, (site, i)), with_kwargs=True))
            self._begin(n, pos)
            yield self                       # an error in the pass skips the rest, to finally
            for h in handles:
                h.remove()
            if st.start != n:
                raise RuntimeError(f"the probe saw {st.start} positions pass, expected {n}")
            self._end(n, pos)
        finally:
            for h in handles:                # removing twice is harmless
                h.remove()
            self.layout, self.positions = None, None

    # -- the hooks themselves

    def _top_pre(self, st, module, args, kwargs):
        ids = kwargs.get('input_ids', args[0] if args else None)
        if ids is None:
            raise RuntimeError("the probe places each block by its input_ids; none were given")
        st.block(ids.shape[1])

    def _top_post(self, st, module, args, kwargs, output):
        if 'final' in self.sites:
            new = self._at(st, ('final', None), output.last_hidden_state)
            if new is not None:
                output.last_hidden_state = new
        st.start += st.blen

    def _at(self, st, key, x):
        if not torch.is_tensor(x) or x.dim() < 2 or x.shape[0] != 1 or x.shape[1] != st.blen:
            shape = tuple(x.shape) if torch.is_tensor(x) else type(x).__name__
            raise RuntimeError(f"{key}: expected a (1, {st.blen}, ...) tensor, got {shape}")
        k = st.calls.get(key, 0)
        st.calls[key] = k + 1
        return self.visit(key if k == 0 else (*key, k), x, st.sel_on(x.device))

    def _post(self, st, key, module, args, kwargs, output):
        x = output[0] if isinstance(output, tuple) else output
        new = self._at(st, key, x)
        if new is None:
            return None
        return (new,) + tuple(output[1:]) if isinstance(output, tuple) else new

    def _pre(self, st, key, module, args, kwargs):
        if args:
            new = self._at(st, key, args[0])
            return None if new is None else ((new,) + tuple(args[1:]), kwargs)
        name = next((k for k in ('hidden_states', 'input') if k in kwargs), None)
        if name is None:
            raise RuntimeError(f"{key}: can't find the module's input among {list(kwargs)}")
        new = self._at(st, key, kwargs[name])
        return None if new is None else (args, {**kwargs, name: new})


# -- recording -----------------------------------------------------------------------------

@dataclass
class Recording:
    """
    One pass's activations, on the CPU.
      acts       {(site, layer): (len(positions), ...)}; ('final', None); (site, layer, k)
                 for a layer's k-th reuse in a looped model
      positions  the sequence positions recorded, sorted
      layout     the trial's Layout (None if scored without one)
    """
    acts: dict
    positions: np.ndarray
    layout: Layout = None
    n: int = None

    @property
    def sites(self):
        return sorted({k[0] for k in self.acts})

    def layers(self, site):
        return sorted(k[1] for k in self.acts if k[0] == site and len(k) == 2 and k[1] is not None)

    @property
    def nbytes(self):
        return sum(a.numel() * a.element_size() for a in self.acts.values())

    def index(self, where=None):
        """Rows of the recording for a where= spec (None: all of them), in position order.
        Raises if some of those positions weren't recorded."""
        if where is None:
            return np.arange(len(self.positions))
        if self.layout is None:
            want = np.unique(np.asarray(where, dtype=np.int64))
        else:
            want = self.layout.positions(where)
        rows = np.searchsorted(self.positions, want)
        ok = rows < len(self.positions)
        ok[ok] = self.positions[rows[ok]] == want[ok]
        if not ok.all():
            raise KeyError(f"{(~ok).sum()} of the {len(want)} positions asked for weren't recorded")
        return rows

    def get(self, site, layer=None, where=None, k=0, dtype=torch.float32):
        """Activations at a site: (n_layers, n_positions, ...) over every recorded layer, or
        (n_positions, ...) for one layer (or for 'final'), as dtype (None: as recorded)."""
        rows = torch.as_tensor(self.index(where))
        key = lambda l: (site, l) if k == 0 else (site, l, k)
        cast = (lambda a: a) if dtype is None else (lambda a: a.to(dtype))
        if site == 'final':
            return cast(self.acts[('final', None)][rows])
        if layer is not None:
            return cast(self.acts[key(layer)][rows])
        return cast(torch.stack([self.acts[key(l)][rows] for l in self.layers(site)]))

    def token_ids(self, where=None):
        if self.layout is None:
            raise ValueError("this recording has no layout")
        return self.layout.ids[self.positions[self.index(where)]]

    def __repr__(self):
        return (f"Recording({len(self.positions)} positions; sites {self.sites}; "
                f"{len(self.acts)} tensors; {self.nbytes / 2**20:.1f} MiB)")


class Recorder(Probe):
    """
    A Probe that records. After each pass, the Recording is at .last, and:
      keep='all'      also appended to .recordings (one per trial, in order)
      keep='last'     only .last
      keep=callable   passed to keep(recording) (e.g. to write it to disk) and only kept at .last
    dtype: what to store as (None: the model's dtype, bf16). Converting bf16 to float16 risks
    overflow on models with massive activations; convert to float32 when reading instead.
    """

    def __init__(self, sites=('resid_post',), layers=None, where='spans', dtype=None,
                 keep='all', layer_path=None):
        super().__init__(sites, layers, where, layer_path)
        if not (keep in ('all', 'last') or callable(keep)):
            raise ValueError("keep: 'all', 'last' or a function of the recording")
        self.dtype, self.keep = dtype, keep
        self.recordings, self.last, self._buf = [], None, None

    def visit(self, key, x, sel):
        if len(sel):
            self._buf.setdefault(key, []).append(
                x[0, sel].detach().to('cpu', self.dtype or x.dtype))
        return None

    def _begin(self, n, pos):
        self._buf = {}

    def _end(self, n, pos):
        acts = {k: torch.cat(v) for k, v in self._buf.items()}
        self._buf = None
        for k, a in acts.items():
            if len(a) != len(pos):
                raise RuntimeError(f"{k}: recorded {len(a)} positions, expected {len(pos)}")
        rec = Recording(acts, pos, self.layout, n)
        self.last = rec
        if self.keep == 'all':
            self.recordings.append(rec)
        elif callable(self.keep):
            self.keep(rec)

    def clear(self):
        self.recordings, self.last = [], None

    @property
    def nbytes(self):
        return sum(r.nbytes for r in self.recordings)