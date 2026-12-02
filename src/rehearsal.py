"""
Rehearse a sweep without model weights: everything its jobs do except load the weights and run
the model, so mistakes surface on the laptop in seconds instead of on the cluster in every job.

    rehearse(task_args, tasks, mod_args, models)      # server_utils' dry runs, rehearse=N
    uv run sweeps send <spec> --dry-run --rehearse

Inside `weightless()`, your code runs unchanged; only the libraries under it are stood in for:
  - transformers' from_pretrained builds the model on the meta device (shapes, no data), through
    the same auto-class choice, config and attention checks as a real load: a model your loading
    code can't load (wrong auto-class, unsupported attention) fails here as it would in a job.
    The config and tokenizer are real (small downloads on first use).
  - transformer-lens' boot_transformers runs its architecture check, then hands back
    hf_models.HFBridge (a bridge can't wrap a model without weights).
  - ChatLM.reason closes the thought at once, still parsing the template's thinking markers;
    ChatLM.score returns uniform log-probs of the right shapes, and notes each sequence's length.
  - geometry: stored embeddings and category fits not present here become random stand-ins of
    the right shapes, so the assignment code runs (on meaningless similarities).
Task sampling, token pools, prompts, the chat template and the geometry code all run for real.
It can't catch: memory or time limits, the cluster's files and paths, or anything about the
model's actual outputs. Errors from code that reads the weights directly are reported apart.
"""
import collections
import re
import time
from contextlib import contextmanager, ExitStack

import numpy as np

_LENGTHS = []           # sequence lengths ChatLM.score was asked for, this combination
_STRS = []              # the pool strings of the Categories being built (for stand-in codes)


# -- the stand-ins -------------------------------------------------------------------------------

def _patch(stack, obj, name, new):
    """Set obj.name = new until the ExitStack closes."""
    old = obj.__dict__[name] if name in getattr(obj, '__dict__', {}) else getattr(obj, name)
    setattr(obj, name, new)
    stack.callback(setattr, obj, name, old)


@contextmanager
def weightless():
    """Run experiments without model weights (see the module docstring)."""
    import torch
    import geometry
    import hf_models
    from icl_utils import ChatLM

    with ExitStack() as stack:
        try:
            from transformers import PreTrainedModel, AutoConfig

            def skeleton(cls, name, *args, config=None, **kwargs):
                if config is None:
                    config = AutoConfig.from_pretrained(name)
                kw = {k: kwargs[k] for k in ('attn_implementation', 'dtype') if kwargs.get(k) is not None}
                if 'dtype' not in kw and kwargs.get('torch_dtype') is not None:
                    kw['dtype'] = kwargs['torch_dtype']
                with torch.device('meta'):
                    return cls._from_config(config, **kw).eval()
            _patch(stack, PreTrainedModel, 'from_pretrained', classmethod(skeleton))
        except ImportError:
            pass

        try:
            from transformer_lens.model_bridge import TransformerBridge
            try:
                from transformer_lens.model_bridge.sources._hf_format import \
                    determine_architecture_from_hf_config as tl_architecture
            except ImportError:
                tl_architecture = None

            def boot(name, hf_model=None, tokenizer=None, *args, **kwargs):
                if tl_architecture is not None:
                    tl_architecture(hf_model.config)       # raises as in a job if unsupported
                return hf_models.HFBridge(hf_model, tokenizer)
            _patch(stack, TransformerBridge, 'boot_transformers', staticmethod(boot))
        except ImportError:
            pass

        init = hf_models.HFBridge.__init__

        def bridge_init(self, hf_model, tokenizer):
            init(self, hf_model, tokenizer)
            self.device = torch.device('cpu')              # token ids on the CPU, not 'meta'
        _patch(stack, hf_models.HFBridge, '__init__', bridge_init)

        def reason(self, input_ids, budget, *args, **kwargs):
            close_id, after_close, eot = self.think_tokens  # the template's markers, as in a job
            return torch.cat([input_ids, eot.to(input_ids.device)])

        def score(self, ids, task_toks, equiv=None, keep=None, *args, **kwargs):
            # as ChatLM.score: (lp, top_ids, top_lp), plus the hidden states at `keep` if asked
            T, n = len(ids), len(task_toks)
            _LENGTHS.append(T)
            out = (np.full((T, n), -np.log(n), np.float32),
                   np.full((T, 2), int(task_toks[-1]), np.int64), np.zeros((T, 2), np.float32))
            if keep is None:
                return out
            cfg = getattr(getattr(self, 'hf_model', None), 'config', None)
            cfg = cfg.get_text_config() if hasattr(cfg, 'get_text_config') else cfg
            return out + (torch.zeros((len(keep), getattr(cfg, 'hidden_size', 1))),)
        _patch(stack, ChatLM, 'reason', reason)
        _patch(stack, ChatLM, 'score', score)

        vectors = geometry._vectors

        def stand_in_vectors(embedding, pool, lm, model=None):
            try:
                return vectors(embedding, pool, lm, model)
            except Exception:                              # stored embeddings or weights needed
                cfg = getattr(getattr(lm, 'hf_model', None), 'config', None)
                cfg = cfg.get_text_config() if hasattr(cfg, 'get_text_config') else cfg
                d = getattr(cfg, 'hidden_size', 256)
                rng = np.random.default_rng(0)
                return rng.normal(size=(pool.size, d)).astype(np.float32), np.ones(pool.size, bool)
        _patch(stack, geometry, '_vectors', stand_in_vectors)

        cats_init = geometry.Categories.__init__

        def categories_init(self, geom, strs, usable, model=None):
            _STRS[:] = list(strs)
            cats_init(self, geom, strs, usable, model)
        _patch(stack, geometry.Categories, '__init__', categories_init)

        load = geometry.stored.load

        def stand_in_codes(model, src, embedding):
            try:
                return load(model, src, embedding)
            except Exception:                              # the fit lives on the cluster
                k = int(m.group(1)) if (m := re.search(r'(\d+)$', str(src))) else 50
                rng = np.random.default_rng(0)
                codes = np.zeros((len(_STRS), k), bool)
                codes[np.arange(len(_STRS)), rng.integers(0, k, len(_STRS))] = True
                return np.array(_STRS, object), codes, {'rehearsal': f'random stand-in for {src}'}
        _patch(stack, geometry.stored, 'load', stand_in_codes)

        yield


# -- choosing and running combinations -----------------------------------------------------------

def _key(v):
    return repr(sorted(v, key=repr)) if isinstance(v, (set, frozenset)) else repr(v)


def choose(tasks, models, pairs=None, n=20):
    """Up to n (task, model) index pairs from the sweep: first covering every value of every
    setting the sweep varies, then, with what's left of n, as many pairs of values (two settings
    together) as possible, both greedily; and the (side, field, value)s left uncovered."""
    combos = [tuple(p) for p in pairs] if pairs is not None else \
        [(ti, mi) for mi in range(len(models)) for ti in range(len(tasks))]
    values = collections.defaultdict(set)
    for side, settings in (('task', tasks), ('model', models)):
        for a in settings:
            for k, v in a.items():
                values[(side, k)].add(_key(v))
    varying = {(side, k, v) for (side, k), vs in values.items() if len(vs) > 1 for v in vs}

    def feats(c):
        ti, mi = c
        return frozenset(({('task', k, _key(v)) for k, v in tasks[ti].items()}
                          | {('model', k, _key(v)) for k, v in models[mi].items()}) & varying)

    def pair_feats(c):
        f = sorted(feats(c))
        return {(a, b) for i, a in enumerate(f) for b in f[i + 1:] if a[:2] != b[:2]}

    chosen, covered, covered_pairs = [], set(), set()
    while len(chosen) < n:                       # every value at least once
        best = max(combos, key=lambda c: len(feats(c) - covered), default=None)
        if best is None or (chosen and not feats(best) - covered):
            break
        chosen.append(best); covered |= feats(best); covered_pairs |= pair_feats(best)
    while len(chosen) < n:                       # then pairs of values seen together
        rest = [c for c in combos if c not in chosen]
        best = max(rest, key=lambda c: len(pair_feats(c) - covered_pairs), default=None)
        if best is None or not pair_feats(best) - covered_pairs:
            break
        chosen.append(best); covered_pairs |= pair_feats(best)
    return chosen, varying - covered


def _first_samples(data, k):
    """The task's data with only its first k samples (the per-sample lists), for speed."""
    if 'episodes' in data:
        return dict(data, episodes=data['episodes'][:k] if k is not None else data['episodes'])
    n = len(data.get('blocks', []))
    if not n or k is None or k >= n:
        return data
    return {key: (v[:k] if isinstance(v, (list, tuple, np.ndarray)) and len(v) == n else v)
            for key, v in data.items()}


def rehearse(task_args, tasks, mod_args, models, pairs=None, n=20, samples=2):
    """Run up to n combinations of a sweep without weights (see the module docstring), each on
    its first `samples` samples, and report. Returns how many failed."""
    t0 = time.time()
    chosen, uncovered = choose(tasks, models, pairs, n)
    failures, weights_only, lengths = collections.defaultdict(list), collections.defaultdict(list), []
    budget = 0
    with weightless():
        for i, (ti, mi) in enumerate(chosen):
            del _LENGTHS[:]
            t_args, m_args = tasks[ti], models[mi]
            print(f"  [{i + 1}/{len(chosen)}] {m_args.get('model_name', '')} ...", end=' ', flush=True)
            t1 = time.time()
            try:
                task = task_args['task'](**t_args)
                model = mod_args['model'](**m_args)
                model.fit(**_first_samples(task.sample(), samples))
                if _LENGTHS:
                    lengths.append(max(_LENGTHS))
                    if getattr(model, 'think', False) and getattr(model, 'mode', None) != 'raw':
                        budget = max(budget, getattr(model, 'thinking_budget', 0) or 0)
            except Exception as e:
                msg = f'{type(e).__name__}: {e}'.splitlines()[0][:200]
                (weights_only if 'meta' in msg.lower() else failures)[msg].append((t_args, m_args))
                print(f'failed ({time.time() - t1:.0f}s)', flush=True)
            else:
                print(f'{time.time() - t1:.0f}s', flush=True)
    took = time.time() - t0

    n_bad = sum(len(v) for v in failures.values())
    print(f'  rehearsed {len(chosen)} combination(s) without weights, {samples} sample(s) each '
          f'({took:.0f}s): {len(chosen) - n_bad - sum(len(v) for v in weights_only.values())} ran through')
    for msg, bad in sorted(failures.items(), key=lambda x: -len(x[1])):
        print(f'    {len(bad)} failed: {msg}')
        print(f"      e.g. task {_short(bad[0][0])}\n           model {_short(bad[0][1])}")
    for msg, bad in weights_only.items():
        print(f'    {len(bad)} reached code that needs the real weights (not checkable here): {msg}')
    if uncovered:
        by_field = collections.defaultdict(int)
        for side, k, _ in uncovered:
            by_field[f'{side}.{k}'] += 1
        print('    not covered: ' + ', '.join(f'{c} value(s) of {f}' for f, c in sorted(by_field.items()))
              + ' (raise n to cover more)')
    if lengths:
        line = f'    longest sequence scored: {max(lengths)} tokens'
        if budget:
            line += f', up to ~{max(lengths) + budget} with the full thinking budget'
        print(line)
    return n_bad


def _short(d, width=150):
    text = ', '.join(f'{k}={v!r}' for k, v in d.items())
    return text if len(text) <= width else text[:width] + ' ...'