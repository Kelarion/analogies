"""
Episodes: one input to the model each, as a task's sample() makes them.

An episode is a sequence of blocks, and each block a sequence of trials ending in the 0
delimiter. Its labels pass through three levels on the way to the model:

    grammar tokens  the grammar's own vocabulary ids (grammar.vocab; 0 is the delimiter): what
                    the grammar generates, what its transitions and hold-outs speak in
    symbols         what each block calls them: code[b, r] is grammar token r's symbol in
                    block b, so blocks with their own alphabets show the same structure in
                    different symbols
    words           the model's token ids for the symbols, task_toks[s], chosen by the model
                    (ICLModel binds them); None until then

An Episode stores the grammar tokens and the code, and derives the symbols, so each kind of
change touches one thing: the structure (with_trial, with_block), the labelling (with_code), the words
(with_words). Each returns a new Episode, recording what it changed in .edits.

What sampling drew is stored and the rest derived: X, B, V and the symbols' Y are the
grammar tokens, the code and `probs` put together, so a later change to the sampler can't
change them. The saved form (save_form) is plain data, readable without this code's
classes; data_from_saved turns it back into the dict sample() used to return, which the
analyses read (data_of picks whichever a run has).
"""
from dataclasses import dataclass, field, replace

import numpy as np

import automata as auto


@dataclass(frozen=True, eq=False)
class Episode:
    """
    task      the task that made it: settings, samplers, kinds
    grammar   the grammar its blocks were drawn from (its own, for tasks with one per sample)
    index     which sample of the task's it is
    blocks    blocks[b][j]: trial j of block b, in grammar tokens, ending in 0
    code      code[b, r]: grammar token r's symbol in block b
    probs     (n_positions, n_grammar_tokens): the distribution each token was drawn from,
              over grammar tokens; None once an edit has made it unknown
    contexts  per block, what the task drew for it besides its trials, or None: for an
              automaton {'holdout': the unit held out (None without holdout), 'forbid': the
              units its trials avoid}, in the automaton's own labels (graph nodes and
              actions, as its transitions and describe() have them), not grammar tokens
    prompt    the task's {'spec', 'facts'}, the same for every episode of a run
    control   whether each block's tokens were shuffled (see GrammarTask's control): its
              grammar tokens then don't follow the grammar
    task_toks symbol -> token id, once the model has chosen the words
    edits     what was changed since sampling, oldest first
    """
    task: object = field(repr=False)
    grammar: object = field(repr=False)
    index: int
    blocks: tuple
    code: np.ndarray = field(repr=False)
    probs: np.ndarray = field(repr=False)
    contexts: tuple = field(repr=False)
    prompt: dict = field(repr=False)
    control: bool = False
    task_toks: np.ndarray = field(default=None, repr=False)
    edits: tuple = ()

    # -- sizes and kinds

    @property
    def n_blocks(self):
        return len(self.blocks)

    @property
    def nt(self):
        """How many grammar tokens, the delimiter included."""
        return self.code.shape[1]

    @property
    def V(self):
        """How many symbols, the delimiter included (every block's code is within them)."""
        return int(self.code.max()) + 1

    @property
    def kinds(self):
        """Each grammar token's kind (None for the delimiter)."""
        return self.task._kinds(self.grammar)

    # -- the three levels

    def symbols(self, b=None):
        """Block b's trials in symbols (a list of arrays); every block's, b=None."""
        if b is None:
            return [self.symbols(k) for k in range(self.n_blocks)]
        return [self.code[b][t] for t in self.blocks[b]]

    def words(self, b=None):
        """Block b's trials as the model's token ids; every block's, b=None."""
        if self.task_toks is None:
            raise ValueError("no words yet: the model chooses them (ICLModel binds them)")
        if b is None:
            return [self.words(k) for k in range(self.n_blocks)]
        return [self.task_toks[s] for s in self.symbols(b)]

    @property
    def X(self):
        """The whole sequence in symbols, as data['X'][i] was."""
        return np.concatenate([s for blk in self.symbols() for s in blk])

    @property
    def B(self):
        """The block of each position, as data['B'][i] was."""
        lens = [len(t) for blk in self.blocks for t in blk]
        which = [b for b, blk in enumerate(self.blocks) for _ in blk]
        return np.repeat(which, lens)

    @property
    def Y(self):
        """The distribution each token was drawn from, over symbols: (n_positions, V), as
        data['Y'][i] was."""
        if self.probs is None:
            raise ValueError(f"the episode has been edited ({self.edits[-1]}), so the "
                             "distribution its tokens were drawn from isn't known")
        Y = np.zeros((len(self.probs), self.V))
        Y[np.arange(len(self.probs))[:, None], self.code[self.B]] = self.probs
        return Y

    # -- edits

    def _edited(self, what, **changes):
        return replace(self, edits=self.edits + (what,), **changes)

    def with_trial(self, b, j, toks):
        """Trial j of block b replaced by `toks` (grammar tokens; the delimiter is added if
        missing). probs becomes unknown: the task's sampler didn't draw this trial."""
        toks = np.asarray(toks, dtype=self.blocks[b][j].dtype)
        if not len(toks) or toks[-1] != 0:
            toks = np.append(toks, 0)
        if (toks[:-1] == 0).any():
            raise ValueError("a trial has one delimiter, at its end")
        b, j = range(self.n_blocks)[b], range(len(self.blocks[b]))[j]
        blk = list(self.blocks[b])
        old, blk[j] = blk[j], toks
        blocks = self.blocks[:b] + (tuple(blk),) + self.blocks[b + 1:]
        return self._edited(('trial', b, j, tuple(int(t) for t in old), tuple(int(t) for t in toks)),
                            blocks=blocks, probs=None)

    def with_block(self, b, trials, context=None, probs=None, note=None):
        """Block b's trials all replaced by `trials` (grammar tokens; a delimiter is added
        to each missing one), its context by `context` (kept if None). probs: one row per
        position of the new block, the distributions its tokens were drawn from (as the
        task's sampler gives them), which keeps the episode's probs known; None makes them
        unknown, as with_trial does. The edit is recorded with `note`."""
        b = range(self.n_blocks)[b]
        dt = self.blocks[b][0].dtype
        new = []
        for t in trials:
            t = np.asarray(t, dtype=dt)
            if not len(t) or t[-1] != 0:
                t = np.append(t, 0)
            if (t[:-1] == 0).any():
                raise ValueError("a trial has one delimiter, at its end")
            new.append(t)
        blocks = self.blocks[:b] + (tuple(new),) + self.blocks[b + 1:]
        contexts = self.contexts
        if context is not None:
            contexts = self.contexts[:b] + (context,) + self.contexts[b + 1:]
        P = None
        if probs is not None and self.probs is not None:
            probs = np.asarray(probs)
            if len(probs) != sum(len(t) for t in new):
                raise ValueError(f"{len(probs)} rows of probs for {sum(len(t) for t in new)} positions")
            start = sum(len(t) for blk in self.blocks[:b] for t in blk)
            end = start + sum(len(t) for t in self.blocks[b])
            P = np.concatenate([self.probs[:start], probs, self.probs[end:]])
        return self._edited(('block', b, note), blocks=blocks, contexts=contexts, probs=P)

    def with_code(self, b, perm):
        """Block b relabelled: grammar token r takes the symbol grammar token perm[r] had,
        perm a permutation of 1..nt-1 (a dict, or an array indexed by grammar token with
        perm[0] = 0). Structure and probs are untouched."""
        b = range(self.n_blocks)[b]
        p = np.arange(self.nt)
        if isinstance(perm, dict):
            for r, q in perm.items():
                p[r] = q
        else:
            p = np.asarray(perm)
        if p[0] != 0 or sorted(p.tolist()) != list(range(self.nt)):
            raise ValueError("perm must permute the grammar tokens 1..nt-1 and keep 0")
        code = self.code.copy()
        code[b] = self.code[b][p]
        return self._edited(('code', b, tuple(int(q) for q in p)), code=code)

    def with_words(self, task_toks, note=None):
        """The words: task_toks[s] the token id of symbol s. A first binding (by the model)
        isn't an edit; a change of words afterwards is, recorded with `note`."""
        task_toks = np.asarray(task_toks)
        if self.task_toks is None:
            return replace(self, task_toks=task_toks)
        return self._edited(('words', note), task_toks=task_toks)

    # -- saving

    def record(self, grammar_index=None):
        """Plain data: what was drawn, and what was chosen and changed since."""
        return {'index': self.index,
                'blocks': [list(blk) for blk in self.blocks],
                'code': self.code, 'probs': self.probs,
                'contexts': [_plain_context(c) for c in self.contexts],
                'grammar': grammar_index, 'control': self.control,
                'task_toks': self.task_toks, 'edits': list(self.edits)}


# -- the saved form ---------------------------------------------------------------------

def save_form(episodes):
    """What a run saves of its episodes, as plain data:
        episodes  one record each (Episode.record), naming its grammar by position in
        grammars  one entry per distinct grammar: {'description' (the automaton's describe(),
                  or None), 'info' (what the task records about it, or None)}
        run       what every episode shares: kinds, V, prompt, and the task's class name"""
    grammars, where, records = [], {}, []
    for ep in episodes:
        k = id(ep.grammar)
        if k not in where:
            where[k] = len(grammars)
            grammars.append({'description': ep.task._describe(ep.grammar),
                             'info': ep.task._grammar_info(ep.grammar)})
        records.append(ep.record(where[k]))
    first = episodes[0] if episodes else None
    run = {} if first is None else {'kinds': first.kinds, 'V': first.V, 'prompt': first.prompt,
                                    'task': type(first.task).__name__}
    return {'episodes': records, 'grammars': grammars, 'run': run}


def data_from_saved(saved):
    """The dict sample() used to return (X, Y, B, blocks, V, code, kinds, prompt; automaton
    and holdout for the tasks that had them), from a saved form. An edited episode's Y is
    None, its distribution being unknown."""
    recs, grammars, run = saved['episodes'], saved['grammars'], saved['run']
    eps = [_Plain(r) for r in recs]
    data = {'X': [e.X for e in eps], 'B': [e.B for e in eps],
            'Y': [None if e.probs is None else e.Y for e in eps],      # None: edited
            'blocks': [e.symbols() for e in eps], 'V': run['V'], 'code': [r['code'] for r in recs],
            'kinds': run['kinds'], 'prompt': run['prompt']}
    descs = [grammars[r['grammar']]['description'] for r in recs]
    if any(d is not None for d in descs):
        data['automaton'] = descs
    infos = [grammars[r['grammar']]['info'] for r in recs]
    if any(i is not None for i in infos):
        data['holdout'] = [dict(info, edges=[c['holdout'] for c in r['contexts']])
                           for info, r in zip(infos, recs)]
    return data


def data_of(metrics):
    """A run's data in the form sample() used to return: saved as such by runs made before
    episodes, rebuilt from the saved episodes by runs made since."""
    if 'data' in metrics:
        return metrics['data']
    return data_from_saved(metrics)


class _Plain:
    """An episode record with Episode's derived views (X, B, Y, symbols), no task needed."""

    def __init__(self, rec):
        self.blocks, self.code, self.probs = rec['blocks'], rec['code'], rec['probs']
        self.n_blocks, self.edits = len(self.blocks), rec['edits']

    V = property(lambda self: int(self.code.max()) + 1)
    symbols, X, B, Y = Episode.symbols, Episode.X, Episode.B, Episode.Y


def _plain_unit(u):
    if isinstance(u, auto.Edge):
        return (u.u, u.v, u.action)
    return tuple(u) if isinstance(u, (tuple, list)) else u


def _plain_context(c):
    """A block's context as plain data: {'holdout': unit, 'forbid': [units]}, an Edge
    written (u, v, action) as data['holdout'] always had it; None stays None."""
    if c is None:
        return None
    return {'holdout': None if c.get('holdout') is None else _plain_unit(c['holdout']),
            'forbid': sorted((_plain_unit(f) for f in c.get('forbid', ())), key=repr)}