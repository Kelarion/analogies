from dataclasses import dataclass

import numpy as np

import super_experiments as sxp
import grammars as gram
import automata as auto
import prompts
from episodes import Episode, save_form, data_from_saved


@dataclass(kw_only=True)
class GrammarTask(sxp.Task):
    """Sequences of trials from any Sequential, in blocks of num_trials
    trials, each trial ending in the 0 delimiter. Subclasses change what a
    block is through _block_sizes, _new_block and _trial.

    The prompt the model gets is chosen by the fields below (see prompts.spec_from),
    tailored to the task by prompt_facts, checked against the task when the task is
    made, and passed on to the model as data['prompt']. So a sweep over prompts is a
    sweep over task_args, one field at a time. All off (the default) is no prompt.

    explicitness     0 none, 1 vague, 2 moderate, 3 explicit: what the model is told
                     about where the sequences come from
    describe_format  say what a trial looks like (triplets, N words, varying lengths)
    describe_vocab   say what the words are (from the model's token pool)
    describe_task    "Your job is to complete the next word in the sequence."
    hint             0 none; 1 open each block with the start of its final trial; 2 and,
                     after the first, with how the previous block's words map onto its own
                     ("apple -> banana, cup -> cup"); 3 and with the final trial's answer
                     too, the final block's included, so the model is told the test answer:
                     a ceiling, or a control
    answer_only      "Output ONLY the next word." (left out in 'raw' mode)
    prompt           a spec (see prompts.py), used instead of the fields above when
                     given: e.g. 'one_word', or '' for no prompt

    Which tokens the blocks share. Each block has its own alphabet by default: the grammar's
    tokens become different task symbols in every block. share_toks shares some of them:
      False            nothing shared (each block its own symbols)
      True             everything shared: one alphabet for all blocks
      {'action'}       only tokens of these kinds, a set of some of the automaton's KINDS
      {'action', 'push'}  ('action', 'node' for an FSA; 'top', 'action', 'push', 'node' for a
                       PDA), e.g. the actions shared and the nodes separate per block
    Each setting has one spelling: a set must name some kinds but not all (those are False
    and True). Sets are values, not sweeps, so {'action'} needs no brackets in a sweep dict;
    a sweep over settings is a list, [False, {'action'}, True].
    shuffle_shared: whether the shared tokens are reassigned at random in each block after the
    first (True, as share_toks always did), or keep the same symbol in every block (False), so
    a shared action means the same action everywhere. Reassignment stays within a kind: an
    action's symbol only ever stands for another action. A grammar that isn't an automaton
    has one kind, 'token', so for it only True and False mean anything.
    The task's mapping from grammar tokens to symbols, block by block, is each episode's
    code (code[b, r]: grammar token r's symbol in block b), and each grammar token's kind its
    kinds. The model only maps symbols to its own tokens.

    sample() returns {'episodes': [Episode, ...]}, one per sample (see episodes.py): each
    holds its blocks in grammar tokens, its code, the distribution each token was drawn
    from, what the task drew for each block besides its trials (an automaton's hold-out),
    and its own grammar. sample_data() gives the dict sample() returned before episodes
    (X, Y, B, blocks, ...), which is also what analyses read back from a saved run.

    control: a control without the shared structure. The blocks are drawn as usual, then
    each block's tokens, other than the delimiters, are put in a random order of their own
    (a fresh permutation for every block of every sample). So each block keeps its
    vocabulary, its word counts and its trial lengths, but nothing about order carries over
    between blocks (or holds within one). The shuffle has a random stream of its own, so
    every other draw is as without control: a control run is the shuffle of the run with the
    same seed. Y becomes the true distribution of the shuffled sequence: at each token, the
    block's tokens not used yet, in proportion (so a block's last token is certain, given the
    block's tokens), and the delimiter where it was. The prompt is unchanged, and
    data['automaton'] and data['holdout'] still describe the grammar the blocks were drawn
    from, which analyses that read the structure (e.g. icl_sweeps.fixed_answers) assume.

    The grammar is either given (grammar=..., or a Build of one), or left out and made by
    make_grammar() from the task's own fields, as the subclasses at the end of this file do.
    Either way it is made when the task is, i.e. inside the job. A subclass can give each
    sample a grammar of its own (see _grammar_for): an AutomatonTask that makes its own
    grammar makes a fresh one for every sample, kept in that sample's episode, while the
    task's stays sample 0's. Fields are keyword-only, so subclasses can add required ones."""

    grammar: gram.Sequential = None
    num_trials: list
    samps: int
    share_toks: object = False  # False, True, or a set of kinds: {'action'} (see above)
    shuffle_shared: bool = False # reassign the shared tokens at random in each later block?
    min_tok: int = 2
    max_tok: int = 50
    seed: int = None
    explicitness: int = 0
    describe_format: bool = False
    describe_vocab: bool = False
    describe_task: bool = False
    hint: int = 0
    answer_only: bool = False
    prompt: str = None
    control: bool = False       # shuffle each block's tokens (see above)

    def __post_init__(self):
        # stored as an int however it's given (2, np.int64(2), 'remap'), before .args is
        # recorded, so the same level is always the same run
        self.hint = prompts.level(self.hint, prompts.HINT, 'hint')
        super().__post_init__()                           # records .args, builds any Build
        if self.grammar is None:
            self.grammar = self.make_grammar()
        self.grammar = self._adapt(self.grammar)          # e.g. AutomatonTask's show
        self._shared_kinds()                              # checks share_toks
        spec = self.prompt_spec                           # checks the fields
        prompts.check(spec, self.prompt_facts())

    def _adapt(self, g):
        """Fit a grammar (made or given) to the task's fields before it is used; the
        identity here. AutomatonTask applies its show."""
        return g

    def make_grammar(self, sample=0):
        """The grammar, from the task's fields, when none is given: sample's, for tasks
        that make one per sample (see AutomatonTask). Subclasses that describe their
        grammar by fields override this."""
        raise TypeError(f"{type(self).__name__} needs grammar=...")

    @property
    def prompt_spec(self):
        """The spec of the prompt (see prompts.py): `prompt` if given, else the fields'."""
        if self.prompt is not None:
            return self.prompt
        return prompts.spec_from(self.explicitness, self.describe_format, self.describe_vocab,
                                 self.describe_task, self.hint, self.answer_only)

    # -- which tokens are shared ------------------------------------------------

    def _kind_names(self, g=None):
        """The grammar's kinds, in order: an automaton's KINDS, else the one kind 'token'.
        g: the grammar (the task's, by default)."""
        g = self.grammar if g is None else g
        kinds = getattr(g, 'KINDS', None)
        return tuple(kinds) if kinds and hasattr(g, '_token_of') else ('token',)

    def _kinds(self, g=None):
        """Each grammar token's kind (None for the delimiter, 0). g: the grammar (the
        task's, by default)."""
        g = self.grammar if g is None else g
        nt = len(g.vocab)
        if self._kind_names(g) == ('token',):
            return [None] + ['token'] * (nt - 1)
        out = [None] * nt
        for kind, table in g._token_of.items():
            for t in table.values():
                out[t] = kind
        return out

    def _shared_kinds(self):
        """The kinds share_toks shares, in kind order. Raises unless it is False, True, or a set
        naming some of the grammar's kinds but not all (so each setting has one spelling)."""
        s, order = self.share_toks, self._kind_names()
        if s is False or s is None:
            return ()
        if s is True:
            return order
        if not isinstance(s, (set, frozenset)):
            raise TypeError(f"share_toks is False, True or a set of kinds like {{'action'}}, not {s!r}")
        if set(s) - set(order):
            raise ValueError(f"share_toks={s!r}: the kinds are {set(order)}")
        if not s:
            raise ValueError("share_toks=set() shares nothing: write share_toks=False")
        if set(s) == set(order):
            raise ValueError(f"share_toks={s!r} shares every kind: write share_toks=True")
        return tuple(k for k in order if k in s)

    def _code(self, rng, nblk):
        """(code, V): code[b, r] is the symbol grammar token r becomes in block b (0 stays 0);
        V the number of symbols. Shared tokens come first (1..), the same in every block unless
        shuffle_shared reassigns them within each kind in blocks after the first; then each
        block's own tokens. With nothing shared this is the disjoint layout as before, and with
        everything shared in a grammar of one kind the same draws as before."""
        kinds = self._kinds(); shared = set(self._shared_kinds())
        nt = len(kinds)
        sh = np.array([r for r in range(1, nt) if kinds[r] in shared], int)
        own = np.array([r for r in range(1, nt) if kinds[r] not in shared], int)
        code = np.zeros((nblk, nt), int)
        code[:, sh] = 1 + np.arange(len(sh))
        code[:, own] = 1 + len(sh) + np.arange(len(own)) + len(own) * np.arange(nblk)[:, None]
        if self.shuffle_shared and len(sh):
            groups = [sh[[kinds[r] == k for r in sh]] for k in self._kind_names() if k in shared]
            for b in range(1, nblk):
                for g in groups:
                    code[b, g] = code[0, g][rng.permutation(len(g))]
        return code, 1 + len(sh) + nblk * len(own)

    # -- what the prompt can say about the task --------------------------------

    def prompt_facts(self):
        """What a prompt may assume about the task (the `when` of a prompts.Part sees
        these, and its text can use them as fields). Plain values, so they are saved
        with the data. Subclasses add to them."""
        g = self.grammar
        fixed = isinstance(g, gram.RegularGrammar) and g.length is not None
        return {'structure': 'grammar', 'noun': 'grammar', 'shows': None,
                'trial_len': g.length if fixed else None,      # tokens per trial, if fixed
                'n_blocks': len(self.num_trials), **self._share_facts(),
                'holdout': False, 'listed': False}

    def _share_facts(self):
        """share_toks: every token shared and reassigned per block (what prompts have always
        meant by it); shared_kinds: the kinds shared at all; shuffle_shared: as the field."""
        kinds = self._shared_kinds()
        return {'share_toks': kinds == self._kind_names() and self.shuffle_shared,
                'shared_kinds': kinds, 'shuffle_shared': self.shuffle_shared}

    # -- what a block is ----------------------------------------------------

    def _grammar_for(self, rng, s):
        """The grammar sample s is drawn from: the task's own here. A subclass can give
        each sample its own (see AutomatonTask), through _check_grammar. The task's
        grammar stays as it was made: sample s's lives in its episode."""
        return self.grammar

    def _check_grammar(self, g):
        """g, if its tokens match the task's grammar's, kind for kind, as they must, since
        the prompt, the symbols and V are set up once for every sample."""
        if self._kinds(g) != self._kinds():
            raise ValueError(f"the new grammar has {len(g.vocab)} tokens, the old one "
                             f"{len(self.grammar.vocab)}, or other kinds of token: the samples "
                             "need the same ones (e.g. every action must have some edge)")
        return g

    def _describe(self, g):
        """What a run saves to describe grammar g (see episodes.save_form): nothing here."""
        return None

    def _grammar_info(self, g):
        """What else the task records about grammar g, for the saved form: nothing here."""
        return None

    def _context(self, ctx):
        """What an episode keeps of a block's context (from _new_block): {'holdout': unit,
        'forbid': units}, or None. The plain GrammarTask has none."""
        return None

    def _block_sizes(self):
        if any(n is None for n in self.num_trials):
            raise ValueError("num_trials=None lists transitions: use AutomatonTask")
        return np.asarray(self.num_trials, int)

    def _new_block(self, rng, b, g, state):
        """Called before the first trial of block b, drawn from grammar g; returns its
        context. state: a dict of the sample's own, for what spans its blocks."""
        return None

    def _block_len(self, b, ctx):
        """Number of trials in block b, given its context (from _new_block)."""
        return self.num_trials[b]

    def _trial(self, rng, b, ctx, last, g):
        """One trial of block b from grammar g, as (tokens, probs); last marks its final
        trial."""
        return self._draw(rng, g)

    def _draw(self, rng, g, tries=10_000, **kw):
        """A sentence of g with min_tok <= length <= max_tok, by rejection."""
        for _ in range(tries):
            toks, probs = g.generate(rng=rng, **kw)
            if self.min_tok <= len(toks) <= self.max_tok:
                return toks, probs
        raise RuntimeError(f"no sentence of length {self.min_tok}..{self.max_tok} "
                           f"in {tries} tries")

    # -- sampling -------------------------------------------------------------

    def sample(self):
        """{'episodes': one Episode per sample} (see episodes.py), what ICLModel.fit takes."""
        return {'episodes': self.episodes()}

    def sample_data(self):
        """The samples as the dict sample() returned before episodes: X, Y, B, blocks, V,
        code, kinds, prompt (and automaton, holdout, for the tasks that have them)."""
        return data_from_saved(save_form(self.episodes()))

    def episodes(self):
        """One Episode per sample. Each sample's draws have their own random streams (its
        grammar and code from one, each block from another), so they don't depend on the
        other samples, and every call gives the same episodes."""
        facts, spec = self.prompt_facts(), self.prompt_spec
        prompts.check(spec, facts)
        
        nblk = len(self._block_sizes())

        root = np.random.SeedSequence(self.seed)
        def stream(s, k):                       # k = 0 for the code, b + 1 for block b
            return np.random.default_rng(np.random.SeedSequence(root.entropy, spawn_key=(s, k)))


        prompt = {'spec': spec, 'facts': facts}
        self._listings = {}                                # listings of this call's grammars
        eps = []
        for s in range(self.samps):
            g = self._grammar_for(stream(s, 0), s)
            state = {}                                     # the sample's own, across blocks

            seq = []
            pr = []
            trial_len = []
            block = []                                     # block of each trial
            contexts = []
            for b in range(nblk):
                rng = stream(s, b + 1)
                ctx = self._new_block(rng, b, g, state)
                contexts.append(self._context(ctx))
                n = self._block_len(b, ctx)
                for j in range(n):
                    toks, probs = self._trial(rng, b, ctx, j == n - 1, g)
                    trial_len.append(len(toks) + 1)
                    block.append(b)
                    seq += toks + [0]
                    pr += probs

            X, Y = np.array(seq), np.array(pr)
            trl_blk = np.repeat(block, trial_len)                 # block of each position
            if self.control:                                      # a stream no block uses
                X, Y = self._shuffle_blocks(X, trl_blk, Y.shape[1], stream(s, nblk + 1))

            code, V = self._code(stream(s, 0), nblk)        # grammar token -> symbol, per block

            # split the sequence into trials (each ending in the 0 delimiter), then group
            # the trials by block
            trials = np.split(X, np.where(X == 0)[0] + 1)[:-1]
            blocks = tuple(tuple(t for t, b in zip(trials, block) if b == k) for k in range(nblk))
            eps.append(Episode(task=self, grammar=g, index=s, blocks=blocks, code=code,
                               probs=Y, contexts=tuple(contexts), prompt=prompt,
                               control=self.control))

        if facts['trial_len'] is not None:                 # the prompt may say so
            lens = {len(t) - 1 for ep in eps for blk in ep.blocks for t in blk}
            assert lens == {facts['trial_len']}, f"trial lengths {lens}, expected {facts['trial_len']}"
        return eps

    @staticmethod
    def _shuffle_blocks(X, blk, nt, rng):
        """The control (see control): grammar tokens X, with blk the block of each, put in a
        random order within each block, the delimiters (0) staying put; and Y (len(X), nt),
        the true distribution of that: what is left of the block's tokens, in proportion."""
        X, Y = X.copy(), np.zeros((len(X), nt))
        for b in np.unique(blk):
            idx = np.flatnonzero((blk == b) & (X != 0))
            X[idx] = X[idx][rng.permutation(len(idx))]
            left = np.bincount(X[idx], minlength=nt).astype(float)
            for t in idx:
                Y[t] = left / left.sum()
                left[X[t]] -= 1
        Y[X == 0, 0] = 1
        return X, Y


@dataclass(kw_only=True)
class AutomatonTask(GrammarTask):
    """GrammarTask for an automaton (FSA or PDA). There can be any number of
    blocks, as for GrammarTask, and each is one of these kinds:

    - sampled (num_trials a number): num_trials walks, as in GrammarTask
    - listed (num_trials None): every transition once, in a fresh random
      order each sample (see the automaton's transitions())

    show: which kinds of label the trials show, as a set like share_toks, e.g. {'node'} for
    walks of nodes only; None (the default) leaves the automaton as built, which for the
    graphs the tasks make is everything. Applied to every automaton the task uses, made or
    given, and to each sample's fresh one. Hidden labels still have symbols (data['V'] and
    data['code'] count them), they just never appear.

    With holdout=True, each block holds out one random unit from all its
    trials but the last, which ends with it: for an FSA, Edge(u, v) -- every
    edge u -> v whatever its action -- for a transition drawn uniformly (or
    with holdout_unit="pair" a (node, action) pair); for a PDA, a (state, pop,
    action) group (see sample_holdout). A listed
    block leaves the unit's transitions out of the listing and ends with one
    of them, so it has a trial more than the listing it is left out of, and
    its length can vary between samples. With symmetric=True as well, the
    units that reverse it (see the automaton's reverse()) are held out of
    every trial, the last included, so u -> v is tested having seen neither
    u -> v nor v -> u. With keep_connected (FSA edges only), the hold-out
    never splits a weakly or strongly connected component of the graph (see
    holdout_edges). For an FSA (either unit), the hold-out never takes away the
    last edge of a node or of an action, so every node and action the trials
    show is still somewhere in the block's context, and only the combination is
    new in the test (see FSA.sample_holdout). A sampled block only draws
    hold-outs that some walk can end on with all that held out (see
    can_end_with), redrawing the rest.
    max_redraws: how many draws to try before giving up."""

    holdout: bool = False
    symmetric: bool = False
    holdout_unit: str = "edge"          # FSA only: "edge" or "pair"
    keep_connected: bool = True         # FSA edges only
    max_redraws: int = 1000
    show: object = None                 # None, or a set of some kinds, e.g. {'node'} (see above)

    def prompt_facts(self):
        g = self.grammar
        if not isinstance(g, auto.Automaton):        # _block_sizes says so when sampling
            return super().prompt_facts()
        start, step = len(g._start_kinds), len(g._step_kinds)
        lens = {start + step if n is None                  # a listing: one step each
                else (start + g.length * step if g.length is not None else None)
                for n in self.num_trials}
        pda = isinstance(g, auto.PDA)
        return dict(super().prompt_facts(),
                    structure='pda' if pda else 'fsa', noun='automaton' if pda else 'graph',
                    shows=tuple(g._step_kinds), starts=tuple(g._start_kinds),
                    trial_len=lens.pop() if len(lens) == 1 else None,
                    holdout=self.holdout, listed=any(n is None for n in self.num_trials))

    def _adapt(self, g):
        """The automaton with the task's show applied (to a made or given one alike)."""
        s = self.show
        if s is None:
            return g
        if isinstance(s, str):
            raise TypeError(f"show is a set of kinds, like share_toks: write show={{{s!r}}}")
        if not isinstance(s, (set, frozenset)):
            raise TypeError(f"show is None or a set of kinds, e.g. {{'node'}}, not {s!r}")
        if not isinstance(g, auto.Automaton):
            raise ValueError(f"show is for automata; this grammar is a {type(g).__name__}")
        kinds = set(g.KINDS)
        if set(s) - kinds:
            raise ValueError(f"show={set(s)}: the kinds are {kinds}")
        if not s:
            raise ValueError("show=set() shows nothing")
        if set(s) == kinds:
            raise ValueError(f"show={set(s)} shows every kind, as the automata do unless built "
                             "otherwise: leave show=None")
        g._set_show(s)
        return g

    def _grammar_for(self, rng, s):
        """A fresh automaton for each sample, make_grammar(s), when the task makes its own
        (sample 0's is the one made with the task). For a random graph (RelationTask) every
        sample has its own; a fixed one (CycleTask, GridTask) just comes out the same again.
        A given grammar is kept for every sample."""
        if s == 0 or self.args['grammar'] is not None:
            return self.grammar
        return self._check_grammar(self._adapt(self.make_grammar(s)))

    def _describe(self, g):
        """The automaton as plain data (Automaton.describe), saved once per distinct one."""
        return g.describe()

    def _context(self, ctx):
        return {'holdout': ctx['holdout'], 'forbid': ctx['forbid']}

    def _block_sizes(self):
        g = self.grammar
        if not isinstance(g, auto.Automaton):
            raise TypeError(f"AutomatonTask needs an automaton, not {type(g).__name__}")
        if self.symmetric and not self.holdout:
            raise ValueError("symmetric=True needs holdout=True")
        self._listings = {}
        return np.array([len(self._listing((), g)) if n is None else n for n in self.num_trials])

    def _listing(self, forbid, g):
        """transitions() of automaton g with `forbid` held out, cached. The cache keeps each
        grammar it has listings of, so an id can't be reused while it is there."""
        if not hasattr(self, '_listings'):
            self._listings = {}
        _, cache = self._listings.setdefault(id(g), (g, {}))
        key = frozenset(forbid)
        if key not in cache:
            cache[key] = (g.without(key) if key else g).transitions()
        return cache[key]

    def _test_trial(self, rng, h, forbid, g):
        """One of the transitions of unit h, chosen uniformly, with its probs
        from the full listing: those listed once the rest of `forbid` is held
        out but not once h is too."""
        kept = {tuple(t) for t, _ in self._listing(forbid, g)}
        own = [tuple(t) for t, _ in self._listing(set(forbid) - {h}, g) if tuple(t) not in kept]
        if not own:
            raise ValueError(f"the transitions of {h!r} look like others under show, "
                             "so they can't be held out of a listing")
        full = {tuple(t): p for t, p in self._listing((), g)}
        t = own[rng.integers(len(own))]
        return list(t), full[t]

    def _new_block(self, rng, b, g, state):
        """The block's context: {'holdout': the unit held out (None without holdout),
        'forbid': the units its trials avoid, 'listing': the trials of a listed block, in
        order (None for a sampled one)}."""
        h, forbid = None, set()
        if self.holdout:                                     # what to withhold
            for _ in range(self.max_redraws):
                h = (g.sample_holdout(rng, unit=self.holdout_unit, symmetric=self.symmetric,
                                      keep_connected=self.keep_connected
                                      and self.holdout_unit == "edge")
                     if isinstance(g, auto.FSA) else g.sample_holdout(rng))
                forbid = ({h} | g.reverse(h)) if self.symmetric else {h}
                if self.num_trials[b] is None or g.can_end_with(h, forbid):
                    break                                    # listings need no walk
            else:
                raise ValueError(f"no hold-out in {self.max_redraws} draws could be "
                                 "ended on by a walk that avoids it")
        listing = None
        if self.num_trials[b] is None:                       # a shuffled listing
            trans = self._listing(forbid, g)
            listing = [trans[k] for k in rng.permutation(len(trans))]
            if h is not None:
                listing.append(self._test_trial(rng, h, forbid, g))
        return {'holdout': h, 'forbid': forbid, 'listing': listing}

    def _block_len(self, b, ctx):
        return len(ctx['listing']) if self.num_trials[b] is None else self.num_trials[b]

    def _trial(self, rng, b, ctx, last, g):
        if self.num_trials[b] is None:
            return ctx['listing'].pop(0)
        if self.holdout:
            h, forbid = ctx['holdout'], ctx['forbid']
            return self._draw(rng, g, forbid=forbid, end_with=h if last else None)
        return self._draw(rng, g)


# -- tasks that describe their grammar by fields -------------------------------------------
# Each field is an ordinary task argument: it can be swept (a list), linked to other fields
# (tuples, matched 1-1), and matched on its own when loading. The grammar is made inside the
# job, afresh for each sample (see AutomatonTask._grammar_for). For random graphs, graph_seed
# fixes which graphs: the same graph_seed gives the same graph for each sample in every job
# (across prompt conditions, models and reruns), None fresh ones.

@dataclass(kw_only=True)
class RelationTask(AutomatonTask):
    """AutomatonTask on an FSA over a random relation (automata.random_relation)."""
    k: int                       # nodes
    d: int = 2                   # relations
    edges: int = 1               # edges per relation
    degree: float = None
    commutes: float = 0.0
    inverse: bool = False
    total: bool = False
    connected: str = 'weak'
    backtrack: bool = False
    length: int = None           # steps per walk; sampled blocks with holdout need this
    mean_length: float = None    # ... or this (see automata.FSA)
    graph_seed: int = 0

    def make_grammar(self, sample=0):
        """The FSA on sample's own random graph, seeded by (graph_seed, sample): so a
        graph_seed gives the same graph for each sample in every job, and different
        graph_seeds share none. graph_seed=None: a fresh graph each time."""
        seed = self.graph_seed
        if seed is not None:
            seed = int(np.random.SeedSequence([seed, sample]).generate_state(1)[0])
        G = auto.spatial_relation(self.k, d=self.d, degree=self.degree,
                                 commutes=self.commutes, inverse=self.inverse, 
                                 total=self.total, seed=seed,
                                 n_edge=self.edges,
                                 connectedness=self.connected,
                                 )

        return auto.FSA(G, backtrack=self.backtrack, length=self.length,
                        mean_length=self.mean_length)


@dataclass(kw_only=True)
class CycleTask(AutomatonTask):
    """AutomatonTask on an FSA walking a directed k-cycle (automata.cycle)."""
    k: int
    length: int = 1

    def make_grammar(self, sample=0):
        return auto.FSA(auto.cycle(self.k), length=self.length)


@dataclass(kw_only=True)
class GridTask(AutomatonTask):
    """AutomatonTask on an FSA moving around an n x m grid (automata.grid)."""
    n: int
    m: int = None
    torus: bool = False
    slip: float = 0.0
    length: int = 1

    def make_grammar(self, sample=0):
        return auto.FSA(auto.grid(self.n, self.m, torus=self.torus, slip=self.slip),
                        length=self.length)

@dataclass(kw_only=True)
class ExhaustiveRelationTask(AutomatonTask):
    """AutomatonTask over an exhaustive list of small relation graphs
    (automata.holdout_graph): k nodes, d relations, each a function without self-loops on
    `edges` of the nodes, exclusive (no two relations join the same x -> y, as
    RelationTask's graphs) unless exclusive=False, connected as RelationTask's
    `connected`. Every block of a sample uses the same graph and holds out one of its
    well-defined edges: the trials avoid it and the last ends with it, as with
    holdout=True. Which edge varies from block to block, so the answer isn't always the
    word in the same role.

    Well defined: the answer v is the only node that completes the rest of the graph,
    with the query (u, a), into a graph isomorphic to the whole, so knowing the graph only
    up to relabelling (as from the other blocks) is enough to answer; and v and the
    action are in the block's context. strict: so is the source u (otherwise it may
    appear only in the query). Only graphs with well-defined hold-outs with at least
    min_answers different answers are used, and with all_edges only graphs where every
    edge is one, with all_nodes only those where every node answers one (see
    holdout_graph). `index` picks one of those graphs, so its meaning depends on all of
    these settings; index=None gives sample s graph s (wrapping), so samps=self.n_graphs
    covers them all.

    The blocks go through the graph's answers in a random order, the same order
    repeated, so consecutive blocks have different answers (given two or more); each
    block holds out a random well-defined edge into its answer. With num_trials None a
    block lists every other transition once, then the test.

    The saved data['holdout'][i] (see sample_data) records sample i's graph (index, n_graphs, count: its labelled
    graphs), its answers and hold-outs, and each block's held-out edge as (u, v, a), in
    the automaton's labels (data['automaton'][i] is the whole graph). show must show the
    actions when there are several relations: the hold-outs are judged with them.
    Runs made before this version held out one training set's edge in every block, and
    recorded `target`; they don't record strict, so a query on strict leaves them out.
    """
    k: int = 4
    d: int = 1
    edges: int = 4
    index: int = None
    exclusive: bool = True
    connected: str = None
    strict: bool = False
    all_edges: bool = False
    all_nodes: bool = False
    min_answers: int = 2
    backtrack: bool = False
    length: int = 1
    mean_length: float = None

    def __post_init__(self):
        self.holdout, self.symmetric, self.holdout_unit = True, False, "edge"
        if self.grammar is not None:
            raise ValueError("ExhaustiveRelationTask makes its own graphs: leave grammar=None")
        if self.d > 1 and self.show is not None and 'action' not in self.show:
            raise ValueError("with several relations, show must include 'action': the "
                             "hold-outs are judged with the actions visible")
        super().__post_init__()

    def _graph(self, index):
        return auto.holdout_graph(self.k, self.d, self.edges, index, strict=self.strict,
                                  all_edges=self.all_edges, all_nodes=self.all_nodes,
                                  min_answers=self.min_answers, exclusive=self.exclusive,
                                  connected=self.connected)

    @property
    def n_graphs(self):
        """How many graphs these settings allow (what index ranges over)."""
        return self._graph(0).graph['n']

    def make_grammar(self, sample=0):
        index = self.index if self.index is not None else sample % self.n_graphs
        return auto.FSA(self._graph(index), backtrack=self.backtrack, length=self.length,
                        mean_length=self.mean_length)

    def _new_block(self, rng, b, g, state):
        hs, answers = g.graph.graph['holdouts'], g.graph.graph['answers']
        if b == 0:                                           # this sample's order of answers
            state['order'] = [answers[j] for j in rng.permutation(len(answers))]
        order = state['order']
        v = order[b % len(order)]
        into = [h for h in hs if h.v == v]
        h = into[rng.integers(len(into))]
        forbid = {h}
        listing = None
        if self.num_trials[b] is None:                       # every other transition, then h
            trans = self._listing(forbid, g)
            listing = [trans[j] for j in rng.permutation(len(trans))]
            listing.append(self._test_trial(rng, h, forbid, g))
        elif not g.can_end_with(h, forbid):
            raise ValueError(f"no walk avoiding {h} can end with it (length={self.length})")
        return {'holdout': h, 'forbid': forbid, 'listing': listing}

    def _grammar_info(self, g):
        """The graph's place among the task's graphs and its hold-outs, which a run saves
        (with each block's held-out edge, from the episodes) as data['holdout']."""
        a = g.graph.graph
        return {'index': a['index'], 'n_graphs': a['n'], 'count': a['count'],
                'answers': a['answers'],
                'holdouts': [(h.u, h.v, h.action) for h in a['holdouts']]}