"""
Symmetries of small relation graphs, and counterfactual pairs of blocks built on them.

A graph is a networkx MultiDiGraph with an `action` on each edge, as automata.holdout_graph
returns, or any collection of (u, v, a) edges (see relation_graph): nodes 0..k-1,
relations 0..d-1. A relabelling (p, q) sends node x to p[x] and relation a to q[a].
Everything is brute force over the k! d! relabellings, cached per graph, so it is meant
for the small graphs of ExhaustiveRelationTask (k <= 5 or so).

Symmetry tools
    isomorphisms(G, H)          every relabelling taking G onto H
    is_isomorphic(G, H)
    automorphisms(G)            the relabellings taking G onto itself
    orbit(G, v)                 the nodes a symmetry of G can move v to
    canonical_form(G)           the same for isomorphic graphs
    well_defined_holdouts(G)    the hold-outs automata.holdout_graph allows

Counterfactual pairs
    counterfactual_pairs(G, kind)   pairs of blocks of G with the same answer word, and the
                                    answer each hypothesis predicts when activity is patched
                                    from one into the other

Counterfactual episodes (the same pairs, on an episodes.Episode the model can be run on)
    edit_block(ep, b, holdout, order, binding)   block b with another hold-out, context
                                                 order, or node symbols
    block_edits(ep, b, kind)    every swap / reorder / relabel of block b, as edit_block's args
    counterfactual(ep, kind, blocks)   an EpisodePair: ep, and ep with some blocks edited
    counterfactuals(ep, kind, b)       every EpisodePair of a kind on block b alone

    ep = task.episodes()[0]                                  # e.g. an ExhaustiveRelationTask
    pair = gp.counterfactual(ep, 'reorder', blocks=-1)       # or [0, 2], or 'all'
    pair = gp.counterfactual(ep, {0: 'relabel', -1: 'swap'})
    pair.base, pair.source, pair.edits, pair.predictions

For example, every pair on one graph where only the structural binding predicts a change:

    import automata as auto, graph_pairs as gp
    G = auto.holdout_graph(4, 2, 2, 0, all_edges=True)
    for pair in gp.counterfactual_pairs(G, 'swap', orders='independent',
                                        separate=('structural',)):
        print(pair)
"""
import itertools
import math
import random
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

NODE_WORDS = 'abcdefghij'        # the word each node gets in a pair's base sequence
RELATION_WORDS = 'xyzw'


# -- graphs ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Graph:
    """A relation graph: edges (u, v, a), nodes 0..k-1, relations 0..d-1."""
    edges: frozenset
    k: int
    d: int

    def __str__(self):
        return ', '.join(_edge_str(e, NODE_WORDS, self.d > 1) for e in sorted(self.edges))


def relation_graph(G, k=None, d=None):
    """G as a Graph: from a Graph, a MultiDiGraph with an `action` on each edge, or edges
    (u, v, a). k and d default to the MultiDiGraph's node count, or one more than the
    largest node and relation on an edge."""
    if isinstance(G, Graph):
        return G
    if hasattr(G, 'edges') and callable(G.edges):                   # networkx
        edges = frozenset((int(u), int(v), int(a)) for u, v, a in G.edges(data='action'))
        k = G.number_of_nodes() if k is None else k
    else:
        edges = frozenset((int(u), int(v), int(a)) for u, v, a in G)
    k = max(max(u, v) for u, v, _ in edges) + 1 if k is None else k
    d = max(a for *_, a in edges) + 1 if d is None else d
    return Graph(edges, k, d)


@lru_cache(maxsize=None)
def _relabellings(k, d, relations):
    qs = list(itertools.permutations(range(d))) if relations else [tuple(range(d))]
    return [(p, q) for p in itertools.permutations(range(k)) for q in qs]


def _apply(edges, p, q):
    return frozenset((p[u], p[v], q[a]) for u, v, a in edges)


def isomorphisms(G, H, nodes=None, relations=True):
    """
    Every relabelling (p, q) taking G onto H, as a generator. nodes: {x: y} the images
    some nodes must have. relations: whether the relations may be permuted (True), or
    must keep their labels (False).
    """
    g, h = relation_graph(G), relation_graph(H)
    if (g.k, g.d, len(g.edges)) != (h.k, h.d, len(h.edges)):
        return
    nodes = dict(nodes or {})
    for p, q in _relabellings(g.k, g.d, bool(relations)):
        if all(p[x] == y for x, y in nodes.items()) and _apply(g.edges, p, q) == h.edges:
            yield p, q


def is_isomorphic(G, H, nodes=None, relations=True):
    """Whether some relabelling takes G onto H (see isomorphisms)."""
    return next(isomorphisms(G, H, nodes, relations), None) is not None


@lru_cache(maxsize=None)
def _automorphisms(g, relations):
    return tuple(isomorphisms(g, g, relations=relations))


def automorphisms(G, fix_nodes=(), fix_relations=(), relations=True):
    """
    The symmetries of G: the relabellings (p, q) taking G onto itself, the identity
    among them. fix_nodes, fix_relations: keep only those fixing these. relations:
    whether a symmetry may permute the relations.
    """
    return [(p, q) for p, q in _automorphisms(relation_graph(G), bool(relations))
            if all(p[x] == x for x in fix_nodes) and all(q[a] == a for a in fix_relations)]


def orbit(G, v, fix_nodes=(), fix_relations=(), relations=True):
    """The nodes the symmetries of G (fixing fix_nodes, fix_relations) send v to: {v}
    when no symmetry moves it."""
    return frozenset(p[v] for p, _ in automorphisms(G, fix_nodes, fix_relations, relations))


@lru_cache(maxsize=None)
def _canonical(g, relations):
    return min(tuple(sorted(_apply(g.edges, p, q))) for p, q in _relabellings(g.k, g.d, relations))


def canonical_form(G, relations=True):
    """The smallest relabelling of G's edges: equal for two graphs exactly when they're
    isomorphic (with the same k and d)."""
    return _canonical(relation_graph(G), bool(relations))


def well_defined_holdouts(G, strict=False, relations=True):
    """
    G's well-defined hold-outs, as (u, v, a), in automata.holdout_graph's order: v is
    the only node w for which the rest of G plus u -a-> w is isomorphic to G, and v and
    the relation a are on some other edge (with strict, so is u).
    """
    g = relation_graph(G)
    key = canonical_form(g, relations)
    out = []
    for u, v, a in sorted(g.edges, key=lambda e: (e[2], e[0], e[1])):
        rest = g.edges - {(u, v, a)}
        shown = {x for e in rest for x in e[:2]}
        if v not in shown or a not in {e[2] for e in rest} or (strict and u not in shown):
            continue
        fits = [w for w in range(g.k) if w != u
                and canonical_form(Graph(rest | {(u, w, a)}, g.k, g.d), relations) == key]
        if fits == [v]:
            out.append((u, v, a))
    return out


# -- sequences ------------------------------------------------------------------------

def _edge_str(e, words, show_relations, query=False):
    u, v, a = e
    s = words[u] + (RELATION_WORDS[a] if show_relations else '')
    return s if query else s + words[v]


@dataclass(frozen=True)
class Sequence:
    """
    One block of a graph: its context edges in the order shown, then the query, the
    held-out edge's start (and relation), whose answer is its end. binding[x] is the
    word for node x; relation a is shown as RELATION_WORDS[a] (with show_relations).
    relations: whether the graph's symmetries may permute relations (as the hypotheses
    use them).
    """
    graph: Graph
    holdout: tuple
    order: tuple
    binding: tuple
    show_relations: bool = True
    relations: bool = True

    @property
    def answer(self):
        return self.binding[self.holdout[1]]

    def role(self, word):
        """The node bound to `word`."""
        return self.binding.index(word)

    def _edge_tokens(self, e):
        u, v, a = e
        b = self.binding
        return (b[u], RELATION_WORDS[a], b[v]) if self.show_relations else (b[u], b[v])

    @property
    def tokens(self):
        """Every word shown, in order: the context's edges, then the query (not the
        answer)."""
        return tuple(t for e in self.order for t in self._edge_tokens(e)) + \
            self._edge_tokens(self.holdout)[:-1]

    def __str__(self):
        ctx = ', '.join(_edge_str(e, self.binding, self.show_relations) for e in self.order)
        q = _edge_str(self.holdout, self.binding, self.show_relations, query=True)
        return f'{ctx}, {q} → {self.answer}'


# -- hypotheses: the answer base gives after activity is patched in from source ---------

def structural(base, source):
    """
    The word base binds to the role the answer word plays in source. Roles are matched by
    the graph's symmetries that take source's held-out edge to base's, so the two blocks
    correspond (as in reorder and relabel pairs); when none does (swap pairs), by all of
    them. One word unless a symmetry moves the role.
    """
    r = source.role(source.answer)
    u, v, a = source.holdout
    sym = automorphisms(base.graph, relations=base.relations)
    match = [(p, q) for p, q in sym if (p[u], p[v], q[a]) == tuple(base.holdout)]
    return frozenset(base.binding[p[r]] for p, _ in (match or sym))


def positional(base, source):
    """The words base has at the positions where the answer word is in source."""
    return frozenset(base.tokens[i] for i, t in enumerate(source.tokens) if t == source.answer)


def identity(base, source):
    """The answer word itself: patching changes nothing."""
    return frozenset({source.answer})


HYPOTHESES = {'structural': structural, 'positional': positional, 'identity': identity}


@dataclass
class Pair:
    """
    Two blocks of one graph with the same answer word: base is patched into, source
    patched from. predictions[name] is the set of words hypothesis `name` predicts base
    answers after the patch (one word when it's well defined).
    """
    kind: str
    base: Sequence
    source: Sequence
    predictions: dict = field(default_factory=dict)

    @property
    def answer(self):
        return self.base.answer

    def well_defined(self, *names):
        """Whether each hypothesis named (default: all) predicts a single word."""
        return all(len(self.predictions[n]) == 1 for n in (names or self.predictions))

    def separates(self, *names):
        """Whether the named hypotheses each predict one word other than the answer and
        every other one predicts the answer itself."""
        if not self.well_defined():
            return False
        same = {self.answer}
        return all((self.predictions[n] != same) == (n in names) for n in self.predictions)

    def to_dict(self):
        return {'kind': self.kind, 'graph': sorted(self.base.graph.edges),
                'base': str(self.base), 'source': str(self.source), 'answer': self.answer,
                'base_holdout': self.base.holdout, 'source_holdout': self.source.holdout,
                'base_tokens': self.base.tokens, 'source_tokens': self.source.tokens,
                'predictions': {n: sorted(p) for n, p in self.predictions.items()}}

    def __str__(self):
        pred = ', '.join(f"{n} → {'/'.join(sorted(p))}" for n, p in self.predictions.items())
        return f'{self.kind}:\n  base:   {self.base}\n  source: {self.source}\n  patch source→base: {pred}'


# -- enumeration ----------------------------------------------------------------------

def _orders(ctx, n, rng):
    """All orders of ctx if there are at most n, else n distinct random ones."""
    if math.factorial(len(ctx)) <= n:
        return list(itertools.permutations(ctx))
    out = set()
    while len(out) < n:
        o = list(ctx)
        rng.shuffle(o)
        out.add(tuple(o))
    return sorted(out)


def counterfactual_pairs(G, kind='swap', separate=None, strict=False, relations=True,
                         orders='aligned', n_orders=24, seed=0, hypotheses=None,
                         show_relations=None):
    """
    Yield the Pairs of blocks of graph G with the same answer word. Both blocks hold out a
    well-defined edge (well_defined_holdouts(G, strict)); base binds node x to
    NODE_WORDS[x].

    kind
      'swap'     source holds out another edge h' whose answer v' differs from base's v,
                 and binds the words of v and v' the other way round: the answer word is
                 the same, its role differs. (h', h) gives the pair the other way round.
      'reorder'  the same hold-out and binding, the context in another order.
      'relabel'  the same hold-out and order, the words of the nodes other than v
                 permuted. None of the built-in hypotheses tells these apart: they're
                 for your own.
    orders       ('swap') how source's context is ordered: 'aligned' keeps base's order,
                 h' taking h's slot; 'independent' draws it like base's; 'both'.
    n_orders     the orders of a context used: all of them if at most n_orders, else
                 n_orders drawn at random (seed).
    separate     None for every pair; else the names of hypotheses that must predict one
                 word other than the answer, with every other one predicting the answer,
                 e.g. ('structural',).
    hypotheses   {name: f(base, source) -> set of words}: the answer base gives after
                 patching from source (default HYPOTHESES).
    relations    whether symmetries may permute the relations: True if relation words
                 differ between the blocks, so the model can't match them by word.
    show_relations  whether sequences show relation words (default: when d > 1).
    """
    if kind not in ('swap', 'reorder', 'relabel'):
        raise ValueError(f"kind is 'swap', 'reorder' or 'relabel', not {kind!r}")
    if orders not in ('aligned', 'independent', 'both'):
        raise ValueError(f"orders is 'aligned', 'independent' or 'both', not {orders!r}")
    g = relation_graph(G)
    hyps = dict(HYPOTHESES if hypotheses is None else hypotheses)
    show = g.d > 1 if show_relations is None else show_relations
    words = tuple(NODE_WORDS[:g.k])
    rng = random.Random(seed)
    holdouts = well_defined_holdouts(g, strict, relations)
    seen = set()

    def seq(h, order, binding):
        return Sequence(g, tuple(h), tuple(order), tuple(binding), show, relations)

    def pair(base, source):
        key = (str(base), str(source))
        if key in seen:
            return None
        seen.add(key)
        assert base.answer == source.answer
        p = Pair(kind, base, source, {n: frozenset(f(base, source)) for n, f in hyps.items()})
        return p if separate is None or p.separates(*separate) else None

    for h in holdouts:
        ctx = sorted(g.edges - {h})
        for o in _orders(ctx, n_orders, rng):
            base = seq(h, o, words)
            if kind == 'reorder':
                cands = [seq(h, o2, words) for o2 in _orders(ctx, n_orders, rng) if o2 != o]
            elif kind == 'relabel':
                others = [x for x in range(g.k) if x != h[1]]
                cands = []
                for perm in itertools.permutations(others):
                    b = list(words)
                    for x, y in zip(others, perm):
                        b[x] = words[y]
                    if tuple(b) != words:
                        cands.append(seq(h, o, b))
            else:
                cands = []
                for h2 in holdouts:
                    if h2[1] == h[1]:
                        continue
                    b = list(words)
                    b[h[1]], b[h2[1]] = words[h2[1]], words[h[1]]
                    if orders in ('aligned', 'both'):
                        cands.append(seq(h2, [h if e == h2 else e for e in o], b))
                    if orders in ('independent', 'both'):
                        ctx2 = sorted(g.edges - {h2})
                        cands += [seq(h2, o2, b) for o2 in _orders(ctx2, n_orders, rng)]
            for source in cands:
                p = pair(base, source)
                if p is not None:
                    yield p
                    

# -- counterfactual episodes ------------------------------------------------------------
# The pairs above, made on an Episode (episodes.py) of an automaton task, so they can be fed
# to the model. A block of an episode is edited in up to three ways (edit_block):
#
#   hold-out   which edge its test trial asks about
#   order      the order of its context trials (every trial but the test one)
#   binding    which symbol each node has (the block's code)
#
# and the kinds of pair are presets of these, as in counterfactual_pairs:
#
#   swap      another hold-out h' (answer v' != v), the symbols of v and v' exchanged: the
#             answer symbol is the same, its role differs; the order kept, h' in h's slot
#   reorder   the context in another order: the same roles and symbols, other positions
#             (all orders, or with transpositions=True those exchanging two trials)
#   relabel   the node symbols permuted (in the final block, keeping the answer's): the
#             same positions and structure, other symbols in each role
#
# Each pair changes one thing, so that patching can find what processes it. To change a
# hold-out every trial must be a single edge (a listing, or walks of length 1): in a
# longer walk the held-out edge can't be replaced on its own.
#
# Any block can be edited, each its own way. Editing only earlier blocks leaves the final
# block, and so the right answer, as it was: the built-in hypotheses all predict no change,
# and patching tests whether the answer reads the positions (reorder) or the bindings
# (relabel, swap) of the words in those blocks.

def _unit(e):
    """An automata.Edge(u, v, a), or a (u, v, a) tuple, as (u, v, a)."""
    return (e.u, e.v, e.action) if hasattr(e, 'u') else tuple(e)


def _edge(e):
    import automata as auto
    return auto.Edge(*_unit(e))


def _relations_free(ep):
    """Whether the symmetries the hypotheses use may permute relations: unless the
    actions share their symbols across blocks, the model can't match them by symbol."""
    task = ep.task
    return 'action' not in task._shared_kinds() or task.shuffle_shared


def episode_graph(ep):
    """The Graph of the episode's automaton (nodes and actions as its labels)."""
    return relation_graph(ep.grammar.graph)


def block_holdout(ep, b):
    """Block b's held-out edge, (u, v, a); None for a block without one."""
    c = ep.contexts[b]
    return None if c is None or c.get('holdout') is None else _unit(c['holdout'])


def swap_candidates(ep, b=-1, strict=False):
    """
    The hold-outs h' that block b can be swapped to: the graph's well-defined hold-outs
    (the task's own list, for ExhaustiveRelationTask, else well_defined_holdouts) whose
    answer isn't block b's. Empty when the graph has only one answer.
    """
    h = block_holdout(ep, b)
    if h is None:
        raise ValueError(f"block {b} holds nothing out: there's no answer to swap")
    listed = ep.grammar.graph.graph.get('holdouts')
    hs = ([_unit(e) for e in listed] if listed is not None
          else well_defined_holdouts(episode_graph(ep), strict, _relations_free(ep)))
    return [h2 for h2 in hs if h2[1] != h[1]]


def edge_trial(g, e):
    """The grammar tokens a one-step trial along edge e = (u, v, a) of automaton g shows
    (no delimiter), under g's show."""
    u, v, a = _unit(e)
    labels = [u] * len(g._start_kinds) + [a if k == 'action' else v for k in g._step_kinds]
    return list(g.encode(labels))


def _trial_probs(ep, b):
    """Block b's probs rows, one array per trial; None when the episode's are unknown."""
    if ep.probs is None:
        return None
    start = sum(len(t) for blk in ep.blocks[:b] for t in blk)
    out = []
    for t in ep.blocks[b]:
        out.append(ep.probs[start:start + len(t)])
        start += len(t)
    return out


@dataclass(frozen=True)
class BlockEdit:
    """
    What edit_block did to block b, enough to line the two blocks up:

    holdout   (h, h'): the held-out edge in base and in source (the same if unchanged)
    order     source's context trial j shows what base's context trial order[j] does (h'
              becoming h, when the hold-out changed)
    binding   node x has, in source, the symbol node binding[x] has in base
    relations relation a has, in source, the symbol relation relations[a] has in base (empty:
              unchanged)
    """
    b: int
    kind: str
    holdout: tuple
    order: tuple
    binding: tuple
    relations: tuple = ()

    def inverse(self):
        """The edit taking source back to base."""
        inv = lambda p: tuple(int(i) for i in np.argsort(p))
        h, h2 = self.holdout
        return BlockEdit(self.b, self.kind, (h2, h), inv(self.order), inv(self.binding),
                         inv(self.relations) if self.relations else ())


def edit_block(ep, b, holdout=None, order=None, binding=None, rng=None, kind='edit',
               relations=None):
    """
    (source, BlockEdit): episode ep with block b edited; the other blocks untouched.

    holdout   the edge (u', v', a') the test trial asks about instead; None keeps it.
              Every context trial along h' becomes one along h, so the block still
              holds out exactly its hold-out: this needs trials of one edge each (a
              listing, or walks of length 1).
    order     the context trials' order: None keeps it, 'shuffle' draws one (rng), a
              permutation p puts base's context trial p[j] at j.
    binding   {x: y} or a sequence over the nodes, a permutation: node x takes the symbol
              node y had. None keeps them.
    relations the same for the relations (their action words): relation a takes the symbol
              relation relations[a] had. None keeps them.

    The episode's probs stay known unless the hold-out changed (the trials then weren't
    drawn by the task).
    """
    g = ep.grammar
    b = range(ep.n_blocks)[b]
    rng = np.random.default_rng(rng)
    h = block_holdout(ep, b)
    h2 = h if holdout is None else _unit(holdout)
    if h is None and h2 is not None:
        raise ValueError(f"block {b} holds nothing out")
    if h2 not in {(int(u), int(v), int(a)) for u, v, a in g.graph.edges(data='action')}:
        raise ValueError(f"{h2} isn't an edge of the graph")
    k = g.graph.number_of_nodes()

    trials = [list(map(int, t[:-1])) for t in ep.blocks[b]]
    probs = _trial_probs(ep, b)
    ctx = ep.contexts[b] if h2 == h else {'holdout': _edge(h2), 'forbid': {_edge(h2)}}
    context = trials[:-1]
    if h2 != h:
        t_h, t_h2 = edge_trial(g, h), edge_trial(g, h2)
        if any(len(t) != len(t_h) for t in trials) or trials[-1] != t_h:
            raise ValueError(f"block {b}'s trials aren't single edges ending in its "
                             "hold-out, so its hold-out can't be changed on its own")
        context = [t_h if t == t_h2 else t for t in context]
        trials[-1], probs = t_h2, None
    n = len(context)
    if order is None:
        perm = tuple(range(n))
    elif isinstance(order, str):
        if order != 'shuffle':
            raise ValueError(f"order is None, 'shuffle' or a permutation, not {order!r}")
        perm = tuple(int(i) for i in rng.permutation(n))
    else:
        perm = tuple(int(i) for i in order)
    if sorted(perm) != list(range(n)):
        raise ValueError(f"order must permute block {b}'s {n} context trials")
    new = [context[i] for i in perm] + [trials[-1]]
    P = None if probs is None else np.concatenate([probs[i] for i in perm] + [probs[-1]])
    src = ep.with_block(b, [t + [0] for t in new], context=ctx, probs=P,
                        note=(kind, h, h2, perm))

    bind = tuple(range(k))
    if binding is not None:
        bind = tuple(binding[x] if isinstance(binding, dict) and x in binding
                     else x if isinstance(binding, dict) else int(binding[x]) for x in range(k))
        if sorted(bind) != list(range(k)):
            raise ValueError(f"binding must permute the {k} nodes")
        if bind != tuple(range(k)):
            if 'node' not in g.show:
                raise ValueError("the trials show no nodes: there are no node words to rebind")
            tok = g.token_of_node
            src = src.with_code(b, {tok[x]: tok[bind[x]] for x in range(k)})
    rel = ()
    if relations is not None:
        d = len(g.token_of_action)
        rel = tuple(relations[a] if isinstance(relations, dict) and a in relations
                    else a if isinstance(relations, dict) else int(relations[a]) for a in range(d))
        if sorted(rel) != list(range(d)):
            raise ValueError(f"relations must permute the {d} relations")
        if rel != tuple(range(d)):
            if 'action' not in g.show:
                raise ValueError("the trials show no actions: there are no relation words to rebind")
            tok = g.token_of_action
            src = src.with_code(b, {tok[a]: tok[rel[a]] for a in range(d)})
        else:
            rel = ()
    return src, BlockEdit(b, kind, (h, h2), perm, bind, rel)


# -- the kinds ----------------------------------------------------------------------------
# Each kind lists the edit_block arguments of every pair of that kind on block b: f(ep, b,
# rng, n, **options), n at most (drawn with rng) when there are more.

def _is_final(ep, b):
    return range(ep.n_blocks)[b] == ep.n_blocks - 1


def _at_most(out, n, rng):
    if n is not None and len(out) > n:
        out = [out[i] for i in sorted(rng.choice(len(out), n, replace=False))]
    return out


def _swap_args(ep, b, rng, n, reorder=False):
    """Every swap of block b's hold-out, h' in h's slot; with reorder, each also with
    every other order of the context (as counterfactual_pairs' orders='independent'), for
    the swaps where positions don't follow the roles, e.g. to separate structural alone.
    A swap with a reorder changes two things, so keep those that `separate` asks for."""
    v = block_holdout(ep, b)[1]
    swaps = [{'holdout': h2, 'binding': {v: h2[1], h2[1]: v}} for h2 in swap_candidates(ep, b)]
    if reorder:
        orders = [None] + [a['order'] for a in _reorder_args(ep, b, rng, None)]
        swaps = [dict(s, order=o) for s in swaps for o in orders]
    return _at_most(swaps, n, rng)


def _reorder_args(ep, b, rng, n, transpositions=False):
    """Every other order of block b's context: all permutations (n at most), or with
    transpositions only those exchanging two trials."""
    m = len(ep.blocks[b]) - 1
    if transpositions:
        perms = []
        for i, j in itertools.combinations(range(m), 2):
            p = list(range(m))
            p[i], p[j] = j, i
            perms.append(tuple(p))
    elif n is not None and math.factorial(m) > 50 * n:          # too many to list
        perms = [p for p in _orders(range(m), n + 1, rng) if p != tuple(range(m))][:n]
    else:
        perms = [p for p in itertools.permutations(range(m)) if p != tuple(range(m))]
    return _at_most([{'order': p} for p in perms], n, rng)


def _relabel_args(ep, b, rng, n, fix_answer=None):
    k = ep.grammar.graph.number_of_nodes()
    fix_answer = _is_final(ep, b) if fix_answer is None else fix_answer
    fixed = {block_holdout(ep, b)[1]} if fix_answer else set()
    free = [x for x in range(k) if x not in fixed]
    out = []
    for perm in itertools.permutations(free):
        bind = list(range(k))
        for x, y in zip(free, perm):
            bind[x] = y
        if bind != list(range(k)):
            out.append({'binding': tuple(bind)})
    return _at_most(out, n, rng)


KINDS = {'swap': _swap_args, 'reorder': _reorder_args, 'relabel': _relabel_args}


def block_edits(ep, b, kind, n=None, seed=0, **options):
    """The edit_block arguments of every pair of `kind` on block b, n at most (drawn with
    seed; None for all). options: swap's reorder, reorder's transpositions, relabel's
    fix_answer (default: in the final block)."""
    if kind not in KINDS:
        raise ValueError(f"kind is one of {list(KINDS)}, not {kind!r}")
    return KINDS[kind](ep, b, np.random.default_rng(seed), n, **options)


# -- hypotheses on episodes: f(base, source) -> the symbols base's final query is answered
# with after activity is patched in from source

def block_sequence(ep, b=-1):
    """Block b as a Sequence (above), its binding each node's symbol in block b, so the
    block hypotheses (structural, identity) apply to episodes. order is the context's
    edges when every trial is one fully shown edge, else ()."""
    b = range(ep.n_blocks)[b]
    g, G = ep.grammar, episode_graph(ep)
    binding = tuple(int(ep.code[b, g.token_of_node[x]]) for x in range(G.k))
    order = ()
    if g.fully_shown and all(len(t) == 4 for t in ep.blocks[b]):
        order = tuple((g.vocab[t[0]], g.vocab[t[2]], g.vocab[t[1]]) for t in ep.blocks[b][:-1])
    return Sequence(G, block_holdout(ep, b), order, binding, g.fully_shown, _relations_free(ep))


def episode_structural(base, source):
    """structural, on the final blocks."""
    return structural(block_sequence(base), block_sequence(source))


def episode_positional(base, source):
    """The symbols base has at the positions where source has its answer symbol, over the
    whole episode up to the answer. Undefined (empty) when the episodes' lengths differ."""
    X, Xs = base.X, source.X
    if len(X) != len(Xs):
        return frozenset()
    a = Xs[-2]                                        # the answer, then the delimiter
    return frozenset(int(x) for x, y in zip(X[:-2], Xs[:-2]) if y == a)


def episode_identity(base, source):
    """The answer symbol itself."""
    return frozenset({int(source.X[-2])})


def episode_semantic(base, source):
    """
    The semantic (category) hypothesis: the symbols base's final query is answered with when the
    answer's category is patched in from source, that category found by matching the final
    query's categories (node, relation) against the earlier blocks' trials. A symbol's category
    is the grammar token it stands for in base, the binding its words were chosen for (as with
    group={'action', 'node'}), so this holds for pairs made from the episode the words were
    bound on. Empty when no earlier trial matches, or when trials aren't single shown edges.
    """
    cat = {int(base.code[b, r]): r for b in range(base.n_blocks) for r in range(1, base.nt)}
    q = source.blocks[-1][-1]
    if len(q) != 4:
        return frozenset()
    cu, ca = cat.get(int(source.code[-1, q[0]])), cat.get(int(source.code[-1, q[1]]))
    nexts = set()
    for b in range(source.n_blocks - 1):
        for t in source.blocks[b]:
            if len(t) != 4:
                return frozenset()
            if cat.get(int(source.code[b, t[0]])) == cu and cat.get(int(source.code[b, t[1]])) == ca:
                nexts.add(cat.get(int(source.code[b, t[2]])))
    return frozenset(int(base.code[-1, c]) for c in nexts if c is not None)


EPISODE_HYPOTHESES = {'structural': episode_structural, 'positional': episode_positional,
                      'identity': episode_identity}


@dataclass
class EpisodePair:
    """
    Two episodes with the same final answer symbol: base (patched into) and source
    (patched from), source being base with the blocks in `edits` edited (edits[b] a
    BlockEdit). predictions[name]: the symbols hypothesis `name` predicts base answers
    after the patch.
    """
    base: object
    source: object
    edits: dict
    predictions: dict = field(default_factory=dict)

    @property
    def answer(self):
        return int(self.base.X[-2])

    well_defined, separates = Pair.well_defined, Pair.separates

    def flipped(self, hypotheses=None):
        """The pair the other way round: source patched into, from base."""
        hyps = EPISODE_HYPOTHESES if hypotheses is None else hypotheses
        return EpisodePair(self.source, self.base,
                           {b: e.inverse() for b, e in self.edits.items()},
                           {n: frozenset(f(self.source, self.base)) for n, f in hyps.items()})

    def __str__(self):
        def one(e):
            h, h2 = e.holdout
            s = [f'{h} → {h2}'] if h2 != h else []
            if e.order != tuple(range(len(e.order))):
                s.append(f'order {e.order}')
            if e.binding != tuple(range(len(e.binding))):
                s.append(f'binding {e.binding}')
            if e.relations:
                s.append(f'relations {e.relations}')
            return f"block {e.b} {e.kind}: {', '.join(s) or 'unchanged'}"
        pred = ', '.join(f"{n} → {'/'.join(map(str, sorted(p)))}" for n, p in self.predictions.items())
        return '; '.join(one(e) for e in self.edits.values()) + \
            f'\n  answer {self.answer}; patch source→base: {pred}'


def _make_pair(ep, specs, seed, hypotheses):
    """The EpisodePair editing each block b of specs as specs[b], edit_block's arguments
    (with an optional 'kind' naming it)."""
    rng = np.random.default_rng(seed)
    hyps = EPISODE_HYPOTHESES if hypotheses is None else hypotheses
    source, edits = ep, {}
    for b in sorted(specs):
        spec = dict(specs[b])
        source, edits[b] = edit_block(source, b, rng=rng, kind=spec.pop('kind', 'edit'), **spec)
    assert source.X[-2] == ep.X[-2], "the edits changed the answer symbol"
    return EpisodePair(ep, source, edits, {n: frozenset(f(ep, source)) for n, f in hyps.items()})


def counterfactual(ep, kind='swap', blocks=-1, seed=0, hypotheses=None, **options):
    """
    An EpisodePair: ep as base, and as source ep with each block in `blocks` edited.

    kind      'swap', 'reorder' or 'relabel' (a pair of that kind drawn for each block, see
              block_edits; options go to it), or {block: kind}, or {block: edit_block's
              arguments}, e.g. {0: 'reorder', 3: {'kind': 'swap', 'holdout': (1, 0, 0),
              'binding': {0: 2, 2: 0}}}; blocks is then ignored
    blocks    a block (default the final one), a list of them, or 'all'
    seed      for what's drawn
    """
    rng = np.random.default_rng(seed)
    if not isinstance(kind, dict):
        kind = {b: kind for b in _which_blocks(ep, blocks)}
    specs = {}
    for b, s in kind.items():
        b = range(ep.n_blocks)[b]
        if isinstance(s, str):
            cands = block_edits(ep, b, s, seed=int(rng.integers(2**31)), **options)
            if not cands:
                raise ValueError(f"block {b} has no {s} pair")
            s = dict(cands[rng.integers(len(cands))], kind=s)
        specs[b] = s
    return _make_pair(ep, specs, int(rng.integers(2**31)), hypotheses)


def counterfactuals(ep, kind='swap', b=-1, n=None, seed=0, separate=None, hypotheses=None,
                    **options):
    """Every EpisodePair of `kind` editing block b alone (n at most: see block_edits); with separate (names of hypotheses), only those that
    separate them (see Pair.separates)."""
    for k, spec in enumerate(block_edits(ep, b, kind, n, seed, **options)):
        p = _make_pair(ep, {range(ep.n_blocks)[b]: dict(spec, kind=kind)}, seed + k, hypotheses)
        if separate is None or p.separates(*separate):
            yield p


def _which_blocks(ep, blocks):
    if isinstance(blocks, str):
        if blocks != 'all':
            raise ValueError(f"blocks is a block, some blocks, or 'all', not {blocks!r}")
        blocks = range(ep.n_blocks)
    elif np.ndim(blocks) == 0:
        blocks = [blocks]
    return sorted({range(ep.n_blocks)[int(b)] for b in blocks})



# -- same-query relabellings ------------------------------------------------------------------

def reroll_maps(G, holdouts=None, relations=True, positional=True):
    """
    The same-query relabellings of graph G, by final hold-out: {h: [(h', p, q), ...]} for every
    hold-out h, each (p, q) relabelling the nodes and relations (node x shows the word of node
    p[x], relation a that of q[a]) so that h' = pi^-1(h) is another hold-out, with an answer
    v' other than h's v. Relabel every block of an episode holding out h by pi, and hold out h'
    in its final block: the final query and answer are the same words, the answer's role isn't.
    This depends only on the graph and h; the episode's trial orders and earlier hold-outs
    only decide how many words differ (see rerolls).

    holdouts: the hold-outs to use, as (u, v, a) or Edges (default: G's well-defined ones,
    well_defined_holdouts). relations: whether pi may permute
    the relations. positional: keep only those where the source's final block can show the answer
    word only where the base's does (as a node going out, and coming in), so that patching
    positions predicts no change; the source has it on the edges at v' other than h',
    the base on those at v other than h.
    """
    g = relation_graph(G)
    hs = ([_unit(e) for e in holdouts] if holdouts is not None
          else well_defined_holdouts(g, False, relations))
    deg = lambda x, drop: (sum(e[0] == x for e in g.edges - {drop}), sum(e[1] == x for e in g.edges - {drop}))
    out = {}
    for h in hs:
        out[h] = []
        for h2 in hs:
            if h2[1] == h[1]:
                continue
            if positional and any(a > b for a, b in zip(deg(h2[1], h2), deg(h[1], h))):
                continue
            for p, q in _relabellings(g.k, g.d, relations):
                if (p[h2[0]], p[h2[1]], q[h2[2]]) == tuple(h):
                    out[h].append((h2, p, q))
    return out


def rerolls(ep, n=None, separate=('structural',), hypotheses=None):
    """
    The same-query relabelling pairs for episode ep (see reroll_maps): every block's words
    relabelled by the same pi, the final block holding out h' = pi^-1(h). The source's final
    query and answer are the base's words; the source is a consistent episode (each category
    goes with the same role in every block, just not the base's); its answer plays another
    role. Patching a variable at the final position:
        the answer's role (structural)      -> base's word for v'
        the answer's category (semantic), its word (identity), positions -> no change
    Which pairs exist depends only on the graph and the final block's hold-out h. The rest of the
    episode decides the source's trial orders: each block's are chosen to put the answer word
    where the base has it (so the positional hypothesis predicts no change), then to differ from
    the base in as few words as possible (and an earlier block holds out pi^-1 of its own
    hold-out when that's an edge, so its last trial lines up too).

    Returns EpisodePairs (kind 'reroll' on every block), fewest differing words first; each has
    .differing, the words differing in each block. hypotheses: default EPISODE_HYPOTHESES plus
    semantic; separate: as in counterfactuals (None for every pair, valid or not). n: at most.
    Needs blocks of single edges (a listing, or walks of length 1), as ExhaustiveRelationTask's.
    """
    from scipy.optimize import linear_sum_assignment
    hyps = dict(EPISODE_HYPOTHESES, semantic=episode_semantic) if hypotheses is None else hypotheses
    g, G = ep.grammar, episode_graph(ep)
    edges = set(G.edges)
    h = tuple(block_holdout(ep, -1))
    listed = g.graph.graph.get('holdouts')
    maps = reroll_maps(G, [_unit(e) for e in listed] if listed is not None else None,
                       _relations_free(ep), positional=False)[h]
    edge_of = lambda t: (g.vocab[int(t[0])], g.vocab[int(t[2])], g.vocab[int(t[1])])
    sym = lambda b, e: (int(ep.code[b, g.token_of_node[e[0]]]), int(ep.code[b, g.token_of_node[e[1]]]),
                        int(ep.code[b, g.token_of_action[e[2]]]))
    A = int(ep.X[-2])                                           # the answer symbol
    big = 1 + 3 * max(len(blk) for blk in ep.blocks)
    out = []
    for h2, p, q in maps:
        img = lambda e: (p[e[0]], p[e[1]], q[e[2]])
        pre = {img(e): e for e in edges}                        # pi^-1 of an edge, if one
        specs = {}
        for b in range(ep.n_blocks):
            E = [edge_of(t) for t in ep.blocks[b]]
            hb = tuple(block_holdout(ep, b) or E[-1])
            hb2 = h2 if b == ep.n_blocks - 1 else pre.get(hb, hb)
            ctx = [hb if e == hb2 else e for e in E[:-1]]       # as edit_block lays it out
            S, T = [sym(b, o) for o in E[:-1]], [sym(b, img(c)) for c in ctx]
            cost = np.array([[sum(x != y for x, y in zip(s, t)) +
                              big * sum(y == A != x for x, y in zip(s, t)) for t in T] for s in S])
            rows, cols = linear_sum_assignment(cost)
            order = tuple(int(c) for _, c in sorted(zip(rows, cols)))
            specs[b] = {'kind': 'reroll', 'holdout': None if hb2 == hb else hb2, 'order': order,
                        'binding': tuple(p), 'relations': tuple(q)}
        pair = _make_pair(ep, specs, 0, hyps)
        if separate is not None and not pair.separates(*separate):
            continue
        pair.differing = [int(sum(int(x) != int(y) for x, y in
                                  zip(np.concatenate(pair.base.symbols(b)), np.concatenate(pair.source.symbols(b)))))
                          for b in range(ep.n_blocks)]
        out.append(pair)
    out.sort(key=lambda pr: sum(pr.differing))
    return out if n is None else out[:n]