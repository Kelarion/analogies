"""
The ICL experiment as a super_experiments Model, so it runs through the usual machinery:

    exp = sxp.Experiment(AutomatonTask(...), ICLModel(mode='single', think=False))
    exp.run()                       # task.sample(), then ICLModel.fit(episodes)
    exp.save_experiment(SAVE_DIR)

and sweeps are the usual task_args / mod_args dicts. Everything about the run is a field
of ICLModel or of the task (so it is hashed into the save name and recorded in the arguments
sidecar). The task's samples are Episodes (episodes.py): each carries its blocks, its code
and its prompt, which the task tailors (GrammarTask.prompt, prompts.py). The model chooses
the words the symbols are written as, from a vocabulary.Vocabulary (also importable from
icl_utils), and binds them to each episode before rendering and scoring it.

What a run saves: the episodes in their saved form (episodes.save_form: 'episodes',
'grammars', 'run'; each record with the words chosen for it), and the model's results per
episode. episodes.data_of(metrics) gives the data in the dict form that runs made before
episodes saved as metrics['data'], whichever kind of run it is.
"""
import gc
import os
from dataclasses import dataclass, fields

import numpy as np
import torch

import util
import super_experiments as sxp
from icl_utils import ChatLM, split_block
import prompts
from episodes import save_form
import vocabulary
import geometry
import categories
import hf_models


# -- model cache ------------------------------------------------------------------------

_BRIDGES = {}
_HF = {}

def get_lm(model_name, prepend_bos=False):
    """A ChatLM for `model_name`, loading the weights only the first time. Loading a
    different model first drops the current one, since two large models won't share a GPU
    (any `lm` you still hold elsewhere keeps the old one alive; del it first)."""
    if model_name not in _BRIDGES:
        from transformers import AutoTokenizer

        _BRIDGES.clear(); _HF.clear()
        gc.collect(); torch.cuda.empty_cache()
        # the auto-class the checkpoint calls for, SDPA where supported (see hf_models)
        hf_model = hf_models.load_model(model_name, device_map="cuda")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        # transformer-lens' bridge, or a hook-less stand-in if it doesn't know the model
        _BRIDGES[model_name] = hf_models.make_bridge(model_name, hf_model, tokenizer, device="cuda")
        _HF[model_name] = hf_model
        # the bridge may switch this back to eager; check:
        # print(hf_model.config.get_text_config()._attn_implementation)
    lm = ChatLM(_BRIDGES[model_name], prepend_bos=prepend_bos,
                **hf_models.chat_settings(_HF[model_name].config))
    lm.hf_model = _HF[model_name]
    return lm


# -- the model ----------------------------------------------------------------------------

@dataclass
class ICLModel(sxp.Model):
    """
    model_name       Hugging Face id of the weights
    mode             'dialogue' | 'single' | 'raw' (see ChatLM.build_prompt)
    think            let the model reason before answering (ignored in 'raw' mode)
    k_show, k_hide   how much of each completion is shown / held out (see split_block)
    effort           reasoning_effort passed to the chat template, None to leave it out
    effort_without_thinking  add the template's effort instruction even when think=False
    thinking_budget  max reasoning tokens
    tokens           the tokens the task symbols are written as: a vocabulary.Vocabulary,
                     a base pool and filters on frequency and lexical semantics, e.g.
                     Vocabulary('words', content=True, zipf=(3, 4)); or just a base pool's
                     name ('nouns', 'chars', 'words', 'any'). Saved as given (see vocabulary's
                     docstring for the spec strings some earlier runs used). Its base pool
                     also keys prompts.POOLS, for prompts that say what the words are.
    delim            the delimiter (task symbol 0); never in the vocabulary
    block_delim      in 'raw' and 'single' modes, the text between blocks, replacing the
                     delimiter after each block's last trial (block text, if any, follows on
                     a line of its own); None for the delimiter, as runs made before this field
                     had it. In 'dialogue' the turn boundary separates blocks instead
    equiv            score with TokenEquivalence (e.g. ' cat' and 'cat' together)
    group            None to draw each sample's tokens uniformly from the pool; or which
                     symbols get similar tokens, as a set: 'block' (each block's own) and/or
                     kinds (each grammar token across blocks), e.g. {'block'}, {'node'}.
                     Uses each episode's code and kinds (see geometry.py)
    categories       where similar tokens come from, with a group: a set of sources, e.g.
                     {'hypernyms'}, {'frames', 'hypernyms'}, {'kmeans100'}, {'semibmf300'}
                     (see geometry.py)
    scramble         a control, with a group: None, 'roles' (role groups pair mismatched
                     roles across blocks), 'remap' (the final block's categories point to
                     other roles than the earlier blocks', so that completing by categories
                     gives a wrong answer), 'remap_path' (the same, keeping the query's path
                     consistent, so that it gives the right one) or 'all' (tokens selected as
                     for the group, then shuffled across the shown symbols); see geometry.py
    embedding        what similarity is measured in ('input', 'canonical', or an .npz): the
                     tokens are selected by it, with a group, and every run records each
                     sample's similarities in it (metrics['similarity'], see geometry.py)
    prepend_bos      start 'raw' prompts with the BOS token
    seed             seed for the symbol-to-word assignment of each sample

    Not a field (so not in the save name or the arguments sidecar):
    probe            an icl_probe.Probe attached while each sample is scored, e.g. a Recorder,
                     whose .recordings then hold one Recording per sample; set it after
                     making the model (model.probe = icl_probe.Recorder(...)). None for none.
    """
    model_name: str = "Qwen/Qwen3.8-27B"
    mode: str = 'dialogue'
    think: bool = True
    k_show: int = None
    k_hide: int = 1
    effort: str = None
    effort_without_thinking: bool = False
    thinking_budget: int = 4000
    tokens: object = 'nouns'
    delim: str = ','
    block_delim: str = '\n'
    equiv: bool = False
    prepend_bos: bool = False
    seed: int = None
    group: object = None
    scramble: str = None
    categories: object = frozenset({'hypernyms'})
    embedding: str = 'input'

    probe = None        # no annotation, so not a dataclass field: see the docstring

    @classmethod
    def prerequisites(cls, args):
        """Files a run with these arguments (a dict, as a sweep gives them; fields left out
        take their defaults) needs before it starts: the stored fits its geometry names, for
        its model. For server_utils.send_to_server, which makes any that are missing first."""
        default = {f.name: f.default for f in fields(cls)}
        if args.get('group', default['group']) is None:
            return []
        model = args.get('model_name', default['model_name'])
        embedding = args.get('embedding', default['embedding'])
        return [categories.prerequisite(model, c, embedding)
                for c in sorted(args.get('categories', default['categories'])) if categories.is_name(c)]

    def __post_init__(self):
        vocabulary.check_tokens(self.tokens)     # checked, never rewritten: saved as given
        geometry.check_embedding(self.embedding)
        geometry.check_categories(self.categories, self.embedding)
        geometry.check_scramble(self.scramble, self.group)
        self._geometry = (None if self.group is None else       # checks group; not an argument
                          geometry.Geometry(self.group, self.categories, self.embedding))
        super().__post_init__()

    def fit(self, episodes):
        """episodes: the task's samples (GrammarTask.sample(); see episodes.py)."""
        prompt = episodes[0].prompt if episodes else None
        if prompt is not None and self.k_show == 0 and prompts.needs_prefix(**prompt):
            raise ValueError("the hint names the start of each final trial, so it needs k_show > 0")
        lm = get_lm(self.model_name, self.prepend_bos)
        pool, assigner = self.words(lm)

        # top_ids, top_lp: the most likely token over the whole vocabulary and over text
        # only, per row of logp_ctx (see ChatLM.run_trial); top_vocab decodes their ids
        self.metrics = {'logp_ctx': [], 'ans': [], 'task_tokens': [], 'prompts': [],
                        'top_ids': [], 'top_lp': [], 'top_vocab': {},
                        **save_form(episodes)}     # each record's task_toks set below
        space = geometry.get_space(self.embedding, pool, lm, self.model_name)
        self.metrics['similarity'], self.metrics['similarity_info'] = [], space.info()
        if assigner is not None:
            self.metrics['geometry'] = []
            self.metrics['geometry_codes'] = assigner.cats.meta   # how any stored fits were made
        bound, infos = self.bind_all(lm, episodes)
        for i, (ep, info) in enumerate(zip(bound, infos)):
            if info is not None:
                self.metrics['geometry'].append(info)
            self.metrics['episodes'][i]['task_toks'] = ep.task_toks
            self.metrics['similarity'].append(space.cosines(ep.task_toks).astype(np.float16))

            layout = self.render(lm, ep)
            lp, a, top = self.score(lm, ep, layout, self.probe)
            ids = layout.ids[:layout.start]

            self.metrics['logp_ctx'].append(lp)
            self.metrics['ans'].append(a)
            self.metrics['top_ids'].append(top['ids'])
            self.metrics['top_lp'].append(top['lp'])
            seen = np.unique(np.concatenate([v.ravel() for v in top['ids'].values()]))
            self.metrics['top_vocab'].update(
                {int(t): lm.tokenizer.decode([int(t)]) for t in seen
                 if t >= 0 and int(t) not in self.metrics['top_vocab']})
            self.metrics['task_tokens'].append(lm.tokenizer.convert_ids_to_tokens(ep.task_toks))
            self.metrics['prompts'].append(lm.tokenizer.decode(ids))
            print(f'[{i + 1}/{len(episodes)}] done', flush=True)

    # -- one episode at a time: what fit does, step by step, for interactive use

    def words(self, lm):
        """(pool, assigner): the words this model's symbols are written as, for lm's tokenizer,
        and how a sample's are chosen (assigner None without a geometry); built once."""
        pool = vocabulary.get_pool(self.tokens, lm.tokenizer, self.delim, self.equiv)
        assigner = (None if self._geometry is None else
                    geometry.get_assigner(self._geometry, pool, lm, self.model_name))
        return pool, assigner

    def bind_all(self, lm, episodes):
        """The episodes with their words chosen as fit chooses them (the same draws, from
        self.seed): (episodes, geometry info of each, None without a geometry)."""
        pool, assigner = self.words(lm)
        rng = np.random.default_rng(self.seed)
        out = [self.bind(ep, pool, assigner, rng) for ep in episodes]
        return [ep for ep, _ in out], [info for _, info in out]

    def render(self, lm, ep):
        """The sequence a bound episode is scored on, as an icl_probe.Layout (prompt, any
        reasoning, target; see ChatLM.render). Any reasoning is generated here, once."""
        system_prompt, block_text = self._prompt(lm, ep)
        template_kwargs = {} if self.effort is None else {'reasoning_effort': self.effort}
        return lm.render(self.mode, ep.symbols(), ep.task_toks, k_show=self.k_show,
                         k_hide=self.k_hide, system_prompt=system_prompt, think=self.think,
                         thinking_budget=self.thinking_budget, block_text=block_text,
                         block_delim=self.block_delim,
                         effort_without_thinking=self.effort_without_thinking, **template_kwargs)

    def score(self, lm, ep, layout, probe=None):
        """logp_ctx, ans, top for a rendered episode, as fit records them (ChatLM.score_layout),
        with probe (a Probe or a list of them; see icl_probe) attached."""
        pool, _ = self.words(lm)
        return lm.score_layout(layout, ep.task_toks, pool.equiv, probe)

    def bind(self, ep, pool, assigner=None, rng=None):
        """The episode with its words chosen: (episode, geometry info or None). Draws from the
        pool (pool.assign), or, with a geometry, by the assigner (categories of the symbols'
        roles, from the episode's code and kinds), scrambling as self.scramble says."""
        if assigner is None:
            return ep.with_words(pool.assign(ep.V, rng)), None
        code = ep.code
        if self.scramble == 'roles':
            code = geometry.scramble_roles(code, ep.kinds, rng)
        elif self.scramble in ('remap', 'remap_path'):
            edges = [t for t, _ in ep.grammar.transitions()]
            tau = geometry.final_remap(ep.kinds, self._final_edge(ep), edges, rng,
                                       keep_path=self.scramble == 'remap_path')
            code = np.array(code, copy=True)
            code[-1] = code[-1][np.argsort(tau)]       # final token x joins tau[x]'s groups
        groups = geometry.symbol_groups(code, ep.kinds, self.group)
        seen = np.unique(ep.X)                    # leave out symbols the trials never show
        groups = [g[np.isin(g, seen)] for g in groups]
        task_toks, info = assigner.assign(ep.V, rng, groups)
        if self.scramble == 'all':
            task_toks, info = geometry.scramble_all(task_toks, info, seen, rng)
        return ep.with_words(task_toks), info

    @staticmethod
    def _final_edge(ep):
        """The final query's edge, as grammar tokens (u, a, v): from the final block's hold-out
        when the task recorded one with its action (ExhaustiveRelationTask, AutomatonTask with
        holdout), else the final trial. So a control run, whose trials are shuffled, is remapped
        exactly as the run it shuffles (same seed: same hold-out, code and draws)."""
        ctx = ep.contexts[-1] if ep.contexts else None
        h = None if ctx is None else ctx.get('holdout')
        if h is not None and getattr(h, 'action', None) is not None:
            g = ep.grammar
            return [g.token_of_node[h.u], g.token_of_action[h.action], g.token_of_node[h.v]]
        if ep.control:
            raise ValueError("this control run's trials are shuffled, and its task recorded no "
                             "held-out edge with an action to remap around")
        return ep.blocks[-1][-1]

    def _prompt(self, lm, ep):
        """The task's prompt rendered for one episode: (system message or None, text before
        each block or None), with its words."""
        prompt = ep.prompt
        if prompt is None:
            return None, None
        splits = [split_block(trials, self.k_show, self.k_hide) for trials in ep.symbols()]
        word = lambda t: lm.tokenizer.decode([ep.task_toks[t]]).strip()
        out = prompts.render(prompt['spec'], prompt['facts'], self.mode,
                             vocabulary.base_pool(self.tokens),
                             prompts.finals_of(splits, ep.code, word))
        system = {'role': 'system', 'content': out['system']} if out['system'] else None
        return system, out['blocks']