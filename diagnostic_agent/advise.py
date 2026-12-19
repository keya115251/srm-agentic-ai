"""
Retrieval step of the Diagnostic Agent: from a diagnosis
(diagnostic_agent/diagnose.py) to the failure modes that could cause it,
with what to check after the firing and how to fix it, each line cited.

The knowledge base is diagnostic_agent/knowledge/failure_modes.yaml
(paraphrased notes, every cause, check and fix citing
knowledge/sources.yaml). Retrieval has two routes:

  1. Fitted faults. The diagnosis says which simulated faults fit (the
     verdict, faults it could not tell apart from the verdict, the
     runner-up) and which way the burn rate was off. Entries tagged with
     those faults are returned, strongest evidence first.
  2. What the simulator cannot explain. When even the best hypothesis
     leaves a large misfit, the leftover difference between measurement and
     best fit is described in words (where in the burn it is largest,
     above or below, a slow start, oscillation, an early end) and matched
     by BM25 against the entries for failure modes the simulator does not
     model (voids and cracks, late face ignition, chuffing, casing failure).

No language model is involved: the output is the knowledge base's own text,
selected and ordered. Optional LLM wording on top of it is left for later.

    from diagnostic_agent.advise import advise, advice_md
    adv = advise(diagnosis, measured)
    print(advice_md(adv))
"""
import math
import os
import re
from collections import Counter
from functools import lru_cache

import numpy as np
import yaml

from design_agent.curve_matching import burn_window

KB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'knowledge')
UNEXPLAINED = 0.04       # best misfit above this: also look at unmodelled failure modes
BURN_RATE_OFFSET = 0.02  # a fitted burn rate this far from 1 counts as evidence
WEIGHTS = {'verdict': 1.0, 'tie': 0.8, 'burn_rate': 0.6, 'runner_up': 0.4}


@lru_cache(maxsize=1)
def load_kb():
    with open(os.path.join(KB_DIR, 'failure_modes.yaml')) as f:
        entries = yaml.safe_load(f)
    with open(os.path.join(KB_DIR, 'sources.yaml')) as f:
        sources = yaml.safe_load(f)
    return entries, sources


def _tokens(text: str) -> list:
    return re.findall(r'[a-z]+', text.lower())


def _entry_text(e: dict) -> str:
    parts = [e['title'], e.get('signature', '')]
    for k in ('causes', 'checks', 'fixes'):
        parts += [x['text'] for x in e.get(k, [])]
    return ' '.join(parts)


def bm25(query: str, docs: list, k1: float = 1.5, b: float = 0.75) -> list:
    """BM25 scores of each doc (a string) for the query."""
    toks = [_tokens(d) for d in docs]
    n = len(toks)
    avg = sum(map(len, toks)) / max(n, 1)
    df = Counter(w for t in toks for w in set(t))
    scores = []
    for t in toks:
        tf = Counter(t)
        s = 0.0
        for w in set(_tokens(query)):
            if w not in tf:
                continue
            idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
            s += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(t) / avg))
        scores.append(s)
    return scores


def evidence(diag: dict) -> list:
    """(fault tag, weight, reason) from a diagnosis: the verdict, faults it
    could not be told apart from, the runner-up fault, and the burn rate's
    direction."""
    ranked = diag['ranked']
    best = ranked[0]
    out = []
    faulted = [h for h in ranked if h.get('fault')]
    if diag['verdict'] not in ('burn rate offset only', 'ambiguous'):
        out.append((best['fault'], WEIGHTS['verdict'],
                    f"the diagnosis: {best['name']}"))
    for name in diag.get('ties', []):
        h = next(h for h in ranked if h['name'] == name)
        if h.get('fault') and h['fault'] != best.get('fault'):
            out.append((h['fault'], WEIGHTS['tie'],
                        f"fits about as well as the best ({h['name']})"))
    if diag['verdict'] in ('burn rate offset only', 'ambiguous') and faulted:
        out.append((faulted[0]['fault'], WEIGHTS['runner_up'],
                    f"best of the faults, but not clearly supported ({faulted[0]['name']})"))
    br = best['faults'].get('burn_rate')
    if br is not None and abs(br - 1) >= BURN_RATE_OFFSET:
        out.append((f"burn_rate{'>' if br > 1 else '<'}", WEIGHTS['burn_rate'],
                    f"the fitted burn rate is x{br:.3f}"))
    seen, uniq = set(), []
    for tag, w, why in out:
        if tag not in seen:
            seen.add(tag)
            uniq.append((tag, w, why))
    return uniq


def residual_words(diag: dict, measured: dict) -> str:
    """The leftover difference between the measurement and the best fit,
    in words the unmodelled entries are written in."""
    best = diag['ranked'][0]
    words = []
    for key in ('pressure', 'thrust'):
        if measured.get(key) is None or not best.get(key):
            continue
        mt = np.asarray(measured['time'], float) + best['misfit']['shift']
        my = np.asarray(measured[key], float)
        st, sy = np.asarray(best['time'], float), np.asarray(best[key], float)
        t0, t1 = burn_window(mt, my)
        grid = np.linspace(t0, t1, 300)
        r = np.interp(grid, mt, my) - np.interp(grid, st, sy, left=0, right=0)
        scale = max(np.mean(np.interp(grid, mt, my)), 1e-9)
        k = int(np.argmax(np.abs(r)))
        where = 'early start' if k < 60 else ('late end' if k > 240 else 'mid burn')
        side = 'higher above rise' if r[k] > 0 else 'lower below drop'
        words += [key, where, side]
        if abs(r[k]) / scale > 0.3:
            words.append('sudden overpressure spike')
        first = r[:45]
        rest = r[45:]
        if len(rest) and np.std(np.diff(first)) > 2.5 * np.std(np.diff(rest)):
            words += ['oscillating', 'unstable start']
        f = np.interp(grid, mt, my)
        g = np.interp(grid, st, sy, left=0, right=0)
        rise_m = grid[int(np.argmax(f >= 0.8 * f.max()))] - t0
        rise_s = grid[int(np.argmax(g >= 0.8 * g.max()))] - t0
        if rise_m > 1.5 * rise_s + 0.05 * (t1 - t0):
            words += ['slow start', 'triangular', 'mountain', 'late ignition']
        if t1 < st[-1] * 0.9 and my[-1] < 0.1 * my.max():
            words += ['abrupt end', 'pressure drop']
    return ' '.join(words)


def advise(diag: dict, measured: dict = None, top_unmodelled: int = 2) -> dict:
    """{'items': [...], 'sources': {...}, 'residual': str}; each item is a
    knowledge base entry with the evidence that selected it."""
    entries, sources = load_kb()
    items = []
    for tag, w, why in evidence(diag):
        for e in entries:
            if tag in e.get('faults', []):
                items.append({'entry': e, 'score': w, 'why': why, 'route': 'fitted fault'})
    best = diag['ranked'][0]['misfit']['total']
    residual = ''
    if measured is not None and best > UNEXPLAINED:
        residual = residual_words(diag, measured)
        pool = [e for e in entries if not e.get('modelled', True)]
        scores = bm25(residual, [_entry_text(e) for e in pool])
        ranked = sorted(zip(scores, pool), key=lambda x: -x[0])
        for s, e in ranked[:top_unmodelled]:
            if s > 0:
                items.append({'entry': e, 'score': 0.3 * s / max(scores), 'route': 'unexplained',
                              'why': f"best fit still misses by {best:.1%}; leftover "
                                     f"difference reads: {residual}"})
    items.sort(key=lambda i: -i['score'])
    used = sorted({s for i in items for k in ('causes', 'checks', 'fixes')
                   for x in i['entry'].get(k, []) for s in x['src']})
    return {'items': items, 'sources': {s: sources[s] for s in used}, 'residual': residual}


def advice_md(adv: dict) -> str:
    if not adv['items']:
        return ('No failure mode to suggest: the firing is consistent with the design and a '
                'propellant burn rate close to the model.\n')
    ref = {s: i + 1 for i, s in enumerate(adv['sources'])}

    def cite(x):
        return ' ' + ''.join(f"[{ref[s]}]" for s in x['src'])
    out = []
    for it in adv['items']:
        e = it['entry']
        tag = '' if e.get('modelled', True) else ' (not simulated; suggested from what is left over)'
        out += [f"### {e['title']}{tag}", '', f"Why: {it['why']}. Signature: {e['signature']}", '']
        for k, head in (('causes', 'Possible causes'), ('checks', 'Check after the firing'),
                        ('fixes', 'Fixes')):
            if e.get(k):
                out.append(f"{head}:")
                out += [f"- {x['text']}{cite(x)}" for x in e[k]]
                out.append('')
    out.append('References:')
    for s, n in ref.items():
        src = adv['sources'][s]
        bits = [src.get('author'), src['title'], src.get('where'), str(src.get('year', '') or ''),
                src.get('url')]
        out.append(f"{n}. " + ', '.join(b for b in bits if b))
    return '\n'.join(out) + '\n'
