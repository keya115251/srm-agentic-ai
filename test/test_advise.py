"""
Checks of the failure-mode knowledge base and retrieval
(diagnostic_agent/knowledge/, diagnostic_agent/advise.py): every line is
cited with a known source, every simulated fault has an entry, and
retrieval picks the right entries from a diagnosis and from a leftover
misfit. No simulator needed.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from diagnostic_agent.advise import advice_md, advise, bm25, evidence, load_kb
from diagnostic_agent.faults import FAULTS


def test_every_line_is_cited_with_a_known_source():
    entries, sources = load_kb()
    ids = [e['id'] for e in entries]
    assert len(ids) == len(set(ids))
    for e in entries:
        assert e['title'] and e['signature']
        for k in ('causes', 'checks', 'fixes'):
            assert e[k], f"{e['id']} has no {k}"
            for x in e[k]:
                assert x['src'] and all(s in sources for s in x['src']), (e['id'], x)


def test_every_simulated_fault_has_an_entry():
    entries, _ = load_kb()
    tags = {t for e in entries for t in e['faults']}
    for f in FAULTS:
        if f == 'burn_rate':
            assert {'burn_rate<', 'burn_rate>'} <= tags
        else:
            assert f in tags, f


def _hyp(name, fault, faults, total, t=None, thrust=None):
    return {'name': name, 'fault': fault, 'faults': faults,
            'misfit': {'total': total, 'shift': 0.0}, 'time': t, 'thrust': thrust,
            'pressure': None}


def test_evidence_from_a_clear_diagnosis():
    diag = {'verdict': 'throat_erosion', 'ties': [], 'ranked': [
        _hyp('burn rate + throat', 'throat_erosion', {'burn_rate': 0.95, 'throat_erosion': 1e-10},
             0.02),
        _hyp('burn rate only', None, {'burn_rate': 0.94}, 0.1)]}
    tags = [t for t, _, _ in evidence(diag)]
    assert tags == ['throat_erosion', 'burn_rate<']
    adv = advise(diag)
    assert [i['entry']['id'] for i in adv['items']] == ['throat_erosion', 'slow_propellant']
    assert 'References:' in advice_md(adv)


def test_no_fault_and_no_offset_gives_no_items():
    diag = {'verdict': 'burn rate offset only', 'ties': [], 'ranked': [
        _hyp('burn rate only', None, {'burn_rate': 1.005}, 0.012)]}
    assert advise(diag)['items'] == []


def test_leftover_triangle_points_to_late_face_ignition():
    t = np.linspace(0, 2, 400)
    flat = np.where((t > 0.02) & (t < 1.9), 1000.0, 0.0)
    tri = np.where(t < 1.0, 1300 * t, np.maximum(1300 * (1.9 - t) / 0.9, 0)) * (t < 1.9)
    diag = {'verdict': 'burn rate offset only', 'ties': [], 'ranked': [
        _hyp('burn rate only', None, {'burn_rate': 1.0}, 0.25, t.tolist(), flat.tolist())]}
    adv = advise(diag, {'time': t, 'thrust': tri, 'pressure': None})
    unexplained = [i['entry']['id'] for i in adv['items'] if i['route'] == 'unexplained']
    assert unexplained[0] == 'delayed_face_ignition'


def test_bm25_prefers_matching_doc():
    s = bm25('slow start triangular', ['a slow triangular start', 'nozzle throat erosion'])
    assert s[0] > s[1] == 0
