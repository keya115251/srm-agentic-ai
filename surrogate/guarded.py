"""
Shared predict() for the four grain surrogates: size scaling, range guard
and simulator fallback.

The surrogates are trained on sweeps at 60-100 mm grain diameter. A design
of any other size is first scaled into that range (simulator_bridge/
scaling.py: motor curves are exactly self-similar), predicted there, and the
outputs are scaled back (impulse by s^3, thrust by s^2, pressure and Kn
unchanged). The range guard then judges the design's shape, not its size:
it checks the scaled design against the training ranges of every raw input
and physics feature. Among the scalings that put the diameter inside the
training range, the first one that also puts every other value inside it is
used: the design's own size if it is a training size, otherwise the
middle of the range, then its low and high ends.

Outside the ranges, fallback=True runs the real simulator at the design's
own size, as before.
"""
import numpy as np

from simulator_bridge.scaling import scale_outputs, scale_params


def _candidate_scales(diameter: float, lo: float, hi: float):
    # A design already inside the training sizes is predicted at its own
    # size, where the model is most accurate (on the BATES holdout, 1.8%
    # mean impulse error vs 2.5% when every design is moved to the middle).
    # Any other design goes to the middle first, so every copy of one shape
    # outside the training sizes lands on the same scaled design and the
    # predictions are exactly consistent (impulse ratio s^3).
    if lo <= diameter <= hi:
        yield 1.0
    for d in ((lo + hi) / 2, lo, hi):
        yield d / diameter


def guarded_predict(d: dict, params: dict, fallback: bool, check_range, simulate) -> dict:
    """d: a loaded surrogate dict; check_range(params, bounds, features) ->
    {name: (value, (min, max))}; simulate(params) -> run_*_sim() summary."""
    lo, hi = d['bounds']['diameter']
    best = None
    for s in _candidate_scales(params['diameter'], lo, hi):
        scaled = scale_params(params, s)
        out_of_range = check_range(scaled, d['bounds'], d['features'])
        if best is None or len(out_of_range) < len(best[2]):
            best = (s, scaled, out_of_range)
        if not out_of_range:
            break
    s, scaled, out_of_range = best
    # Reported in the design's own units: only the diameter itself is ever
    # out of range at its own size, and scaling takes care of that.
    result = {'in_range': not out_of_range, 'out_of_range': out_of_range, 'scale': s}

    if out_of_range and fallback:
        summary = simulate(params)
        result.update({t: summary[t] for t in d['targets']})
        result['alerts'] = summary['alerts']
        result['source'] = 'simulator'
        return result

    x = np.array([[scaled.get(f, 0) if f == 'inhibitedEnds' else scaled[f]
                    for f in d['features']]], dtype=float)
    pred = {t: float(m.predict(x)[0]) for t, m in d['models'].items()}
    result.update(scale_outputs(pred, 1 / s))
    result['source'] = 'surrogate'
    return result
