"""
Runs the real simulator once on a design the matcher picked and prints its
time, thrust, pressure and Kn curves as JSON. Called by the interface in a
separate process so a slow or failing simulation never takes the page down.

Usage:
    python ui/simulate_design.py <grain or stack name> <params.json>
"""
import json
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

warnings.filterwarnings('ignore')


def simulate(name: str, params: dict):
    if 'segments' in params:
        from simulator_bridge.stack_motor import run_stack_sim
        return run_stack_sim(params)
    if name == 'BATES':
        from simulator_bridge.bates_motor import run_bates_sim as run
    elif name == 'Finocyl':
        from simulator_bridge.finocyl_motor import run_finocyl_sim as run
    elif name == 'Hybrid':
        from simulator_bridge.hybrid_motor import run_hybrid_sim as run
    elif name == 'Star':
        from simulator_bridge.star_motor import run_star_sim as run
    else:
        raise ValueError(f'unknown grain {name!r}')
    return run(params)


def main():
    name, path = sys.argv[1], sys.argv[2]
    with open(path) as f:
        params = json.load(f)
    sim = simulate(name, params)
    print(json.dumps({k: list(map(float, sim[k])) for k in ('time', 'thrust', 'pressure', 'kn')}
                     | {'alerts': list(sim['alerts'])}))


if __name__ == '__main__':
    main()
