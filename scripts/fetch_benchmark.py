"""
Builds the curve-matching benchmark: published thrust curves from
ThrustCurve.org across motor classes F to N, so the matcher is judged on how
well it covers curves in general and not on any single motor.

Selection is mechanical, so nobody picks curves the model happens to be good
at: for each class, every solid motor (single use or reload, no hybrids) with
certification data is sorted by total impulse, and the ones at the 20th, 50th
and 80th percentile are taken. That gives 27 curves of whatever shapes those
motors have. All of them are APCP or other commercial propellants, which the
simulator does not have; the benchmark measures how close a KNSB design can
get, and features such as ignition spikes from erosive burning cannot be
reproduced (openMotor does not model erosive burning).

Writes data/benchmark/<class>_<manufacturer>_<designation>.csv (time,thrust)
and data/benchmark/index.json with each motor's ThrustCurve id, source and
license. Rerunning refetches.

Usage:
    python scripts/fetch_benchmark.py [--per-class 3]
"""
import argparse
import csv
import json
import os
import re
import ssl
import time
import urllib.error
import urllib.request

try:  # certifi's CA bundle, when present, is often newer than Python's own
    import certifi
    _SSL = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    _SSL = ssl.create_default_context()

API = 'https://www.thrustcurve.org/api/v1'
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'data', 'benchmark')
CLASSES = 'FGHIJKLMN'


def post(endpoint: str, body: dict) -> dict:
    """POST to the ThrustCurve API, at most one request a second, backing
    off on HTTP 429 (rate limited)."""
    req = urllib.request.Request(f'{API}/{endpoint}', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json',
                                          'User-Agent': 'srm-agentic-ai benchmark'})
    for attempt in range(6):
        time.sleep(1.0)
        try:
            with urllib.request.urlopen(req, timeout=60, context=_SSL) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == 5:
                raise
            time.sleep(10 * 2 ** attempt)


def pick(motors: list, per_class: int) -> list:
    motors = sorted(motors, key=lambda m: (m['totImpulseNs'], m['motorId']))
    qs = [(i + 1) / (per_class + 1) for i in range(per_class)]
    if per_class == 3:
        qs = [0.2, 0.5, 0.8]
    idx = sorted({min(len(motors) - 1, round(q * (len(motors) - 1))) for q in qs})
    return [motors[i] for i in idx]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--per-class', type=int, default=3)
    args = parser.parse_args()
    os.makedirs(OUT, exist_ok=True)
    index = []
    for cls in CLASSES:
        found = post('search.json', {'impulseClass': cls, 'maxResults': 1000})['results']
        solids = [m for m in found if m.get('type') in ('SU', 'reload') and m.get('dataFiles')]
        for m in pick(solids, args.per_class):
            files = post('download.json', {'motorIds': [m['motorId']], 'format': 'RASP',
                                           'data': 'samples'})['results']
            files = [f for f in files if f.get('samples')]
            if not files:
                continue
            f = next((f for f in files if f.get('source') == 'cert'), files[0])
            samples = f['samples']
            if samples[0]['time'] > 0:
                samples = [{'time': 0.0, 'thrust': 0.0}] + samples
            name = re.sub(r'[^A-Za-z0-9-]+', '-',
                          f"{cls}_{m['manufacturerAbbrev']}_{m['designation']}").strip('-')
            path = os.path.join(OUT, name + '.csv')
            with open(path, 'w', newline='') as fh:
                w = csv.writer(fh)
                w.writerow(['time', 'thrust'])
                w.writerows((s['time'], s['thrust']) for s in samples)
            index.append({'file': name + '.csv', 'class': cls,
                          'manufacturer': m['manufacturer'], 'designation': m['designation'],
                          'diameter_mm': m['diameter'], 'length_mm': m['length'],
                          'total_impulse': m['totImpulseNs'], 'burn_time': m['burnTimeS'],
                          'propellant': m.get('propInfo'), 'motorId': m['motorId'],
                          'simfileId': f['simfileId'], 'source': f.get('source'),
                          'license': f.get('license'),
                          'url': f"https://www.thrustcurve.org/motors/"
                                 f"{m['manufacturerAbbrev']}/{m['designation']}/"})
            print(f"  {cls}: {m['manufacturerAbbrev']} {m['designation']} "
                  f"{m['totImpulseNs']:.0f} Ns, {m['burnTimeS']} s ({f.get('source')})")
    with open(os.path.join(OUT, 'index.json'), 'w') as fh:
        json.dump(index, fh, indent=1)
    print(f"Wrote {len(index)} curves to {OUT}")


if __name__ == '__main__':
    main()
