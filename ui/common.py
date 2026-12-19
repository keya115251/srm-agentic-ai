"""
Shared pieces of the interface pages: paths, the openMotor lookup, saved
runs, plot styling and running a tool in its own process with a live log.
"""
import glob
import json
import os
import subprocess
import sys
import time

import plotly.graph_objects as go
import streamlit as st

UI_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(UI_DIR)
RUNS_DIR = os.path.join(UI_DIR, 'runs')
for _p in (UI_DIR, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Colours: ink for text and the main line, orange for the target or the
# measurement, slate for the second line, then muted extras.
INK = '#1B1F24'
ORANGE = '#C2410C'
SLATE = '#2E4756'
GREY = '#8A949C'
RULE = '#E4E6E8'
COLOURS = [SLATE, '#C2410C', '#5B8C5A', '#8E5B9E', '#B08A2E', '#3A8FA0', '#9C3D54',
           '#6B7A88', '#7A9A3A', '#A3592F']
PHASE_FILL = {'rising': 'rgba(91,140,90,0.10)', 'level': 'rgba(138,148,156,0.10)',
              'falling': 'rgba(194,65,12,0.08)'}

PLOT_CONFIG = {'displayModeBar': False}

CSS = """
<style>
  .block-container {padding-top: 3.2rem; max-width: 1280px;}
  h1 {font-size: 1.7rem !important; font-weight: 600 !important; color: #1B1F24;}
  h2 {font-size: 1.2rem !important; font-weight: 600 !important; margin-top: 1.6rem; color: #1B1F24;
      border-bottom: 1px solid #E4E6E8; padding-bottom: .3rem;}
  h3 {font-size: 1.02rem !important; font-weight: 600 !important; color: #2E4756; margin-top: 1.2rem;}
  [data-testid="stSidebar"] h2 {margin-top: .5rem; border: none;}
  .figs {display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));
         column-gap: 28px; row-gap: 10px; margin: .4rem 0 1rem 0;
         border-top: 1px solid #E4E6E8; border-bottom: 1px solid #E4E6E8; padding: .7rem 0;}
  .figs .l {font-size: .74rem; color: #6B7A88; text-transform: uppercase; letter-spacing: .04em;}
  .figs .v {font-size: 1.25rem; color: #1B1F24; font-variant-numeric: tabular-nums;}
  .figs .v.o {color: #C2410C;}
  .lede {font-size: 1.02rem; color: #1B1F24; margin: .2rem 0 .6rem 0;}
  .note {font-size: .85rem; color: #6B7A88;}
</style>
"""


def find_openmotor():
    """openMotor's motorlib is not vendored (README): use PYTHONPATH if it
    already has it, else $OPENMOTOR_DIR, else an openMotor clone next to this
    repo. Child processes (the matcher, the simulator) get the same path."""
    try:
        import motorlib  # noqa: F401
        return None
    except ImportError:
        pass
    for d in (os.environ.get('OPENMOTOR_DIR'), os.path.join(os.path.dirname(ROOT), 'openMotor')):
        if d and os.path.isdir(os.path.join(d, 'motorlib')):
            sys.path.insert(0, d)
            os.environ['PYTHONPATH'] = os.pathsep.join(
                [d] + [p for p in [os.environ.get('PYTHONPATH')] if p])
            return d
    return None


def figures(items):
    """A row of label/value figures on a thin grid, no boxes. items =
    [(label, value text, highlight bool), ...]."""
    cells = ''.join(f"<div><div class='l'>{l}</div><div class='v{' o' if h else ''}'>{v}</div></div>"
                    for l, v, *rest in items for h in [bool(rest and rest[0])])
    st.markdown(f"<div class='figs'>{cells}</div>", unsafe_allow_html=True)


def base_layout(fig, ytitle, height=380, xtitle='Time (s)'):
    fig.update_layout(template='simple_white', height=height,
                      margin=dict(l=60, r=20, t=36, b=46),
                      xaxis_title=xtitle, yaxis_title=ytitle,
                      legend=dict(orientation='h', y=1.0, yanchor='bottom', x=0),
                      font=dict(size=12.5, color=INK))
    fig.update_xaxes(showgrid=True, gridcolor='#EEEEEE')
    fig.update_yaxes(showgrid=True, gridcolor='#EEEEEE')
    return fig


def show(fig, container=st):
    container.plotly_chart(fig, use_container_width=True, config=PLOT_CONFIG)


# ---------- saved matcher runs ----------

def list_runs():
    """Matcher runs, newest first."""
    if not os.path.isdir(RUNS_DIR):
        return []
    return sorted((d for d in os.listdir(RUNS_DIR)
                   if os.path.exists(os.path.join(RUNS_DIR, d, 'settings.json'))), reverse=True)


def run_label(run_id):
    from datetime import datetime
    try:
        when = datetime.strptime(run_id, '%Y%m%d-%H%M%S')
    except ValueError:
        return run_id
    try:
        with open(os.path.join(RUNS_DIR, run_id, 'settings.json')) as f:
            target = json.load(f).get('target', '')
    except (OSError, ValueError):
        target = ''
    return f"{when:%d %b %H:%M}  {target}"


def load_results(run_id):
    path = os.path.join(RUNS_DIR, run_id, 'results.json')
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def designs_of(results):
    """The best eligible design per grain type and stack, preferring the
    buildable version when there is one (as explain.py and the matcher's
    final pick do). Returns {name: result}."""
    picks, built = {}, {}
    for r in results:
        if 'match' not in r or r.get('penalty', 0) > 0:
            continue
        pool = built if r.get('stage') == 'buildable' else picks
        cur = pool.get(r['grain'])
        if cur is None or r['match']['match_error'] < cur['match']['match_error']:
            pool[r['grain']] = r
    picks.update(built)
    return dict(sorted(picks.items(), key=lambda kv: kv[1]['match']['match_error']))


def read_curve_csv(path_or_file):
    import pandas as pd
    df = pd.read_csv(path_or_file)
    df.columns = [c.strip().lower().split('(')[0].strip() for c in df.columns]
    return df


def slug(text):
    return ''.join(c if c.isalnum() else '_' for c in text).strip('_')[:60] or 'design'


# ---------- running a tool ----------

def run_logged(cmd, log_path, box, tail=30, env=None):
    """Runs cmd from the repository root, streaming its output to log_path
    and the last lines of it into box. Returns the exit code."""
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, 'w') as log:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                env={**os.environ, 'PYTHONUNBUFFERED': '1', **(env or {})})
        while proc.poll() is None:
            time.sleep(0.7)
            with open(log_path, errors='replace') as f:
                box.code(''.join(f.readlines()[-tail:]) or 'starting...', language=None)
    with open(log_path, errors='replace') as f:
        box.code(''.join(f.readlines()[-tail:]), language=None)
    return proc.returncode


def newest(pattern):
    hits = glob.glob(pattern, recursive=True)
    return max(hits, key=os.path.getmtime) if hits else None
