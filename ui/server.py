"""
The design tool: ui/tool.html (the poster demo's look) on the real
simulator, matcher, explainer and diagnoser. Plain standard-library HTTP
server; the tools run as their own processes (ui/tool_api.py).

    python ui/server.py            then open http://localhost:8600
    python ui/server.py --port 8700 --no-browser

openMotor is found on PYTHONPATH, then OPENMOTOR_DIR, then an openMotor
clone next to this repository.
"""
import argparse
import json
import os
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

UI_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, UI_DIR)

ROOT = os.path.dirname(UI_DIR)


def find_openmotor():
    """motorlib from PYTHONPATH, else $OPENMOTOR_DIR, else an openMotor clone
    next to this repository (same lookup as the Streamlit pages)."""
    try:
        import motorlib  # noqa: F401
        return
    except ImportError:
        pass
    for d in (os.environ.get('OPENMOTOR_DIR'), os.path.join(os.path.dirname(ROOT), 'openMotor')):
        if d and os.path.isdir(os.path.join(d, 'motorlib')):
            sys.path.insert(0, d)
            os.environ['PYTHONPATH'] = os.pathsep.join([d] + [p for p in [os.environ.get('PYTHONPATH')] if p])
            return


find_openmotor()

import tool_api as api  # noqa: E402

PAGE = os.path.join(UI_DIR, 'tool.html')


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # quiet
        pass

    def _send(self, code, body, ctype='application/json'):
        data = body if isinstance(body, bytes) else json.dumps(body, default=float).encode()
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlparse(self.path).path
        try:
            if path in ('/', '/index.html', '/tool.html'):
                with open(PAGE, 'rb') as f:
                    page = f.read().replace(b'/*SERVED*/', b'window.SERVED = 1;', 1)
                return self._send(200, page, 'text/html; charset=utf-8')
            if path == '/api/runs':
                return self._send(200, api.list_runs())
            if path.startswith('/api/run/'):
                return self._send(200, api.load_run(os.path.basename(path)))
            if path.startswith('/api/job/'):
                return self._send(200, api.job_status(os.path.basename(path)))
            return self._send(404, {'error': 'not found'})
        except Exception as e:
            return self._send(500, {'error': f'{type(e).__name__}: {e}'})

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.end_headers()

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            n = int(self.headers.get('Content-Length') or 0)
            req = json.loads(self.rfile.read(n) or b'{}')
            if path == '/api/match':
                return self._send(200, {'job': api.start_match(req)})
            if path == '/api/explain':
                return self._send(200, api.start_explain(req))
            if path == '/api/diagnose':
                return self._send(200, api.start_diagnose(req))
            return self._send(404, {'error': 'not found'})
        except Exception as e:
            return self._send(500, {'error': f'{type(e).__name__}: {e}'})


def main():
    ap = argparse.ArgumentParser(description='SRM design tool (ui/tool.html on the real tools)')
    ap.add_argument('--port', type=int, default=8600)
    ap.add_argument('--no-browser', action='store_true')
    args = ap.parse_args()
    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    url = f'http://localhost:{args.port}'
    print(f'SRM design tool at {url} (Ctrl+C to stop)')
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
