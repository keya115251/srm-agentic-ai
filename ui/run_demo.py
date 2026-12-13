"""
Starts the demo interface (dummy data, dark theme):

    .venv\\Scripts\\python.exe ui\\run_demo.py

Extra arguments go to streamlit, e.g. ui\\run_demo.py --server.port 8600.
"""
import os
import sys

from streamlit.web import cli

APP = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'demo.py')

THEME = [
    '--theme.base', 'dark',
    '--theme.primaryColor', '#6fe3ff',
    '--theme.backgroundColor', '#05070d',
    '--theme.secondaryBackgroundColor', '#0d1220',
    '--theme.textColor', '#d7e3f4',
    '--browser.gatherUsageStats', 'false',
    '--client.toolbarMode', 'minimal',
]

if __name__ == '__main__':
    sys.argv = ['streamlit', 'run', APP, *THEME, *sys.argv[1:]]
    sys.exit(cli.main())
