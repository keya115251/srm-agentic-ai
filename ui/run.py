"""
Starts the interface with its plain light theme, from any folder:

    .venv\\Scripts\\python.exe ui\\run.py

Extra arguments go to streamlit, e.g. ui\\run.py --server.port 8600.
"""
import os
import sys

from streamlit.web import cli

APP = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'app.py')

THEME = [
    '--theme.base', 'light',
    '--theme.primaryColor', '#C2410C',
    '--theme.backgroundColor', '#ffffff',
    '--theme.secondaryBackgroundColor', '#f6f6f4',
    '--theme.textColor', '#1B1F24',
    '--theme.font', 'sans serif',
    '--browser.gatherUsageStats', 'false',
    '--client.toolbarMode', 'minimal',
]

if __name__ == '__main__':
    sys.argv = ['streamlit', 'run', APP, *THEME, *sys.argv[1:]]
    sys.exit(cli.main())
