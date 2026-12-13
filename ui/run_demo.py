"""
Opens the demo (ui/demo.html, dummy data) in the default browser:

    .venv\\Scripts\\python.exe ui\\run_demo.py

The page is a single file; double-clicking demo.html works too. It loads
three.js, KaTeX and its fonts from the web, so it needs an internet connection.
"""
import os
import pathlib
import webbrowser

if __name__ == '__main__':
    page = pathlib.Path(os.path.dirname(os.path.abspath(__file__)), 'demo.html')
    webbrowser.open(page.as_uri())
