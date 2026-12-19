"""
Serve the site as production does (one process, 8 threads) on Windows,
where gunicorn does not run. For load tests only.

    python -m loadtest.serve
"""

import os

from waitress import serve

from backend.app import app

if __name__ == "__main__":
    serve(app, host="127.0.0.1", port=int(os.environ.get("PORT", 7860)), threads=8,
          connection_limit=200)
