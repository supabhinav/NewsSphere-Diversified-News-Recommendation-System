"""
Give NewsSphere permission to send email from one Gmail account. Run once,
on your own computer:

    python -m backend.gmail_setup

It opens Google in the browser and saves GMAIL_REFRESH_TOKEN and
GMAIL_SENDER in .env, which Git ignores. The token is not printed. The
OAuth client needs http://127.0.0.1:8765/ among its redirect addresses.
"""

import os
import secrets
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlencode, urlparse

import requests

from . import assistant, google_login, mailer

PORT = 8765
REDIRECT = f"http://127.0.0.1:{PORT}/"
SCOPE = "https://www.googleapis.com/auth/gmail.send"


def save_env(values, path=assistant.ENV_PATH):
    """Set NAME=value lines in .env and keep all the others."""

    lines = []

    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            lines = [
                line for line in f.read().splitlines()
                if line.split("=", 1)[0].strip() not in values
            ]

    lines += [f"{name}={value}" for name, value in values.items()]

    with open(path + ".tmp", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    os.replace(path + ".tmp", path)


def wait_for_code(state):
    answer = {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            query = parse_qs(urlparse(self.path).query)

            if query.get("state") == [state]:
                answer.update({name: values[0] for name, values in query.items()})

            self.send_response(200 if answer else 404)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(b"You can close this page and return to the terminal.")

        def log_message(self, *args):
            pass  # The address contains the code.

    with HTTPServer(("127.0.0.1", PORT), Handler) as server:
        while not answer:
            server.handle_request()

    return answer.get("code")


def main():
    assistant.load_local_env()

    if not google_login.configured():
        raise SystemExit("First put GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET in .env.")

    sender = input("Gmail address to send from: ").strip()
    state = secrets.token_urlsafe(24)
    address = google_login.AUTHORIZE_URL + "?" + urlencode({
        "client_id": os.environ["GOOGLE_CLIENT_ID"], "redirect_uri": REDIRECT,
        "response_type": "code", "scope": SCOPE, "state": state,
        "access_type": "offline", "prompt": "consent", "login_hint": sender,
    })
    print("Opening Google. If no page opens, go to:\n" + address)
    webbrowser.open(address)
    code = wait_for_code(state)

    if not code:
        raise SystemExit("Permission was not given.")

    response = requests.post(mailer.TOKEN_URL, timeout=mailer.TIMEOUT_SECONDS, data={
        "grant_type": "authorization_code", "code": code, "redirect_uri": REDIRECT,
        "client_id": os.environ["GOOGLE_CLIENT_ID"],
        "client_secret": os.environ["GOOGLE_CLIENT_SECRET"],
    })
    token = response.json().get("refresh_token") if response.status_code == 200 else None

    if not token:
        raise SystemExit(f"Google gave no lasting permission (status {response.status_code}).")

    save_env({"GMAIL_SENDER": sender, "GMAIL_REFRESH_TOKEN": token})
    print("Saved in .env. Restart the site to send email.")


if __name__ == "__main__":
    main()
