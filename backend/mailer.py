"""
Sending email. The rest of the site only uses configured() and send().

    gmail   The Gmail API, over HTTPS because Hugging Face Spaces block the
            usual email ports. Needs GOOGLE_CLIENT_ID, GOOGLE_CLIENT_SECRET,
            GMAIL_SENDER and GMAIL_REFRESH_TOKEN (python -m backend.gmail_setup).
    outbox  MAIL_OUTBOX=1 writes each email to data/outbox instead, to try
            the site without sending anything.

The Gmail permission asked for is "send" only: it cannot read any inbox.
"""

import base64
import logging
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from email.message import EmailMessage
from typing import Any, Dict

import requests

logger = logging.getLogger(__name__)

OUTBOX = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "outbox"
)
TOKEN_URL = "https://oauth2.googleapis.com/token"
SEND_URL = "https://gmail.googleapis.com/gmail/v1/users/me/messages/send"
TIMEOUT_SECONDS = 15

GMAIL_VARIABLES = (
    "GOOGLE_CLIENT_ID", "GOOGLE_CLIENT_SECRET", "GMAIL_SENDER", "GMAIL_REFRESH_TOKEN",
)

_token_lock = threading.Lock()
_token: Dict[str, Any] = {"value": "", "expires": 0.0}
_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mail")


class MailError(Exception):
    """
    The email was not sent. retry is False when trying again could send it
    twice, or cannot help.
    """

    def __init__(self, message: str, retry: bool = True) -> None:
        super().__init__(message)
        self.retry = retry


def provider() -> str:
    if os.environ.get("MAIL_OUTBOX") == "1":
        return "outbox"

    if all(os.environ.get(name) for name in GMAIL_VARIABLES):
        return "gmail"

    return ""


def configured() -> bool:
    return bool(provider())


def build(to: str, subject: str, text: str, html: str,
          unsubscribe: str = "") -> EmailMessage:
    message = EmailMessage()
    message["To"] = to
    message["From"] = f"NewsSphere <{os.environ.get('GMAIL_SENDER', 'newssphere@localhost')}>"
    message["Subject"] = " ".join(subject.split())

    if unsubscribe:
        message["List-Unsubscribe"] = f"<{unsubscribe}>"
        message["List-Unsubscribe-Post"] = "List-Unsubscribe=One-Click"

    message.set_content(text)
    message.add_alternative(html, subtype="html")

    return message


def send(message: EmailMessage) -> None:
    """Send now. Raises MailError."""

    chosen = provider()

    if chosen == "outbox":
        os.makedirs(OUTBOX, exist_ok=True)
        name = f"{time.time_ns()}-{uuid.uuid4().hex[:6]}.eml"

        with open(os.path.join(OUTBOX, name), "wb") as f:
            f.write(message.as_bytes())
    elif chosen == "gmail":
        _send_gmail(message)
    else:
        raise MailError("Email is not set up on this site.", retry=False)


def send_later(message: EmailMessage) -> None:
    """
    Send in the background, so a page neither waits for Gmail nor shows by
    its speed whether an email was sent.
    """

    def run() -> None:
        try:
            send(message)
        except Exception as error:
            logger.error("Email not sent: %s", error)

    _worker.submit(run)


def _access_token() -> str:
    with _token_lock:
        if time.time() < _token["expires"]:
            return str(_token["value"])

        try:
            response = requests.post(TOKEN_URL, timeout=TIMEOUT_SECONDS, data={
                "grant_type": "refresh_token",
                "client_id": os.environ["GOOGLE_CLIENT_ID"],
                "client_secret": os.environ["GOOGLE_CLIENT_SECRET"],
                "refresh_token": os.environ["GMAIL_REFRESH_TOKEN"],
            })
        except requests.RequestException as error:
            raise MailError(f"Google could not be reached: {type(error).__name__}")

        if response.status_code != 200:
            # invalid_grant: the permission expired or was withdrawn.
            raise MailError(
                f"Google refused the Gmail permission (status {response.status_code}). "
                "Run python -m backend.gmail_setup again.",
                retry=response.status_code >= 500,
            )

        answer = response.json()
        _token["value"] = answer["access_token"]
        _token["expires"] = time.time() + int(answer.get("expires_in", 3600)) - 60

        return str(_token["value"])


def _send_gmail(message: EmailMessage) -> None:
    raw = base64.urlsafe_b64encode(message.as_bytes()).decode("ascii")

    for attempt in range(2):
        token = _access_token()

        try:
            response = requests.post(
                SEND_URL, json={"raw": raw}, timeout=TIMEOUT_SECONDS,
                headers={"Authorization": f"Bearer {token}"},
            )
        except requests.ConnectTimeout:
            raise MailError("Gmail could not be reached.")
        except requests.RequestException as error:
            # Gmail may have accepted it before the connection broke.
            raise MailError(f"Gmail did not answer: {type(error).__name__}", retry=False)

        if response.status_code == 401 and attempt == 0:
            with _token_lock:
                _token["expires"] = 0.0
            continue

        break

    if response.status_code >= 300:
        raise MailError(
            f"Gmail refused the email (status {response.status_code}).",
            retry=response.status_code in (403, 429) or response.status_code >= 500,
        )
