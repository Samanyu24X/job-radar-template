"""Gmail SMTP sending.

**Send only.** Nothing in this project reads mail: there is no IMAP, no mailbox access,
and no alert-email ingestion — see the hard rules in CLAUDE.md. This module exists purely
to put the morning digest in the inbox.

Auth is a Gmail App Password (`GMAIL_APP_PASSWORD`), which requires 2-Step Verification on
the account. A normal account password will not work for SMTP.
"""

from __future__ import annotations

import logging
import smtplib
import ssl
from dataclasses import dataclass
from email.message import EmailMessage
from email.utils import formataddr, formatdate, make_msgid

import certifi

from .config import Settings, env

logger = logging.getLogger(__name__)

SMTP_HOST = "smtp.gmail.com"
#: 587 with STARTTLS. 465 (implicit TLS) also works; 587 is the documented default and
#: is less likely to be blocked on a runner.
SMTP_PORT = 587


class MailerError(RuntimeError):
    """Sending failed. The message never names the password."""


@dataclass
class SendResult:
    to: str
    subject: str
    message_id: str
    bytes_sent: int


def build_message(
    *,
    settings: Settings,
    subject: str,
    html: str,
    text: str,
    to: str | None = None,
    from_addr: str | None = None,
) -> EmailMessage:
    """Build a multipart/alternative message.

    The plain-text part goes first and the HTML second, which is what the standard asks
    for: clients are meant to render the *last* part they understand.
    """
    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = formataddr(("Job Radar", from_addr or settings.email.from_))
    message["To"] = to or settings.email.to
    message["Date"] = formatdate(localtime=True)
    message["Message-ID"] = make_msgid(domain="jobradar.local")
    # Keeps a run of daily digests from collapsing into one Gmail thread.
    message["X-Entity-Ref-ID"] = make_msgid(domain="jobradar.local")
    message.set_content(text)
    message.add_alternative(html, subtype="html")
    return message


def send_email(
    *,
    settings: Settings,
    subject: str,
    html: str,
    text: str,
    to: str | None = None,
    timeout: float = 30.0,
) -> SendResult:
    """Send one message over Gmail SMTP.

    Raises `MailerError` with an actionable message. Credentials are never logged, and the
    app password is never included in an exception.
    """
    address = env("GMAIL_ADDRESS")
    password = env("GMAIL_APP_PASSWORD")
    if not address:
        raise MailerError(
            "GMAIL_ADDRESS is not set. Add it to .env locally, or as a repository secret "
            "in GitHub Actions."
        )
    if not password:
        raise MailerError(
            "GMAIL_APP_PASSWORD is not set. Create an App Password at "
            "https://myaccount.google.com/apppasswords (2-Step Verification must be on — "
            "your normal account password will not work for SMTP), then add it to .env "
            "or as a repository secret."
        )

    message = build_message(
        settings=settings, subject=subject, html=html, text=text, to=to,
        from_addr=address,
    )
    raw = message.as_bytes()

    try:
        # certifi's bundle, not the system store: python.org's macOS builds ship with no
        # CA bundle until 'Install Certificates.command' is run, which fails STARTTLS
        # with CERTIFICATE_VERIFY_FAILED. httpx already verifies against certifi, so the
        # job fetches worked while the mailer did not.
        context = ssl.create_default_context(cafile=certifi.where())
        with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=timeout) as smtp:
            smtp.ehlo()
            smtp.starttls(context=context)
            smtp.ehlo()
            smtp.login(address, password)
            smtp.send_message(message)
    except smtplib.SMTPAuthenticationError as exc:
        raise MailerError(
            "Gmail rejected the credentials. Check that GMAIL_APP_PASSWORD is an App "
            "Password (16 characters, not your account password) and that 2-Step "
            "Verification is enabled on the account. "
            f"Server said: {exc.smtp_code} {exc.smtp_error!r}"
        ) from exc
    except smtplib.SMTPException as exc:
        raise MailerError(f"SMTP error while sending: {type(exc).__name__}: {exc}") from exc
    except OSError as exc:
        # SSLCertVerificationError is an OSError, so it lands here too. Telling someone
        # with a working network to check it sends them the wrong way.
        if isinstance(exc, ssl.SSLCertVerificationError):
            hint = (
                "This is a TLS certificate problem, not a network one: the server's "
                "certificate could not be verified against the certifi CA bundle. Update "
                "certifi, and if a proxy or antivirus intercepts TLS on this network, "
                "trust its root certificate."
            )
        else:
            hint = "Check network access from this machine or runner."
        raise MailerError(f"Could not reach {SMTP_HOST}:{SMTP_PORT} — {exc}. {hint}") from exc

    logger.info("sent %r to %s", subject, message["To"])
    return SendResult(
        to=str(message["To"]),
        subject=subject,
        message_id=str(message["Message-ID"]),
        bytes_sent=len(raw),
    )


def send_test_email(settings: Settings, *, to: str | None = None) -> SendResult:
    """A minimal send, to prove the credentials and the route work before a real run."""
    html = (
        '<html><body style="font-family:-apple-system,Helvetica,Arial,sans-serif;">'
        '<h2 style="color:#111827;">Job Radar test email</h2>'
        '<p style="color:#374151;">If you are reading this, Gmail SMTP sending works: '
        "the app password is valid and the route is open.</p>"
        '<p style="color:#6b7280;font-size:13px;">Sent by <code>jobradar send-test</code>. '
        "Nothing else was sent, and nothing reads your mail — this project only ever "
        "sends.</p></body></html>"
    )
    text = (
        "Job Radar test email\n\n"
        "If you are reading this, Gmail SMTP sending works: the app password is valid "
        "and the route is open.\n\n"
        "Sent by `jobradar send-test`. Nothing reads your mail — this project only sends."
    )
    return send_email(
        settings=settings,
        subject="Job Radar — SMTP test",
        html=html,
        text=text,
        to=to,
    )
