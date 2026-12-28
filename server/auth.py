"""Real User Authentication & Gmail SMTP OTP Engine for Navin AI.

Features:
- SQLite persistent storage (users, hashed OTPs, hashed session tokens)
- PBKDF2-HMAC-SHA256 password hashing (120,000 iterations + per-user random salt)
- Real Gmail SMTP OTP delivery via smtp.gmail.com:465 (SSL) using GMAIL_USER & GMAIL_APP_PASSWORD
- Strictly honest: if SMTP env vars are missing, refuses to fake real Gmail delivery
  (unless explicit NAVIN_DEV_OTP_PREVIEW=1 is enabled for local development testing).
- Supports: Sign Up (Name, Username, Gmail, Password, Confirm Password),
  Gmail OTP Verification, Login (Username or Gmail + Password),
  Forgot Password via OTP, Session check, and Logout.
"""

import hashlib
import hmac
import os
import re
import secrets
import smtplib
import sqlite3
import time
from email.message import EmailMessage
from pathlib import Path
from typing import Optional, Tuple

from config import BASE_DIR

DB_PATH = BASE_DIR / "server" / "navin_users.db"
OTP_TTL_SECONDS = 300  # 5 minutes
SESSION_TTL_SECONDS = 7 * 24 * 3600  # 7 days
MAX_OTP_ATTEMPTS = 5
PBKDF2_ITERS = 120_000

USERNAME_RE = re.compile(r"^[a-zA-Z0-9_]{3,24}$")
EMAIL_RE = re.compile(r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$")


def _hash_secret(value: str, salt: Optional[str] = None) -> Tuple[str, str]:
    if salt is None:
        salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac(
        "sha256", value.encode("utf-8"), salt.encode("utf-8"), PBKDF2_ITERS
    ).hex()
    return dk, salt


def _verify_secret(value: str, expected_hash: str, salt: str) -> bool:
    actual, _ = _hash_secret(value, salt)
    return hmac.compare_digest(actual, expected_hash)


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def is_smtp_configured() -> bool:
    return bool(os.environ.get("GMAIL_USER", "").strip() and os.environ.get("GMAIL_APP_PASSWORD", "").strip())


def send_gmail_otp(to_email: str, otp_code: str, name: str = "User", purpose: str = "signup") -> Tuple[bool, str]:
    """Send a real 6-digit OTP email through Gmail SMTP SSL."""
    gmail_user = os.environ.get("GMAIL_USER", "").strip()
    gmail_pass = os.environ.get("GMAIL_APP_PASSWORD", "").strip()
    if not gmail_user or not gmail_pass:
        return (
            False,
            "Gmail SMTP is not configured on this server. Set GMAIL_USER and GMAIL_APP_PASSWORD to send real OTP emails.",
        )

    subject = (
        "Navin AI — Your Gmail Verification OTP"
        if purpose == "signup"
        else "Navin AI — Password Reset OTP"
    )
    plain = (
        f"Namaste {name},\n\n"
        f"Your Navin AI OTP code is: {otp_code}\n\n"
        f"This code expires in 5 minutes. Do not share this code with anyone.\n\n"
        f"— Navin AI Security Team"
    )
    html_body = f"""
    <div style="font-family:Inter,Arial,sans-serif;background:#0f1210;color:#f1f3ee;padding:32px;border-radius:14px;max-width:460px;margin:0 auto;">
      <div style="font-size:20px;font-weight:700;color:#e8a838;margin-bottom:10px;">Navin AI</div>
      <p style="font-size:15px;margin:0 0 14px;">Namaste <strong>{name}</strong>,</p>
      <p style="font-size:14px;color:#b2bdb4;margin:0 0 18px;">
        Your 6-digit verification OTP is below. It is valid for <strong>5 minutes</strong>.
      </p>
      <div style="background:#171c18;border:1px solid #2d3830;border-radius:10px;padding:18px;text-align:center;font-size:30px;font-weight:700;letter-spacing:8px;color:#f1f3ee;">
        {otp_code}
      </div>
      <p style="font-size:12px;color:#7e8a81;margin-top:18px;">
        Never share this OTP with anyone. If you did not request this, you can safely ignore this email.
      </p>
    </div>
    """

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = f"Navin AI <{gmail_user}>"
    msg["To"] = to_email
    msg.set_content(plain)
    msg.add_alternative(html_body, subtype="html")

    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=15) as server:
            server.login(gmail_user, gmail_pass)
            server.send_message(msg)
        return True, "Real OTP sent to your Gmail inbox."
    except Exception as exc:
        return False, f"Gmail SMTP send failed: {exc}"


class NavinAuthManager:
    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    username TEXT NOT NULL UNIQUE,
                    email TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    salt TEXT NOT NULL,
                    verified INTEGER NOT NULL DEFAULT 0,
                    created_at INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS otps (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    email TEXT NOT NULL,
                    purpose TEXT NOT NULL,
                    otp_hash TEXT NOT NULL,
                    salt TEXT NOT NULL,
                    expires_at INTEGER NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    used INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    token_hash TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    expires_at INTEGER NOT NULL,
                    created_at INTEGER NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id)
                );
                """
            )

    def _issue_otp(self, email: str, name: str, purpose: str) -> dict:
        otp_code = f"{secrets.randbelow(900000) + 100000}"
        otp_hash, salt = _hash_secret(otp_code)
        now = int(time.time())
        with self._conn() as conn:
            # Invalidate previous unused OTPs for this email & purpose
            conn.execute(
                "UPDATE otps SET used = 1 WHERE email = ? AND purpose = ? AND used = 0",
                (email, purpose),
            )
            conn.execute(
                "INSERT INTO otps (email, purpose, otp_hash, salt, expires_at, attempts, used) VALUES (?, ?, ?, ?, ?, 0, 0)",
                (email, purpose, otp_hash, salt, now + OTP_TTL_SECONDS),
            )

        sent, msg = send_gmail_otp(email, otp_code, name=name, purpose=purpose)
        result = {
            "email": email,
            "purpose": purpose,
            "smtp_configured": is_smtp_configured(),
            "email_sent": sent,
            "expires_in_sec": OTP_TTL_SECONDS,
            "message": msg,
        }
        # Strictly opt-in dev preview flag (never enabled by default)
        if not sent and os.environ.get("NAVIN_DEV_OTP_PREVIEW", "") == "1":
            result["dev_preview_otp"] = otp_code
        return result

    def signup(self, name: str, username: str, email: str, password: str, confirm_password: str) -> Tuple[bool, dict]:
        name = name.strip()
        username = username.strip().lstrip("@")
        email = email.strip().lower()

        if len(name) < 2:
            return False, {"detail": "Please enter your full name (at least 2 characters)."}
        if not USERNAME_RE.match(username):
            return False, {"detail": "Username must be 3–24 characters (letters, numbers, underscore only)."}
        if not EMAIL_RE.match(email):
            return False, {"detail": "Please enter a valid Gmail address."}
        if len(password) < 6:
            return False, {"detail": "Password must be at least 6 characters long."}
        if password != confirm_password:
            return False, {"detail": "Password and Confirm Password do not match."}

        pw_hash, salt = _hash_secret(password)
        now = int(time.time())

        with self._conn() as conn:
            existing_user = conn.execute(
                "SELECT id, username, email, verified FROM users WHERE lower(username) = lower(?) OR email = ?",
                (username, email),
            ).fetchone()
            if existing_user:
                if existing_user["verified"] == 1:
                    if existing_user["email"] == email:
                        return False, {"detail": "This Gmail is already registered. Please log in."}
                    return False, {"detail": "This username is already taken. Choose another username."}
                # Update unverified account so user can retry signup cleanly
                conn.execute(
                    "UPDATE users SET name = ?, username = ?, email = ?, password_hash = ?, salt = ? WHERE id = ?",
                    (name, username, email, pw_hash, salt, existing_user["id"]),
                )
            else:
                conn.execute(
                    "INSERT INTO users (name, username, email, password_hash, salt, verified, created_at) VALUES (?, ?, ?, ?, ?, 0, ?)",
                    (name, username, email, pw_hash, salt, now),
                )

        otp_info = self._issue_otp(email, name, purpose="signup")
        return True, {
            "status": "otp_required",
            "user_pending": {"name": name, "username": username, "email": email},
            **otp_info,
        }

    def resend_otp(self, email: str, purpose: str = "signup") -> Tuple[bool, dict]:
        email = email.strip().lower()
        with self._conn() as conn:
            row = conn.execute("SELECT name, verified FROM users WHERE email = ?", (email,)).fetchone()
            if not row:
                return False, {"detail": "No account found for this Gmail address."}
            if purpose == "signup" and row["verified"] == 1:
                return False, {"detail": "This account is already verified. Please log in."}
        otp_info = self._issue_otp(email, row["name"], purpose=purpose)
        return True, otp_info

    def verify_otp(self, email: str, otp_code: str, purpose: str = "signup") -> Tuple[bool, dict]:
        email = email.strip().lower()
        otp_code = otp_code.strip()
        now = int(time.time())

        if not re.match(r"^\d{6}$", otp_code):
            return False, {"detail": "Enter a valid 6-digit OTP code."}

        with self._conn() as conn:
            row = conn.execute(
                "SELECT id, otp_hash, salt, expires_at, attempts FROM otps "
                "WHERE email = ? AND purpose = ? AND used = 0 ORDER BY id DESC LIMIT 1",
                (email, purpose),
            ).fetchone()
            if not row:
                return False, {"detail": "No active OTP found. Please request a new OTP."}
            if now > row["expires_at"]:
                conn.execute("UPDATE otps SET used = 1 WHERE id = ?", (row["id"],))
                return False, {"detail": "OTP expired. Please click Resend OTP."}
            if row["attempts"] >= MAX_OTP_ATTEMPTS:
                conn.execute("UPDATE otps SET used = 1 WHERE id = ?", (row["id"],))
                return False, {"detail": "Too many wrong attempts. Request a new OTP."}

            if not _verify_secret(otp_code, row["otp_hash"], row["salt"]):
                conn.execute("UPDATE otps SET attempts = attempts + 1 WHERE id = ?", (row["id"],))
                left = MAX_OTP_ATTEMPTS - (row["attempts"] + 1)
                return False, {"detail": f"Incorrect OTP. {max(0, left)} attempts remaining."}

            conn.execute("UPDATE otps SET used = 1 WHERE id = ?", (row["id"],))
            if purpose == "signup":
                conn.execute("UPDATE users SET verified = 1 WHERE email = ?", (email,))
                user = conn.execute(
                    "SELECT id, name, username, email, verified FROM users WHERE email = ?",
                    (email,),
                ).fetchone()
                token = self._create_session(conn, user["id"])
                return True, {
                    "verified": True,
                    "token": token,
                    "user": {
                        "id": user["id"],
                        "name": user["name"],
                        "username": user["username"],
                        "email": user["email"],
                        "verified": bool(user["verified"]),
                    },
                    "message": "Gmail verified! Welcome to Navin AI.",
                }
            return True, {"verified": True, "email": email, "message": "OTP verified."}

    def _create_session(self, conn: sqlite3.Connection, user_id: int) -> str:
        raw_token = "nv_sess_" + secrets.token_urlsafe(32)
        now = int(time.time())
        conn.execute(
            "INSERT INTO sessions (token_hash, user_id, expires_at, created_at) VALUES (?, ?, ?, ?)",
            (_hash_token(raw_token), user_id, now + SESSION_TTL_SECONDS, now),
        )
        return raw_token

    def login(self, identifier: str, password: str) -> Tuple[bool, dict]:
        identifier = identifier.strip().lstrip("@")
        if not identifier or not password:
            return False, {"detail": "Enter both username/Gmail and password."}

        with self._conn() as conn:
            user = conn.execute(
                "SELECT id, name, username, email, password_hash, salt, verified FROM users "
                "WHERE lower(username) = lower(?) OR lower(email) = lower(?)",
                (identifier, identifier),
            ).fetchone()
            if not user:
                return False, {"detail": "Invalid username/Gmail or password."}
            if not _verify_secret(password, user["password_hash"], user["salt"]):
                return False, {"detail": "Invalid username/Gmail or password."}
            if user["verified"] != 1:
                otp_info = self._issue_otp(user["email"], user["name"], purpose="signup")
                return False, {
                    "detail": "Please verify your Gmail OTP first.",
                    "otp_required": True,
                    "email": user["email"],
                    **otp_info,
                }

            token = self._create_session(conn, user["id"])
            return True, {
                "token": token,
                "user": {
                    "id": user["id"],
                    "name": user["name"],
                    "username": user["username"],
                    "email": user["email"],
                    "verified": True,
                },
                "message": f"Welcome back, {user['name']}!",
            }

    def reset_password(self, email: str, otp_code: str, new_password: str, confirm_password: str) -> Tuple[bool, dict]:
        if len(new_password) < 6:
            return False, {"detail": "New password must be at least 6 characters long."}
        if new_password != confirm_password:
            return False, {"detail": "Password and Confirm Password do not match."}

        ok, res = self.verify_otp(email, otp_code, purpose="reset")
        if not ok:
            return False, res

        pw_hash, salt = _hash_secret(new_password)
        with self._conn() as conn:
            conn.execute(
                "UPDATE users SET password_hash = ?, salt = ? WHERE email = ?",
                (pw_hash, salt, email.strip().lower()),
            )
            conn.execute(
                "DELETE FROM sessions WHERE user_id = (SELECT id FROM users WHERE email = ?)",
                (email.strip().lower(),),
            )
        return True, {"reset": True, "message": "Password reset successfully! Please log in."}

    def get_session_user(self, raw_token: Optional[str]) -> Optional[dict]:
        if not raw_token:
            return None
        now = int(time.time())
        with self._conn() as conn:
            row = conn.execute(
                "SELECT u.id, u.name, u.username, u.email, u.verified, s.expires_at "
                "FROM sessions s JOIN users u ON u.id = s.user_id "
                "WHERE s.token_hash = ?",
                (_hash_token(raw_token),),
            ).fetchone()
            if not row or now > row["expires_at"]:
                return None
            return {
                "id": row["id"],
                "name": row["name"],
                "username": row["username"],
                "email": row["email"],
                "verified": bool(row["verified"]),
            }

    def logout(self, raw_token: Optional[str]) -> None:
        if not raw_token:
            return
        with self._conn() as conn:
            conn.execute("DELETE FROM sessions WHERE token_hash = ?", (_hash_token(raw_token),))
