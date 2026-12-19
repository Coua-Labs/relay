"""Durable single-slot enrollment for new shared jobs."""

import hashlib
import hmac
import re
import secrets
import time


TOKEN = re.compile(r"[A-Za-z0-9_-]{43}")


def digest(value):
    return hashlib.sha256(value.encode("ascii")).hexdigest()


class EnrollmentError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


class Enrollment:
    """Calls share the authority lock and SQLite connection."""

    def __init__(self, db):
        self.db = db
        with db:
            db.execute("""CREATE TABLE IF NOT EXISTS enrollment(
                slot INTEGER PRIMARY KEY CHECK(slot=1), secret TEXT NOT NULL,
                expires INTEGER NOT NULL, state TEXT NOT NULL, device TEXT)""")

    def current(self):
        return self.db.execute("SELECT secret,expires,state,device FROM enrollment WHERE slot=1").fetchone()

    def status(self):
        row = self.current()
        if not row:
            return {"state": "unused", "expires": None}
        fingerprint, expires, state, _ = row
        if state == "active" and expires <= time.time():
            state = "expired"
        return {"state": state, "expires": expires, "link_id": fingerprint[:16]}

    def manage(self, action):
        if action == "status":
            return self.status()
        if self.status()["state"] == "enrolled":
            raise EnrollmentError(409, "This guest slot is already enrolled.")
        if action == "revoke":
            with self.db:
                self.db.execute("UPDATE enrollment SET state='revoked' WHERE slot=1")
            return self.status()
        if action != "generate":
            raise EnrollmentError(400, "Unknown pairing action.")
        secret = secrets.token_urlsafe(32)
        expires = int(time.time()) + 1800
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO enrollment VALUES(1,?,?,'active',NULL)",
                            (digest(secret), expires))
        return dict(self.status(), secret=secret)

    def authorize(self, secret, device=None, redeem=False):
        row = self.current()
        if not row or not TOKEN.fullmatch(secret) or not hmac.compare_digest(row[0], digest(secret)):
            raise EnrollmentError(403, "This pairing link is invalid or was replaced.")
        _, expires, state, claimant = row
        proof = digest(device) if isinstance(device, str) and TOKEN.fullmatch(device) else None
        if state == "revoked":
            raise EnrollmentError(410, "This pairing link was revoked.")
        if state == "enrolled":
            if not proof or not hmac.compare_digest(claimant, proof):
                raise EnrollmentError(409, "This pairing link already enrolled another app.")
            return
        if expires <= time.time():
            raise EnrollmentError(410, "This pairing link expired. Ask the host for a new one.")
        if redeem:
            if not proof:
                raise EnrollmentError(400, "A valid enrollment recovery key is required.")
            with self.db:
                self.db.execute("UPDATE enrollment SET state='enrolled',device=? WHERE slot=1", (proof,))


class Roster:
    """Independent one-use credentials and device proofs for the candidate slots."""

    def __init__(self, db, roles):
        self.db, self.roles = db, tuple(roles)
        with db:
            db.execute("""CREATE TABLE IF NOT EXISTS execution_enrollment(
                role TEXT PRIMARY KEY, secret TEXT UNIQUE NOT NULL, expires INTEGER NOT NULL,
                state TEXT NOT NULL, device TEXT)""")

    def enrolled(self, role):
        return self.db.execute("SELECT 1 FROM execution_enrollment WHERE role=? AND state='enrolled'",
                               (role,)).fetchone() is not None

    def status(self):
        row = self.db.execute("SELECT role,secret,expires,state FROM execution_enrollment "
                              "WHERE state<>'enrolled' ORDER BY expires DESC LIMIT 1").fetchone()
        enrolled = sum(self.enrolled(r) for r in self.roles)
        if row is None:
            return {"state": "unused" if enrolled < len(self.roles) else "full", "expires": None,
                    "enrolled": enrolled}
        role, secret, expires, state = row
        if state == "active" and expires <= time.time():
            state = "expired"
        return {"state": state, "expires": expires, "link_id": secret[:16], "role": role, "enrolled": enrolled}

    def manage(self, action):
        status = self.status()
        if action == "status":
            return status
        if action == "revoke":
            with self.db:
                self.db.execute("UPDATE execution_enrollment SET state='revoked' WHERE state='active'")
            return self.status()
        if action != "generate":
            raise EnrollmentError(400, "Unknown pairing action.")
        role = next((r for r in self.roles if not self.enrolled(r)), None)
        if role is None:
            raise EnrollmentError(409, "All candidate slots are enrolled.")
        secret = secrets.token_urlsafe(32)
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO execution_enrollment VALUES(?,?,?,'active',NULL)",
                            (role, digest(secret), int(time.time()) + 1800))
        return dict(self.status(), secret=secret)

    def authorize(self, secret, device=None, redeem=False):
        if not TOKEN.fullmatch(secret):
            raise EnrollmentError(403, "This pairing link is invalid.")
        row = self.db.execute("SELECT role,expires,state,device FROM execution_enrollment WHERE secret=?",
                              (digest(secret),)).fetchone()
        if row is None:
            raise EnrollmentError(403, "This pairing link is invalid or was replaced.")
        role, expires, state, claimant = row
        proof = digest(device) if isinstance(device, str) and TOKEN.fullmatch(device) else None
        if state == "enrolled":
            if not proof or not hmac.compare_digest(claimant, proof):
                raise EnrollmentError(409, "This pairing link already enrolled another app.")
        elif state == "revoked" or expires <= time.time():
            raise EnrollmentError(410, "This pairing link expired or was revoked.")
        elif redeem:
            if proof is None:
                raise EnrollmentError(400, "A valid enrollment recovery key is required.")
            with self.db:
                self.db.execute("UPDATE execution_enrollment SET state='enrolled',device=? WHERE role=?",
                                (proof, role))
        return role
