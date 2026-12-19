"""Offline pairing checks for wrong, unused and consumed enrollment credentials."""

from pathlib import Path
import secrets
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pairing import Enrollment, EnrollmentError
from pair_client import decode, encode
from assets import SetupError


class PairingTests(unittest.TestCase):
    def test_preview_revoke_expire_and_recover_after_reopen(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "job.sqlite"
            first = sqlite3.connect(path)
            slot = Enrollment(first)
            link = slot.manage("generate")
            slot.authorize(link["secret"])
            self.assertEqual(slot.status()["state"], "active")
            slot.manage("revoke")
            with self.assertRaises(EnrollmentError) as expired:
                slot.authorize(link["secret"])
            self.assertEqual(expired.exception.status, 410)
            link = slot.manage("generate")
            with patch("pairing.time.time", return_value=link["expires"] + 1):
                with self.assertRaises(EnrollmentError):
                    slot.authorize(link["secret"])
                self.assertEqual(slot.status()["state"], "expired")
            link = slot.manage("generate")
            device = secrets.token_urlsafe(32)
            slot.authorize(link["secret"], device, redeem=True)
            first.close()
            second = sqlite3.connect(path)
            slot = Enrollment(second)
            slot.authorize(link["secret"], device, redeem=True)
            with self.assertRaises(EnrollmentError) as conflict:
                slot.authorize(link["secret"], secrets.token_urlsafe(32), redeem=True)
            self.assertEqual(conflict.exception.status, 409)
            with self.assertRaises(EnrollmentError):
                slot.manage("generate")
            second.close()

    def test_pairing_code_has_no_worker_token_and_rejects_bad_share(self):
        value = {"url": "https://example.ts.net", "job": "0" * 24, "image_id": "sha256:" + "1" * 64,
                 "secret": secrets.token_urlsafe(32), "share": "https://login.tailscale.com/admin/machines/share?invite=example"}
        link = encode(value)
        self.assertTrue(link.startswith("relay-pair:"))
        decoded = decode(link)
        self.assertEqual(decode(link.replace("relay-pair:", "se315-pair:", 1)), value)
        self.assertEqual(decoded, value)
        self.assertNotIn("token", decoded)
        for bad in ("https://unrelated.example/share?x=y", "https://login.tailscale.com/anything?x=y"):
            with self.assertRaises(SetupError):
                decode(encode(dict(value, share=bad)))


if __name__ == "__main__":
    unittest.main()
