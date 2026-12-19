"""Exercise an encrypted SQLite backup and reopen it in an isolated directory."""
import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM


def restore_trial(checkpoint, destination):
    start = time.monotonic()
    destination.mkdir(parents=True, exist_ok=False)
    snapshot = destination / "snapshot.sqlite"
    restored = destination / "state.sqlite"
    with closing(sqlite3.connect(checkpoint.as_uri() + "?mode=ro", uri=True)) as source:
        with closing(sqlite3.connect(snapshot)) as target:
            source.backup(target)
    original = snapshot.read_bytes()
    nonce = os.urandom(12)
    cipher = AESGCM(AESGCM.generate_key(bit_length=256))
    kind = b"SE315 SQLite checkpoint drill"
    encrypted = destination / "checkpoint.aesgcm"
    encrypted.write_bytes(nonce + cipher.encrypt(nonce, original, kind))
    sealed = encrypted.read_bytes()
    tampered = sealed[12:-1] + bytes([sealed[-1] ^ 1])
    try:
        cipher.decrypt(sealed[:12], tampered, kind)
    except InvalidTag:
        pass
    else:
        raise AssertionError("Modified backup was accepted.")
    restored.write_bytes(cipher.decrypt(sealed[:12], sealed[12:], kind))
    assert hashlib.sha256(restored.read_bytes()).digest() == hashlib.sha256(original).digest()
    with closing(sqlite3.connect(restored)) as database:
        assert database.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        updates = [row[0] for row in database.execute("SELECT step FROM commits ORDER BY step")]
        assert updates == list(range(len(updates))) and updates
    snapshot.unlink()
    print(json.dumps({"scope": "local isolated restore, ephemeral key", "updates": len(updates),
                      "snapshot_sha256": hashlib.sha256(original).hexdigest(),
                      "modified_archive_rejected": True, "seconds": round(time.monotonic() - start, 3)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    restore_trial(args.checkpoint.resolve(), args.destination.resolve())
