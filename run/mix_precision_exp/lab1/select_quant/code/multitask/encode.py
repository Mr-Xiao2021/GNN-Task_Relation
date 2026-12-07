"""Verify the text and encoder identities stored in the published node caches."""
import hashlib
import json


def _json_hash(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
