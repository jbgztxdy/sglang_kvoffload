"""Test-only oracle draft for MTP shape experiments.

Set SGLANG_ORACLE_DRAFT=<json> where json maps prompt-key -> greedy output token
ids. When set, EagleWorkerV2.draft() returns the ground-truth continuation
instead of running the draft model, so the engine runs the real target_verify
shape (bs * num_draft_tokens rows) with a ~100% acceptance rate.

NOT for production: draft cost becomes zero, so the numbers are an upper bound.
"""

import hashlib
import json
import os


def key_of(origin_input_ids) -> str:
    return hashlib.sha1(json.dumps(list(origin_input_ids)).encode()).hexdigest()[:16]


def _load() -> dict:
    path = os.environ.get("SGLANG_ORACLE_DRAFT")
    if not path:
        return {}
    with open(path) as f:
        raw = json.load(f)
    out = {}
    for k, v in raw.items():
        if isinstance(v, dict):
            v = v.get("ids", [])
        out[k] = [int(t) for t in v]
    return out


ORACLE = _load()
SHIFT = int(os.environ.get("SGLANG_ORACLE_SHIFT", "0"))
