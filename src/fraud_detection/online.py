"""BankSim event-time history. Use a single ordered writer per session."""

import hashlib
import json
import math
from pathlib import Path
from uuid import uuid4


def fingerprint(values):
    return hashlib.sha256(json.dumps(values, separators=(",", ":")).encode()).hexdigest()


def stats(state):
    n = state["n"]
    return (
        state["sum"] / n / 100 if n else None,
        math.sqrt(max(0, state["m2"]) / (n - 1)) / 100 if n > 1 else None,
    )


def features(event, encoded):
    _, _, _, _, category, cents = event
    c, m, p, k = json.loads(encoded)
    amount = cents / 100
    cm, cs = stats(c)
    mm, ms = stats(m)
    return {
        "amount": amount,
        "category": category,
        "customer_count": c["n"],
        "customer_gap": c["gap"],
        "customer_mean": cm,
        "customer_sd": cs,
        "recent_orders": c["recent"],
        "recent_spend": c["spend"] / 100 if c["recent"] else None,
        "relative_amount": amount / cm if cm else None,
        "spending_z": (amount - cm) / cs if cs else None,
        "category_count": k["n"],
        "category_mean": stats(k)[0],
        "merchant_count": m["n"],
        "merchant_mean": mm,
        "merchant_sd": ms,
        "merchant_customers": m["unique"],
        "merchant_relative": amount / mm if mm else None,
        "merchant_recent": m["recent"],
        "pair_count": p["n"],
        "pair_gap": p["gap"],
        "first_visit": int(p["n"] == 0),
    }


class BankHistory:
    def __init__(self, client, ttl=3600):
        if type(ttl) is not int or not 1 <= ttl <= 86400:
            raise ValueError("Session TTL must be 1 to 86400 seconds")
        self.client = client
        self.deadline = client.time()[0] + ttl
        self.prefix = "banksim:{" + uuid4().hex + "}:"
        self.script = client.register_script(Path(__file__).with_name("history.lua").read_text())

    def _queue(self, event, client):
        key, tick, c, m, k, cents = event
        if any(not isinstance(v, str) or not v for v in (key, c, m, k)):
            raise ValueError("Expected nonempty string identifiers")
        if (
            type(tick) is not int
            or type(cents) is not int
            or not (0 <= tick < 2**31 and 0 <= cents < 2**46)
        ):
            raise ValueError("Expected integer step and minor units")
        keys = [
            self.prefix + fingerprint(v)
            for v in [
                ("event", key),
                ("customer", c),
                ("merchant", m),
                ("pair", c, m),
                ("category", c, k),
            ]
        ]
        return self.script(
            keys=keys, args=[fingerprint(event), tick, cents, self.deadline], client=client
        )

    def observe(self, event):
        return features(event, self._queue(event, self.client))

    def batch(self, events):
        """Independent atomic events. Retry the same IDs after an interrupted batch."""
        with self.client.pipeline(transaction=False) as pipe:
            for event in events:
                self._queue(event, pipe)
            return [features(e, r) for e, r in zip(events, pipe.execute(), strict=True)]
