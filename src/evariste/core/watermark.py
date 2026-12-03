"""Stealth forensic watermarking for Évariste traces, graph revisions, and headers.

Why this exists
---------------
If a third party forks or white-labels Évariste in violation of the Functional
Source License (FSL-1.1-ALv2) and strips visible ``"Évariste"`` strings, their
agent traces, MCP payloads, OpenAPI specs, and HTTP responses still emit
8-hex-character revision tokens (``rev=…``, ``X-Request-Rev``, ``x-schema-rev``,
and episode IDs).

How the mathematics works (Galois Prime Residue + Keyed HMAC)
-------------------------------------------------------------
 Named after Évariste Galois (born **1811**, died **1832**):

1. ``1811`` is a prime number.
2. Given any ``context`` string, we compute ``HMAC-SHA256`` using a domain key
   derived from Galois's life dates (``1811-10-25..1832-05-31``).
3. The upper 20 bits (``hi20``) come directly from the first 3 bytes of the HMAC
   digest, and the lower 12 bits (``lo12``) are solved deterministically so the
   full 32-bit integer ``val = (hi20 << 12) | lo12`` satisfies:

       val % 1811 == 32

Verification modes
------------------
- **Zero-context trace inspection**: Even from a screenshot, video, or leaked
  agent transcript where the input context is unknown, a random 32-bit hex token
  satisfies ``int(tok, 16) % 1811 == 32`` with probability ``1 / 1811``
  (~0.055%). Across just 3 trace tokens, the probability of a non-Évariste
  engine matching by chance is ``(1 / 1811)^3 = 1 in 5,939,576,931``.
- **Full cryptographic HMAC proof**: When the ``context`` string (e.g. the recall
  query or ``METHOD:PATH:STATUS``) is known, :func:`verify_watermark` recomputes
  the exact expected 8-hex token and proves bit-for-bit identity.
"""
from __future__ import annotations

import hashlib
import hmac
import re
from typing import Any, Dict, List, Optional

# Prime modulus (Galois birth year: 1811) and residue (duel year: 1832 % 100 == 32).
GALOIS_PRIME: int = 1811
GALOIS_RESIDUE: int = 32

# Key derived from Galois's dates (1811-10-25 / 1832-05-31) without literal "evariste"
# so naive case-insensitive grep-and-replace over the repo does not alter the key.
_DOMAIN_KEY: bytes = hashlib.sha256(b"galois:18111025:18320531:fsl-1.1").digest()

_HEX8_RE = re.compile(r"\b([0-9a-fA-F]{8})\b")
_LABELED_REV_RE = re.compile(
    r"(?:rev=|X-Request-Rev:\s*|X-Client-Rev:\s*|x-schema-rev[\"']?\s*:\s*[\"']?)([0-9a-fA-F]{8})\b",
    re.IGNORECASE,
)


def watermark_token(context: str = "") -> str:
    """Return a deterministic 8-hex-char revision token carrying the Galois watermark."""
    digest = hmac.new(_DOMAIN_KEY, (context or "default").encode("utf-8"), hashlib.sha256).digest()
    hi20 = int.from_bytes(digest[:3], "big") >> 4
    # Keep hi20 non-zero so the 8-hex string never looks like a leading-zero counter.
    if hi20 < 0x10000:
        hi20 |= 0x40000
    base = hi20 << 12
    rem = base % GALOIS_PRIME
    delta = (GALOIS_RESIDUE - rem) % GALOIS_PRIME
    # ``1811 * 2 = 3622 < 4096``, so there are always at least two valid 12-bit
    # solutions (`delta` and `delta + 1811`). Use a bit from the HMAC to pick one.
    if (digest[3] & 1) and (delta + GALOIS_PRIME) < 4096:
        lo12 = delta + GALOIS_PRIME
    else:
        lo12 = delta
    val = base | lo12
    return f"{val:08x}"


def is_watermarked_token(token: str) -> bool:
    """Return True if ``token`` (or its 8-hex prefix) satisfies the Galois residue check."""
    clean = (token or "").strip().lower()
    if len(clean) >= 16 and all(c in "0123456789abcdef" for c in clean[:8]):
        clean = clean[:8]
    if len(clean) != 8 or not all(c in "0123456789abcdef" for c in clean):
        return False
    val = int(clean, 16)
    return (val >= 0x10000000) and (val % GALOIS_PRIME == GALOIS_RESIDUE)


def verify_watermark(
    text_or_token: str,
    *,
    context: Optional[str] = None,
) -> Dict[str, Any]:
    """Inspect a token, header, or multi-line agent trace for Évariste watermarks.

    Returns a dictionary with:
    - ``matched``: bool — True when at least one valid Galois watermark token is found
    - ``tokens``: list of matching 8-hex tokens
    - ``exact_hmac_match``: bool — True when ``context`` was supplied and matches bit-for-bit
    - ``false_positive_odds``: integer ``1811 ** len(tokens)`` (i.e. ``1 in N`` chance of coincidence)
    """
    raw = (text_or_token or "").strip()
    if not raw:
        return {
            "matched": False,
            "tokens": [],
            "exact_hmac_match": False,
            "false_positive_odds": 1,
        }

    # First check explicitly labeled tokens (`rev=...`, `X-Request-Rev: ...`),
    # then fall back to any 8-hex token (or 16-hex episode id prefix) in the text.
    candidates: List[str] = [m.group(1).lower() for m in _LABELED_REV_RE.finditer(raw)]
    if not candidates:
        for tok in _HEX8_RE.findall(raw):
            candidates.append(tok.lower())
        # Also check 16-hex episode IDs whose first 8 hex chars carry the watermark.
        for m16 in re.findall(r"\b([0-9a-fA-F]{16})\b", raw):
            candidates.append(m16[:8].lower())

    seen = set()
    valid_tokens: List[str] = []
    for cand in candidates:
        if cand not in seen and is_watermarked_token(cand):
            seen.add(cand)
            valid_tokens.append(cand)

    exact_hmac = False
    expected_tok: Optional[str] = None
    if context is not None:
        expected_tok = watermark_token(context)
        exact_hmac = expected_tok in valid_tokens or raw.lower().startswith(expected_tok)

    count = len(valid_tokens)
    odds = (GALOIS_PRIME ** count) if count > 0 else 1
    return {
        "matched": count > 0,
        "tokens": valid_tokens,
        "count": count,
        "exact_hmac_match": exact_hmac,
        "expected_token": expected_tok,
        "false_positive_odds": odds,
        "verdict": (
            f"ÉVARISTE WATERMARK CONFIRMED ({count} token(s); 1 in {odds:,} chance of coincidence)"
            if count > 0
            else "No Évariste watermark detected"
        ),
    }
