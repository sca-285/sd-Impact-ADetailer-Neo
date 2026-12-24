"""Let NegPiP run inside the detail pass.

NegPiP (sd-webui-negpip) gives negative weights, "(hat:-1)", a meaning. It
does that in process_batch: it cuts every "(text:-w)" out of p.prompts, turns
the cut terms into its own conditioning and hooks the model's cross-attention
to subtract them. postprocess takes the hooks off again.

The detail pass runs in postprocess_image, between those two calls, so without
help it inherits a half-finished NegPiP: the outer job's hooks and per-step
conditioning are still live, sized and ordered for the outer batch and sampler,
while the inner job's prompt has already lost its negative terms. The repaint
then subtracts what it should not, and can wipe out the subject.

So the inner job gets NegPiP back, as the same script instance with the
parent's own args: process_batch resets it for the crop, and the inner job's
postprocess unhooks it. The negative terms NegPiP cut out of p.prompts are put
back into the prompt the crop is sampled with, so they keep applying.
"""

from __future__ import annotations

import re
from typing import Any

TITLE = "NegPiP"

# NegPiP's own pattern for a negatively weighted term, "(text:-1.2)".
MINUS = re.compile(r"\(((?:[^(:)\\]|\\.)*):\s*(-\d+(?:\.\d+)?)\s*\)")


def _title(script) -> str:
    try:
        return str(script.title() or "")
    except Exception:
        return ""


def find(runner) -> Any:
    """NegPiP's alwayson script in `runner`, or None."""
    for script in getattr(runner, "alwayson_scripts", []) or []:
        if _title(script) == TITLE:
            return script
    return None


def in_parent(p: Any) -> Any:
    """NegPiP's script when the parent generation runs it, else None."""
    runner = getattr(p, "scripts", None) or getattr(p, "scripts_value", None)
    return find(runner) if runner is not None else None


def terms(text: str) -> list[str]:
    """Every negatively weighted term in `text`, as written."""
    return [m.group(0) for m in MINUS.finditer(text or "")]


def raw_prompt(p: Any, negative: bool = False) -> str:
    """This image's prompt as it was before process_batch rewrote p.prompts."""
    key = "all_negative_prompts" if negative else "all_prompts"
    every = getattr(p, key, None)
    if not every:
        return ""
    try:
        idx = int(getattr(p, "iteration", 0) or 0) * int(getattr(p, "batch_size", 1) or 1)
        idx += int(getattr(p, "batch_index", 0) or 0)
    except Exception:
        idx = 0
    return str(every[min(max(idx, 0), len(every) - 1)])


def restore(text: str, raw: str) -> str:
    """`text` with the negative terms of `raw` it lacks added back at the end."""
    have = set(terms(text))
    lost = [t for t in dict.fromkeys(terms(raw)) if t not in have]
    if not lost:
        return text
    text = (text or "").rstrip().rstrip(",").rstrip()
    return ", ".join([text] + lost) if text else ", ".join(lost)
