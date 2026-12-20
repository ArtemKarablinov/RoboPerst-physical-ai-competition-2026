"""A prompt-level route rule for MolmoSpaces-simulator sessions, lab_v5 families included (fork-2, 27 Nov 2026).

Why (docs/v5-molmo-parts-20261127.md). On our run 4cf929fc7663b4b6:
- MolmoBot scored 7/14 on lab_v5's "put X in or on a receptacle" tasks;
- it scored 3/41 on the rest: removal and onto-the-table, moves, flips and turns, spatial relations, multi-step
  tasks, drawer insertion and removal.
Those are RoboLab families, where FLUX leads. lab_v5 runs in the MolmoSpaces simulator, so suite detection calls it
`molmo_spaces`, and only the prompt can route it.

`lab_route(prompt)` returns `(route, family)`:
- `CLOSE` for a close prompt: r4's `_CLOSE` pattern, "close"/"shut" at the start, or push/slide ... closed. The
  image keeps its own close model (MolmoAct2 in the stage-1 image, FLUX in the stage-2 image; coordinator: close
  stays as it is for now).
- `MOLMOBOT` for an open prompt (an instruction that starts with "open") and for pick / pick-and-place into or onto a
  receptacle. That is the default: anything no pattern below claims.
- `FLUX` when any FLUX family pattern matches, checked in this order: removal, table target, move, reorient,
  relation, multi-step / stack, drawer, lid.

The patterns are written from the task families, not tuned per prompt. The tests in tests/test_lab_rule.py check
every prompt of our own run (stage_2 and lab_v5). The bar is zero stage_2 pick or pick-place prompt sent away from
MolmoBot. No other team's runs are used.
"""
from __future__ import annotations

import re

MOLMOBOT = 'molmobot'
FLUX = 'flux3'
CLOSE = 'close'

# r4 router.py `_CLOSE` and `_NEXT_TO`, copied so this module stands alone (a test can pin them to the router's).
_CLOSE = re.compile(r'^\W*(?:please\s+)?(?:close|shut)\b|\b(?:push|slide)\b.*\bclosed\b', re.IGNORECASE)
# An open prompt: "open" at the start, or a pull/slide/swing ... "open" paraphrase that ends on "open" ("Pull the
# drawer open."). "Put the fork inside the open drawer" is not one: "open" there is an adjective, not the goal.
_OPEN = re.compile(r'^\W*(?:please\s+)?open\b|\b(?:pull|slide|swing|push)\b[^.,;]*\bopen\W*$', re.IGNORECASE)

FAMILIES = (
    ('removal', r'\bremove\b|\btake\b.*\bout\b|\bout of\b|\bfrom (?:the|a|an|this|that)\b'
                r'|\boff (?:the|a|an|of)\b|\boutside of\b'),
    ('table_target', r'\b(?:on|onto|to)\s+the\s+table\b|\bof the table\b'),
    ('move', r'^\W*(?:please\s+)?(?:move|push|slide|shift|drag)\b'),
    ('reorient', r'\b(?:flip|turn|rotate|upside[\s-]+down|upright|reorient)\b'),
    ('relation', r'\bnext[\s-]+to\b|\bbeside\b|\b(?:left|right)\s+(?:side\s+)?of\b|\bto the (?:left|right)\b'
                 r'|\bcent(?:er|re) of\b|\bbetween\b|\bbehind\b|\bin front of\b'),
    ('multi_step', r'\bthen\b|\b(?:un)?stack\b'),
    ('drawer', r'\bdrawers?\b'),
    ('lid', r'\blid\b'),
)
_FAMILIES = tuple((name, re.compile(p, re.IGNORECASE)) for name, p in FAMILIES)


def lab_route(prompt: str) -> tuple[str, str]:
    """(route, family) for one session's first prompt; see the module docstring."""
    text = prompt or ''
    if _CLOSE.search(text):
        return CLOSE, 'close'
    if _OPEN.search(text):
        return MOLMOBOT, 'open'
    for name, pat in _FAMILIES:
        if pat.search(text):
            return FLUX, name
    return MOLMOBOT, 'into_receptacle_or_pick'
