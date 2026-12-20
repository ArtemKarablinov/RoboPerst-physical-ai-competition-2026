"""Router-side rewrite of place prompts into the canonical form of MolmoBot's training templates.

MolmoBot-DROID was trained on prompts sampled from `DEFAULT_PROMPT_TEMPLATES` in
`external/MolmoBot/MolmoBot/olmo/data/synthmanip_config.py` (allenai/MolmoBot @ 33c0ca77, line 248). The first
`pick_and_place` group is

    "Pick up the {pickup_name} and place it in or on the {place_name}."
    "Pick up the {pickup_name} and place it in the {place_name}."
    "Pick up the {pickup_name} and place it on the {place_name}."

and training lowercased the whole prompt with probability 0.5 and dropped the trailing period with probability 0.5
(`prompt_sampling_randomize_casing` / `_punctuation`, `synthmanip_dataset.py` `_sample_randomized_prompt`). So the
board's two place phrasings are both in distribution already:

- `place_on@41/46`: "pick up the X and place it on the Y." (lowercased template 3, with period);
- `in_or_on`: "Pick up the X and place it in or on the Y" (template 1, no period).

Styles (`--model.prompt_norm=<style>`, MolmoBot route only; off by default):

- `None` / `'off'`: no change.
- `'ai2'`: surface form only. A place prompt "pick up the X and place it {on|in|in or on} the Y[.]" is written
  in the template's own casing and punctuation: "Pick up the X and place it {prep} the Y." The object and
  receptacle names keep their words and casing.
- `'ai2_inon'`: as `'ai2'`, and "place it on" becomes "place it in or on" (template 1, the phrasing of the
  in_or_on bench). This changes the wording, not only the form; test it separately.

Every other prompt (pick, open, close, next to, put / move / ...) is returned unchanged, character for character.
"""

import re
from typing import Any

from positronic.offboard.spec import Model

from roboperst import molmobot as mb

STYLES = ('off', 'ai2', 'ai2_inon')

# "pick up the X and place it <prep> the Y" with an optional trailing period, any casing. `next to` / `near` are not
# a <prep> here, so next-to prompts never match.
_PLACE = re.compile(
    r'^\s*pick up the (?P<obj>.+?) and place it (?P<prep>in or on|on|in) the (?P<dst>.+?)\s*\.?\s*$',
    re.IGNORECASE,
)


def check_style(style: str | None) -> str:
    style = 'off' if style is None else style
    if style not in STYLES:
        raise ValueError(f'unknown prompt_norm style {style!r}, expected None or one of {list(STYLES)}')
    return style


def normalize_prompt(task: str, style: str | None = None) -> str:
    """The prompt MolmoBot should see for `task` under `style` (see the module docstring); pure, no state."""
    style = check_style(style)
    if style == 'off' or not task:
        return task
    m = _PLACE.match(task)
    if m is None:
        return task
    prep = m['prep'].lower()
    if style == 'ai2_inon' and prep == 'on':
        prep = 'in or on'
    return f'Pick up the {m["obj"]} and place it {prep} the {m["dst"]}.'


class PromptNormModel(Model):
    """Wraps the MolmoBot model: rewrites `obs[molmobot.task]` with `normalize_prompt` before each call.

    Other attributes (`_agent`, `_use_history`, ... used by the warm-up helpers) are read from the wrapped model.
    """

    def __init__(self, inner: Model, style: str):
        self._inner = inner
        self._style = check_style(style)
        self.rewritten = 0  # calls whose prompt changed

    def __getattr__(self, name: str) -> Any:
        return getattr(self.__dict__['_inner'], name)

    def __call__(self, obs: dict[str, Any], *, session_id: str) -> Any:
        task = obs.get(mb.TASK)
        if isinstance(task, str):
            new = normalize_prompt(task, self._style)
            if new != task:
                obs = {**obs, mb.TASK: new}
                self.rewritten += 1
        return self._inner(obs, session_id=session_id)

    def end_session(self, session_id: str) -> None:
        return self._inner.end_session(session_id)

    def meta(self) -> dict[str, Any]:
        return {**self._inner.meta(), 'prompt_norm': self._style}

    def close(self) -> None:
        return self._inner.close()


def with_prompt_norm(model: Model, style: str | None) -> Model:
    """`model` itself for no style, else the `PromptNormModel` wrapper (the one-line router pass-through)."""
    return model if check_style(style) == 'off' else PromptNormModel(model, style)
