"""The Words page and shared page frame for the recordings UI.

Relative URLs only, so both pages work behind Home Assistant ingress at any
prefix.  No JavaScript and no external resources; every dynamic value escaped.
"""

from __future__ import annotations

import html
import re
from urllib.parse import parse_qsl

from .words import (
    PRESETS,
    STRENGTHS,
    Entry,
    WordStore,
    parse,
    preset_entries,
)

#: Name of the option in ``translations/en.yaml``; the off page names it.
WORD_LISTS_OPTION = "Word lists"
#: Largest accepted POST body; 128 KiB is far more than 500 list entries.
MAX_BODY_BYTES = 128 * 1024

#: One stylesheet for the recordings page and the words page.
PAGE_STYLE = """
:root{color-scheme:light dark;--bg:#fff;--fg:#1a1a1a;--muted:#555;--line:#ddd;
--link:#0b62c4;--btn:#0b62c4;--btntext:#fff;--warn:#9a5b00;--focus:#0b62c4}
@media (prefers-color-scheme:dark){:root{--bg:#111;--fg:#e1e1e1;--muted:#9e9e9e;
--line:#333;--link:#4fc3f7;--btn:#03a9f4;--btntext:#111;--warn:#ffb74d;--focus:#4fc3f7}}
body{font:14px system-ui,sans-serif;margin:16px;color:var(--fg);background:var(--bg)}
a{color:var(--link)} table{border-collapse:collapse;width:100%}
td,th{border-bottom:1px solid var(--line);padding:8px;text-align:left;
vertical-align:top}
.w{color:var(--warn)} .m{color:var(--muted);font-size:12px}
.status{color:var(--muted)} audio{width:220px;max-width:100%}
button{background:var(--btn);color:var(--btntext);border:0;border-radius:4px;
padding:8px 12px;cursor:pointer}
a:focus-visible,button:focus-visible,input:focus-visible,textarea:focus-visible{
outline:2px solid var(--focus);outline-offset:2px}
nav{margin:0 0 12px} nav a{margin-right:14px;font-weight:600}
label{display:block;margin:10px 0 4px}
textarea{display:block;width:100%;max-width:100%;box-sizing:border-box;
min-height:180px;font:13px ui-monospace,SFMono-Regular,Consolas,monospace;
color:var(--fg);background:var(--bg);border:1px solid var(--line);
border-radius:4px;padding:8px}
fieldset{border:1px solid var(--line);border-radius:4px;padding:8px 12px;
margin:14px 0} legend{font-weight:600;padding:0 4px}
.check{display:flex;align-items:flex-start;gap:8px;margin:8px 0}
.check label{margin:0}
.radio{display:flex;align-items:center;gap:6px;margin:4px 0}
.radio label{margin:0}
details{margin:4px 0 10px 26px}
details ul{margin:4px 0;padding-left:20px}
.error{color:var(--warn);font-weight:600}
@media (max-width:600px){
thead{display:none} table,tbody,tr,td{display:block;width:100%}
tr{border-bottom:1px solid var(--line);padding:8px 0}
td{border:0;padding:2px 0}
td::before{content:attr(data-label) ": ";font-weight:600}
}
"""


def nav(current: str) -> str:
    recordings = ' aria-current="page"' if current == "recordings" else ""
    words = ' aria-current="page"' if current == "words" else ""
    return (
        f'<nav><a href="./"{recordings}>Recordings</a>'
        f'<a href="words"{words}>Words</a></nav>'
    )


def page(title: str, body: str, *, current: str, refresh: str = "") -> str:
    return (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"{refresh}<title>{html.escape(title)}</title>\n"
        f"<style>{PAGE_STYLE}</style></head><body>\n"
        f"{nav(current)}\n{body}\n</body></html>\n"
    )


def _textarea_body(value: str) -> str:
    # Browsers drop one newline immediately after <textarea>, so double a
    # leading one to keep the user's text byte-for-byte.
    if value.startswith("\n"):
        value = "\n" + value
    return html.escape(value, quote=True)


def _preset_rows(entries: tuple[Entry, ...]) -> str:
    rows = []
    for entry in entries:
        aliases = ", ".join(entry.aliases)
        label = f"{entry.word} = {aliases}" if aliases else entry.word
        rows.append(f"<li>{html.escape(label)}</li>")
    return "".join(rows)


def _preset_html(preset, selected: set[str]) -> str:
    entries = preset_entries(preset)
    checked = " checked" if preset.key in selected else ""
    ident = f"preset-{preset.key}"
    return (
        '<div class="check">'
        f'<input type="checkbox" id="{ident}" name="preset" '
        f'value="{html.escape(preset.key)}"{checked}>'
        f'<label for="{ident}">{html.escape(preset.title)} '
        f'<span class="m">({len(entries)} words)</span></label></div>\n'
        f"<details><summary>Show words in {html.escape(preset.title)}</summary>"
        f"<ul>{_preset_rows(entries)}</ul></details>\n"
    )


def _strength_html(strength: str) -> str:
    names = {"low": "Low", "normal": "Normal", "high": "High"}
    rows = []
    for value in STRENGTHS:
        ident = f"strength-{value}"
        checked = " checked" if value == strength else ""
        rows.append(
            '<div class="radio">'
            f'<input type="radio" id="{ident}" name="strength" '
            f'value="{value}"{checked}>'
            f'<label for="{ident}">{names[value]}</label></div>'
        )
    return (
        "<fieldset><legend>Strength</legend>\n"
        + "\n".join(rows)
        + '\n<p class="m">High finds more names but may write one that was not '
        "said.</p></fieldset>\n"
    )


def _model_kind(variant: str) -> str:
    if not variant:
        return ""
    try:
        from .models import get_variant

        return get_variant(variant).kind
    except Exception:  # noqa: BLE001 - unknown variant: show no model advice
        return ""


#: More skipped lines than this are only counted.
_MAX_PROBLEMS = 50

_HOWTO = (
    "<details{open}>\n<summary>How to use word lists</summary>\n"
    "<ol>\n"
    "<li>Say a command and look at what was understood: in Home Assistant, "
    "or on the Recordings page if recordings are on, or in the add-on "
    "log.</li>\n"
    "<li>Add the word that came out wrong, one per line, spelled the way you "
    "want it.</li>\n"
    "<li>If it still comes out wrong, add what was written instead after "
    "<code>=</code>: "
    "<code>Garden lamp = guard in lamp, garten lamp</code>.</li>\n"
    "<li>Press Save and say it again. No restart is needed.</li>\n"
    "</ol>\n"
    "<p><strong>Good to know</strong></p>\n"
    "<ul>\n"
    "<li>Add only words that go wrong; long lists of everyday words do not "
    "help.</li>\n"
    "<li>Do not put a real other command after <code>=</code> (for example "
    "<code>bedroom = bathroom</code> or <code>15 = 50</code>), because it "
    "would always be replaced.</li>\n"
    "<li>If a name appears that nobody said, choose Low.</li>\n"
    "<li>Word lists make recognition slower: on a Pi 4 tdt-int8 took "
    "about 2.5 times as long (7 commands); on a PC it was about 50 % more, "
    "and 20-30 % with parakeet-v3-int8. If answers feel slow, switch "
    "Word lists off in the configuration; that also "
    "turns off the fixes for English commands."
    "</li>\n"
    "<li>For a model that only gets spelling fixes, choose tdt-int8 or "
    "parakeet-v3-int8.</li>\n"
    "</ul>\n"
    "</details>"
)

_COMMANDS_LABEL = "Fix common mistakes in English commands"
_COMMANDS_HELP = (
    "For example 'Tim the lights to 20' becomes 'Dim the lights to 20'. "
    "Numbers such as 15 and 50 are never changed."
)


def _howto_html(open_: bool) -> str:
    return _HOWTO.format(open=" open" if open_ else "")


def render_words(
    store: WordStore,
    status,
    *,
    saved: bool = False,
    word_lists: bool = True,
    error: str = "",
    form: dict | None = None,
) -> bytes:
    """Render the Words page from the store and optional failed-POST form."""
    snapshot = store.snapshot
    if form is None:
        selected = set(snapshot.presets)
        strength = snapshot.strength
        words = snapshot.words
        commands = snapshot.commands
    else:
        selected = set(form.get("presets", ()))
        strength = form.get("strength", snapshot.strength)
        words = form.get("words", "")
        commands = bool(form.get("commands", False))
    problems = parse(words)[1] if form is not None else snapshot.problems

    parts = ["<h2>Words</h2>"]
    status_text = status.summary()
    if getattr(status, "phase", "ready") not in ("ready", "failed"):
        status_text += " (model still loading)"
    parts.append(f'<p class="status">Status: {html.escape(status_text)}</p>')
    if error:
        parts.append(f'<p class="error" role="alert">{html.escape(error)}</p>')
    if saved and not error:
        parts.append(
            "<p><strong>Saved.</strong> Changes apply to the next command.</p>"
        )
    elif not error:
        parts.append("<p>Changes apply to the next command.</p>")
    if problems:
        shown = [*problems[:_MAX_PROBLEMS]]
        if len(problems) > len(shown):
            shown.append(f"and {len(problems) - len(shown)} more")
        items = "".join(f"<li>{html.escape(problem)}</li>" for problem in shown)
        parts.append(f'<h3>Lines that were skipped</h3><ul class="w">{items}</ul>')
    if not word_lists:
        parts.append(
            '<p class="w">Word lists are switched off in the configuration. '
            f'To switch them on, set "{html.escape(WORD_LISTS_OPTION)}" '
            "(word_lists) under Configuration to on and restart the add-on. "
            "You can still edit and save the list now.</p>"
        )
    if not store.can_save:
        parts.append(
            '<p class="w">Saving is not available: no words file is configured '
            "(--words-file); this page cannot save changes.</p>"
        )
    parts.append(
        "<p>Add names the model gets wrong (brands, people, rooms); they are "
        "preferred while decoding and fixed in the finished transcript.</p>"
    )
    parts.append(_howto_html(not words.strip()))

    kind = _model_kind(getattr(status, "variant", ""))
    if kind and kind not in ("transducer", "streaming"):
        parts.append(
            '<p class="w">Note: this model only gets spelling fixes, choose '
            "tdt-int8 or parakeet-v3-int8 for full effect.</p>"
        )
    booster = store.booster
    if kind in ("transducer", "streaming") and booster is not None:
        enabled = getattr(booster, "enabled", True)
        if not enabled:
            parts.append(
                '<p class="w">Boosting is unavailable for this model right '
                "now, so your words only get spelling fixes.</p>"
            )
        left_out = store.unboosted
        if enabled and left_out:
            items = "".join(f"<li>{html.escape(word)}</li>" for word in left_out)
            parts.append(
                "<h3>Words this model cannot spell</h3>"
                '<p class="m">They still get spelling fixes.</p>'
                f"<ul>{items}</ul>"
            )

    parts.append(
        '<form method="post" action="words">\n'
        '<label for="words">Your words</label>\n'
        '<textarea id="words" name="words" rows="12" autocapitalize="off" '
        'autocorrect="off" '
        'spellcheck="false" placeholder="Jellyfin = jelly fin, jellifant">'
        f"{_textarea_body(words)}</textarea>\n"
    )
    checked = " checked" if commands else ""
    parts.append(
        '<div class="check">'
        f'<input type="checkbox" id="commands" name="commands" value="1"{checked}>'
        f'<label for="commands">{html.escape(_COMMANDS_LABEL)}</label></div>\n'
        f'<p class="m">{html.escape(_COMMANDS_HELP, quote=False)}</p>\n'
    )
    parts.append("<fieldset><legend>Presets</legend>\n")
    for preset in PRESETS:
        parts.append(_preset_html(preset, selected))
    parts.append("</fieldset>\n")
    parts.append(_strength_html(strength))
    parts.append('<p><button type="submit">Save</button></p>\n</form>')

    body = "\n".join(parts)
    return page("Parakeet words", body, current="words").encode("utf-8")


class WordFormError(ValueError):
    """A POST body that cannot be accepted; the handler answers 400."""


_PERCENT = re.compile(r"%(?![0-9A-Fa-f]{2})")


def parse_post(body: bytes) -> tuple[set[str], str, str, bool]:
    """Decode a urlencoded words form into (presets, strength, words, commands)."""
    try:
        raw = body.decode("utf-8")
    except UnicodeDecodeError as err:
        raise WordFormError("request body is not valid UTF-8") from err
    if _PERCENT.search(raw):
        raise WordFormError("invalid percent escape in form data")
    try:
        pairs = parse_qsl(
            raw, keep_blank_values=True, encoding="utf-8", errors="strict"
        )
    except (UnicodeDecodeError, ValueError) as err:
        raise WordFormError("invalid text encoding in form data") from err
    fields: dict[str, list[str]] = {}
    for key, value in pairs:
        fields.setdefault(key, []).append(value)
    if "words" not in fields:
        raise WordFormError("missing words field")
    if "strength" not in fields:
        raise WordFormError("missing strength")
    strength = fields["strength"][-1]
    if strength not in STRENGTHS:
        raise WordFormError("unknown strength")
    words = fields["words"][-1] if fields["words"] else ""
    words = words.replace("\r\n", "\n").replace("\r", "\n")
    known = {preset.key for preset in PRESETS}
    presets = {value for value in fields.get("preset", []) if value in known}
    # An unchecked HTML checkbox is absent from the form data: absent = off.
    commands = "commands" in fields
    return presets, strength, words, commands
