"""Repair common English voice commands from the words around them.

Pure text work, no sherpa import.  The rules only touch a word when its
neighbours make the intended command clear, so ordinary sentences are left
alone.  Numbers stay as heard: whether 245 means "to 45" depends on the device,
which only the assistant knows.  The one exception is a new timer whose "for" was
heard as a leading 4.

Applied after :class:`wyoming_parakeet.words.Corrector`, only for English.
"""

from __future__ import annotations

import logging
import re

_LOGGER = logging.getLogger(__name__)

# --------------------------------------------------------------------------
# Shared vocabulary and small helpers

_WORD = r"[^\W_]+(?:['’-][^\W_]+)*"

_ONES = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
_TEENS = (
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)
_TENS = (
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
)
_TENS_ALT = "(?:" + "|".join(_TENS) + ")"
_ONES_ALT = "(?:" + "|".join(_ONES) + ")"
_TEENS_ALT = "(?:" + "|".join(_TEENS) + ")"

_NUM_BODY = (
    r"(?:\d+|"
    + _TENS_ALT
    + r"[\s-]+"
    + _ONES_ALT
    + r"|(?:"
    + _ONES_ALT
    + r")\s+hundred|hundred|"
    + _TEENS_ALT
    + "|"
    + _TENS_ALT
    + "|"
    + _ONES_ALT
    + r"|zero)"
)
_NUM = r"\b" + _NUM_BODY + r"\b"

_LIGHTS_BODY = r"(?:lights?|lamps?)"
_LIGHTS = r"\b" + _LIGHTS_BODY + r"\b"
_DEVICE_BODY = (
    r"(?:lights?|lamps?|volume|heating|heat|thermostat|temperature|"
    r"brightness|curtains|blinds|tv|music|fan|projector|ventilation)"
)
_DEVICE = r"\b" + _DEVICE_BODY + r"\b"
_DEVICE_RE = re.compile(_DEVICE, re.IGNORECASE)

#: Optional polite lead-in allowed by every "start" rule.
_START = r"^\s*(?:(?:please|and|okay)(?:,\s*|\s+))?"

_ROOM_WORD = (
    r"(?:kitchen|bedroom|bathroom|hall|hallway|office|balcony|kids\s+room|"
    r"living\s+room|dining\s+room|guest\s+room|bath|bed)"
)


def _case(old: str, new: str) -> str:
    """Keep a leading capital from the word that is being replaced."""
    if new and old[:1].isupper():
        return new[:1].upper() + new[1:]
    return new


def _swap(match: re.Match[str], group: str, new: str) -> str:
    """Return the matched text with one captured group replaced."""
    whole = match.group(0)
    start = match.start(group) - match.start()
    end = match.end(group) - match.start()
    return whole[:start] + new + whole[end:]


def _sub(pattern: re.Pattern[str], text: str, *, guard=None, new=None) -> str:
    """Replace the ``t`` group of every match that passes ``guard``."""
    if not pattern.search(text):
        return text

    def repl(match: re.Match[str]) -> str:
        if guard is not None and not guard(match, text):
            return match.group(0)
        old = match.group("t")
        replacement = new(match, old) if new is not None else old
        if replacement == old:
            return match.group(0)
        return _swap(match, "t", replacement)

    return pattern.sub(repl, text)


# --------------------------------------------------------------------------
# Rule l: whole utterance only (ignoring punctuation)

_UTTERANCE = {
    "paws": "pause",
    "pours": "pause",
    "boss": "pause",
    "moot": "mute",
    "mood": "mute",
    "ladder": "louder",
    "lauder": "louder",
    "wormer": "warmer",
    "former": "warmer",
    "make it wormer": "make it warmer",
    "make it former": "make it warmer",
}
_EDGE_PUNCTUATION = ".,!?;:"


def _fix_utterance(text: str) -> str:
    left = 0
    while left < len(text) and (
        text[left].isspace() or text[left] in _EDGE_PUNCTUATION
    ):
        left += 1
    right = len(text)
    while right > left and (
        text[right - 1].isspace() or text[right - 1] in _EDGE_PUNCTUATION
    ):
        right -= 1
    core = text[left:right]
    if not core:
        return text
    norm = " ".join(core.split()).casefold()
    target = _UTTERANCE.get(norm)
    if target is None:
        return text
    return text[:left] + _case(core, target) + text[right:]


# --------------------------------------------------------------------------
# Rules f, g, h, i, j, k: words that feed the command rules

# f: "likes on" at the end, "the likes to 20"
_F_LIGHTS_END = re.compile(
    r"\b(?P<t>likes|lice|lied)\b(?=\s+(?:on|off)\b\s*[.,!?]*\s*$)",
    re.IGNORECASE,
)
_F_LIGHTS_THE = re.compile(
    r"\bthe\s+(?P<t>likes|lice|lied)\b(?=\s+(?:to|by)\s+" + _NUM + r")",
    re.IGNORECASE,
)

# g: "ceiling right on", "table like to 20"
_G_LIGHT = re.compile(
    r"\b(?P<room>ceiling|table|mirror|plant|kitchen|bedroom|bathroom|hall|office)"
    r"\s+(?P<t>right|like)\b"
    r"(?:\s+(?:on|off)\b|\s+(?:to|by)\s+" + _NUM + r"|\s*[.,!?]*\s*$)",
    re.IGNORECASE,
)
_G_START_RE = re.compile(_START + r"(?:turn|switch|dim|set)\b", re.IGNORECASE)

#: "set the table right" is no light.
_SET_RIGHT_RE = re.compile(_START + r"set\b.*\bright\s*[.,!?]*\s*$", re.IGNORECASE)

# h: rooms
_H_WHOLE = re.compile(r"\b(?P<t>whole|hole)\b(?=\s+" + _LIGHTS + r")", re.IGNORECASE)
_H_CHICKEN_LIGHTS = re.compile(
    r"\b(?P<t>chicken|kitchens)\b(?=\s+" + _LIGHTS + r")", re.IGNORECASE
)
_H_CHICKEN_END = re.compile(
    r"\b(?P<t>chicken|kitchens)\b(?=\s+(?:on|off)\b\s*[.,!?]*\s*$)",
    re.IGNORECASE,
)
_H_BATH = re.compile(
    # "path lights" are a real garden device, so "path" needs window or heating.
    r"\b(?P<t>(?:bass|beth)(?=\s+(?:"
    + _LIGHTS_BODY
    + r"|window|heating)\b)|path(?=\s+(?:window|heating)\b))",
    re.IGNORECASE,
)
_H_BEDROOM = re.compile(r"\b(?P<t>(?:bet|bat)\s+room)\b", re.IGNORECASE)
_H_BED = re.compile(
    r"\b(?P<t>bad|bet|bat)\b(?=\s+" + _LIGHTS_BODY + r"\b)", re.IGNORECASE
)
_H_KIDS = re.compile(r"\b(?P<t>(?:kits|kid['’]s)\s+room)\b", re.IGNORECASE)

# i: curtains at the start, ending the text or followed by "to NUM"
_I_CURTAIN = re.compile(
    _START
    + r"(?P<verb>open|close|clothes|cloze)\b\s+(?:the\s+)?"
    + r"(?P<noun>certains?|curtains?|kurt\s+in)\b"
    + r"(?=(?:\s*[.,!?]*\s*$)|\s+to\s+"
    + _NUM
    + r")",
    re.IGNORECASE,
)

# j: heating
_J_EATING = re.compile(
    r"\b(?P<t>eating|heeding|hitting)\b\s+to\s+" + _NUM, re.IGNORECASE
)
_J_ROOM_IT = re.compile(
    r"\b" + _ROOM_WORD + r"\b\s+(?P<t>it)\b(?=\s+(?:on|off)\b|\s*[.,!?]*\s*$)",
    re.IGNORECASE,
)

# k: volume at the start
_K_VOLUME = re.compile(
    _START
    + r"(?P<t>volumes|william)\b(?:\s+to)?\s+(?:"
    + _NUM_BODY
    + r"\b|up\b|down\b)(?=\s*[.,!?]*\s*$)",
    re.IGNORECASE,
)


def _f_guard(match: re.Match[str], text: str) -> bool:
    """A room, "the" or nothing in front; "the cat likes off" stays."""
    before = text[: match.start()].strip()
    if not before or _G_START_RE.match(text):
        return True
    return bool(
        re.search(
            r"\b(?:the|all|whole|hole|" + _ROOM_WORD + r")$", before, re.IGNORECASE
        )
    )


def _g_guard(match: re.Match[str], text: str) -> bool:
    if _SET_RIGHT_RE.match(text):
        return False
    if _G_START_RE.match(text):
        return True
    return not text[: match.start()].strip()


def _j_guard(match: re.Match[str], text: str) -> bool:
    """A command, or "bedroom it off" / "the bedroom it off" on its own."""
    before = text[: match.start()].strip().casefold()
    return before in ("", "the") or bool(_G_START_RE.match(text))


def _i_new(match: re.Match[str], old: str) -> str:
    verb = " ".join(match.group("verb").split()).casefold()
    noun = " ".join(match.group("noun").split()).casefold()
    new_verb = {"clothes": "close", "cloze": "close"}.get(verb, verb)
    new_noun = {
        "certain": "curtain",
        "certains": "curtains",
        "kurt in": "curtain",
    }.get(noun, noun)
    if new_verb == verb and new_noun == noun:
        return old
    whole = match.group(0)
    base = match.start()
    if new_noun != noun:
        s = match.start("noun") - base
        e = match.end("noun") - base
        whole = whole[:s] + _case(match.group("noun"), new_noun) + whole[e:]
    if new_verb != verb:
        s = match.start("verb") - base
        e = match.end("verb") - base
        whole = whole[:s] + _case(match.group("verb"), new_verb) + whole[e:]
    return whole


def _i_sub(text: str) -> str:
    if not _I_CURTAIN.search(text):
        return text

    def repl(match: re.Match[str]) -> str:
        old = match.group(0)
        new = _i_new(match, old)
        return new

    return _I_CURTAIN.sub(repl, text)


def _apply_nouns(text: str) -> str:
    text = _sub(
        _F_LIGHTS_END, text, guard=_f_guard, new=lambda m, old: _case(old, "lights")
    )
    text = _sub(_F_LIGHTS_THE, text, new=lambda m, old: _case(old, "lights"))
    text = _sub(_G_LIGHT, text, guard=_g_guard, new=lambda m, old: _case(old, "light"))
    text = _sub(_H_WHOLE, text, new=lambda m, old: _case(old, "hall"))
    text = _sub(_H_CHICKEN_LIGHTS, text, new=lambda m, old: _case(old, "kitchen"))
    text = _sub(
        _H_CHICKEN_END, text, guard=_g_guard, new=lambda m, old: _case(old, "kitchen")
    )
    text = _sub(_H_BATH, text, new=lambda m, old: _case(old, "bath"))
    text = _sub(_H_BEDROOM, text, new=lambda m, old: _case(old, "bedroom"))
    text = _sub(_H_BED, text, guard=_g_guard, new=lambda m, old: _case(old, "bed"))
    text = _sub(_H_KIDS, text, new=lambda m, old: _case(old, "kids room"))
    text = _i_sub(text)
    text = _sub(_J_EATING, text, new=lambda m, old: _case(old, "heating"))
    text = _sub(
        _J_ROOM_IT, text, guard=_j_guard, new=lambda m, old: _case(old, "heating")
    )
    text = _sub(_K_VOLUME, text, new=lambda m, old: _case(old, "volume"))
    return text


# --------------------------------------------------------------------------
# Rules a, b, c, d, e, m, n: command verbs and phrasing

# a: off
_A_OFF = re.compile(
    _START
    + r"(?:turn|switch)\s+(?:(?:it|them|that)\s+)?(?P<t>of)\b"
    + r"(?=(?:\s*[.,!?]*\s*$)|\s+(?:the|my|all|a)\b|\s+"
    + _DEVICE
    + r")",
    re.IGNORECASE,
)
_A_EXACT_IT_OF = re.compile(
    _START + r"(?:turn|switch)\s+(?:it|them|that)\s+of[.,!?]*\s*$",
    re.IGNORECASE,
)
_A_LIGHTS_OF = re.compile(
    r"\b(?P<lit>" + _LIGHTS_BODY + r")\b\s+(?P<t>of)\b(?=\s*[.,!?]*\s*$)",
    re.IGNORECASE,
)

# b: on
_B_ON = re.compile(
    _START
    + r"(?:turn|switch)\s+(?P<t>an|and|in)\b\s+(?:the|my|all)\b\s+"
    + r"(?:"
    + _WORD
    + r"\s+){0,4}"
    + _DEVICE,
    re.IGNORECASE,
)
_B_ON_END = re.compile(
    _START + r"(?:turn|switch)\s+it\s+(?P<t>an|in|and)\b(?=\s*[.,!?]*\s*$)",
    re.IGNORECASE,
)

# c: him -> it, turned/switched -> turn/switch
_C_HIM = re.compile(
    _START + r"(?:turn|switch)\s+(?P<t>him)\b(?=\s+(?:on|off)\b)",
    re.IGNORECASE,
)
_C_TURNED = re.compile(
    _START + r"(?P<t>turned|switched)\b\s+(?:on|off|it)\b",
    re.IGNORECASE,
)

# d: dim
_D_DIM_NUM = re.compile(
    _START
    + r"(?P<t>tim|him|dem|din|bim|gim|gin|then|in|bin|ben)\s+(?:the|my|all)\s+"
    + r"(?:"
    + _WORD
    + r"\s+){0,3}"
    + _LIGHTS
    + r"\s+(?:to|by)\s+"
    + _NUM,
    re.IGNORECASE,
)
_D_DIM_END = re.compile(
    _START
    + r"(?P<t>tim|him|dem|din|bim|gim)\s+(?:the|my|all)\s+"
    + r"(?:"
    + _WORD
    + r"\s+){0,3}"
    + _LIGHTS
    + r"(?=\s*[.,!?]*\s*$)",
    re.IGNORECASE,
)

# e: set
_E_SET_NUM = re.compile(
    _START
    + r"(?P<t>said|tet|fit|cut|bet)\s+(?:the|my)\s+"
    + r"(?:"
    + _WORD
    + r"\s+){0,3}"
    + _DEVICE
    + r"\s+to\s+"
    + _NUM,
    re.IGNORECASE,
)
_E_SET_TIMER = re.compile(_START + r"(?P<t>tet|bet|said)\s+a\s+timer\b", re.IGNORECASE)

# m: play
_M_PLAY = re.compile(
    _START
    + r"(?P<t>plate|blade|pray)\b\s+(?:some|the|my)\b\s+"
    + r"(?:"
    + _WORD
    + r"\s+){0,5}(?:music|song|songs|album|playlist|radio)\b",
    re.IGNORECASE,
)

# n: queue
_N_QUEUE = re.compile(
    r"\bto\s+the\s+(?P<t>q|cue|cute)\b(?=\s*[.,!?]*\s*$)", re.IGNORECASE
)
_N_START_RE = re.compile(_START + r"(?:add|put)\b", re.IGNORECASE)

# o: timer with a glued "for"
_O_NEW_TIMER = re.compile(
    _START + r"(?:(?:set|start|create|make)\b.*?)?\btimer\b", re.IGNORECASE
)
_TIMER_NNS = "10|15|20|25|30|35|40|45|50|55"
_O_TIMER_4NN = re.compile(
    r"\btimer\s+(?P<t>4(?P<nn>"
    + _TIMER_NNS
    + r"))\s+"
    + r"(?P<unit>minutes|seconds)\b",
    re.IGNORECASE,
)
_O_TIMER_FOUR = re.compile(
    r"\btimer\s+(?P<t>four\s+(?P<nn>"
    + _TIMER_NNS
    + r"))\s+"
    + r"(?P<unit>minutes|seconds)\b",
    re.IGNORECASE,
)


_CLAUSE_RE = re.compile(
    r"\b(?:before|after|when|while|until|if|because)\b", re.IGNORECASE
)
_VERB_RE = re.compile(
    r"\b(?:set|turn|switch|dim|make|put|change|bring)\b", re.IGNORECASE
)
#: What may follow "turned off": a device and at most a level, not a story.
_C_REST_RE = re.compile(
    r"(?:\s+"
    + _WORD
    + r"){0,4}\s+"
    + _DEVICE
    + r"(?:\s+(?:on|off|(?:to|by)\s+"
    + _NUM
    + r"(?:\s*%|\s+(?:percent|degrees))?))?"
    + r"(?:\s+in\s+the\s+"
    + _ROOM_WORD
    + r")?(?:\s+please)?\s*[.,!?]*\s*$",
    re.IGNORECASE,
)


def _a_guard(match: re.Match[str], text: str) -> bool:
    if _DEVICE_RE.search(text):
        return True
    return bool(_A_EXACT_IT_OF.match(text))


def _b_guard(match: re.Match[str], text: str) -> bool:
    """Not with an "off" later, and not across a new clause."""
    return not re.search(r"\boff\b", text[match.end() :], re.IGNORECASE) and not (
        _CLAUSE_RE.search(match.group(0))
    )


def _d_guard(match: re.Match[str], text: str) -> bool:
    """ "in the bedroom set the lights to 50" already has its verb."""
    return not _VERB_RE.search(text[match.end("t") : match.end()])


def _c_turned_guard(match: re.Match[str], text: str) -> bool:
    rest = text[match.end() :]
    if re.match(r"\s*(?:on|off)?\s*[.,!?]*\s*$", rest, re.IGNORECASE):
        return True
    return bool(_C_REST_RE.match(rest))


def _n_guard(match: re.Match[str], text: str) -> bool:
    return bool(_N_START_RE.match(text))


def _o_guard(match: re.Match[str], text: str) -> bool:
    if not _O_NEW_TIMER.match(text):
        return False
    before = text[: match.start("t")]
    return not re.search(r"\bfor\s+$", before, re.IGNORECASE)


def _apply_verbs(text: str) -> str:
    text = _sub(_C_HIM, text, new=lambda m, old: _case(old, "it"))
    text = _sub(
        _C_TURNED,
        text,
        guard=_c_turned_guard,
        new=lambda m, old: _case(
            old, "turn" if old.casefold() == "turned" else "switch"
        ),
    )
    text = _sub(_A_OFF, text, guard=_a_guard, new=lambda m, old: _case(old, "off"))
    text = _sub(_A_LIGHTS_OF, text, new=lambda m, old: _case(old, "off"))
    text = _sub(_B_ON, text, guard=_b_guard, new=lambda m, old: _case(old, "on"))
    text = _sub(_B_ON_END, text, new=lambda m, old: _case(old, "on"))
    text = _sub(_D_DIM_NUM, text, guard=_d_guard, new=lambda m, old: _case(old, "dim"))
    text = _sub(_D_DIM_END, text, new=lambda m, old: _case(old, "dim"))
    text = _sub(_E_SET_NUM, text, new=lambda m, old: _case(old, "set"))
    text = _sub(_E_SET_TIMER, text, new=lambda m, old: _case(old, "set"))
    text = _sub(_M_PLAY, text, new=lambda m, old: _case(old, "play"))
    text = _sub(_N_QUEUE, text, guard=_n_guard, new=lambda m, old: _case(old, "queue"))
    return text


def _apply_timer(text: str) -> str:
    for pattern in (_O_TIMER_4NN, _O_TIMER_FOUR):
        if not pattern.search(text):
            continue
        source = text
        text = pattern.sub(
            lambda m: (
                m.group(0)
                if not _o_guard(m, source)
                else _swap(m, "t", "for " + m.group("nn"))
            ),
            text,
        )
    return text


def _fix_command(text: str) -> str:
    utterance = _fix_utterance(text)
    if utterance != text:
        return utterance
    # Noun and device words first: fixed words feed the command patterns.
    for _ in range(3):
        before = text
        text = _apply_nouns(text)
        if text == before:
            break
    text = _apply_verbs(text)
    text = _apply_timer(text)
    return text


def fix_command(text: str) -> str:
    """Repair an English command; never raise and never lose the transcript."""
    if not text:
        return text
    try:
        return _fix_command(text)
    except Exception:  # noqa: BLE001 - a fix failure must not lose a transcript
        _LOGGER.exception("command fixes failed; using the transcript as is")
        return text
