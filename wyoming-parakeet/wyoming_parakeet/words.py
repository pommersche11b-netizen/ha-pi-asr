"""Word lists: parsing, presets, settings storage and transcript fixes.

No sherpa_onnx import here, so the web page and tests can use the module
without a model.  An entry is ``Word`` or ``Word = wrong form, other form``;
the left side is the spelling that should appear, the right side lists what the
model tends to write instead.  Boosting in the decoder is configured elsewhere;
this module owns the data, the settings file and the finished-text corrector.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import threading
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable

_LOGGER = logging.getLogger(__name__)

MAX_ENTRIES = 500
MAX_WORD_LENGTH = 60
FORBIDDEN_CHARACTERS = frozenset("/:@#<>=")
STRENGTHS = ("low", "normal", "high")
DEFAULT_PRESETS = ("brands",)
DEFAULT_STRENGTH = "normal"


@dataclass(frozen=True)
class Entry:
    """One listed word plus the wrong forms the model writes for it."""

    word: str
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class Preset:
    """A constant word list in the same text format as the user's words."""

    key: str
    title: str
    text: str
    default: bool = False


_BRANDS = """# Smart home and media names
Alexa
Amazon Music
Apple TV
Aqara
Bluetooth
Bosch
Bose
Chromecast
Deezer
Denon
Dyson
Ecobee = echo b, echo bee, ecubee
Eufy
Fire TV
Frigate
Fritzbox = fritz box
Google Home
Govee
Grafana
Home Assistant
HomeKit
Homematic
IKEA
iRobot
Jellyfin = jelly fin, jellifant
Kodi
LIFX
Logitech
Marantz
Meross
MQTT
Nanoleaf = nano leaf
Netatmo
Netflix
Node-RED
Nuki
Osram
Philips Hue = phillips hue, phillips hugh, phillips you
Plex
Raspberry Pi
Reolink
Roborock = robo rock
Roomba
Shelly
Siemens
SmartThings
Somfy
Sonos
Spotify
Synology
Tado
Tapo
Tasmota
Tibber
Tidal
Tuya
UniFi
Velux
Wallbox
Xiaomi
Yamaha
Yeelight
YouTube
Zigbee = zig bee, zigby
Z-Wave = z wave
"""

_HOME_EN = """# Home words, English
dehumidifier
humidifier
thermostat
tumble dryer
conservatory
utility room
ensuite
gazebo
pergola
carport
irrigation
heat pump
underfloor heating
awning
skylight
chandelier
nightlight
inverter
robot vacuum
air purifier
air fryer
soundbar
subwoofer
hallway
balcony
kids room = kits room
table light
ceiling light
mirror light
plant light
curtains
heating
ventilation
projector
surround
playlist
shuffle
# bedroom, bathroom, mute, unmute, numbers and on/off phrases are left out on
# purpose: boosting them increased mix-ups in tests.
"""

_HOME_DE = """# Home words, German
Rollladen
Jalousie
Markise
Vorzelt
Steckdose
Stehlampe
Deckenleuchte
Lichterkette
Dunstabzugshaube
Wärmepumpe
Fußbodenheizung
Heizkörper
Lüftung
Luftentfeuchter
Waschküche
Hauswirtschaftsraum
Gästebad
Gästezimmer
Abstellraum
Dachboden
Terrasse
Wintergarten
Garagentor
Bewässerung
Saugroboter
Geschirrspüler
Wäschetrockner
Kaffeemaschine
"""

PRESETS: tuple[Preset, ...] = (
    Preset("brands", "Smart home and media names", _BRANDS, True),
    Preset("home_en", "Home words, English", _HOME_EN),
    Preset("home_de", "Home words, German", _HOME_DE),
)


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _clean(text: str) -> str:
    return _nfc(" ".join(text.split()))


def _bad_character(value: str) -> str | None:
    for char in value:
        if char in FORBIDDEN_CHARACTERS:
            return char
        if unicodedata.category(char) in ("Cc", "Cf", "Zl", "Zp"):
            return char
    return None


def _problem(number: int, text: str, message: str) -> str:
    return f"line {number}: {text!r}: {message}"


def _parse_line(line: str, number: int) -> tuple[Entry | None, str | None]:
    head, sep, tail = line.partition("=")
    word = _clean(head)
    if not word:
        return None, _problem(number, head, "empty word")
    if len(word) > MAX_WORD_LENGTH:
        return None, _problem(number, word, f"longer than {MAX_WORD_LENGTH} characters")
    bad = _bad_character(word)
    if bad is not None:
        if bad in FORBIDDEN_CHARACTERS:
            return None, _problem(number, word, f"{bad!r} is not allowed")
        return None, _problem(number, word, "control character is not allowed")
    if sum(1 for char in word if char.isalpha()) < 2:
        return None, _problem(number, word, "needs at least 2 letters")

    aliases: list[str] = []
    seen_aliases = {word.casefold()}
    if sep:
        for part in tail.split(","):
            alias = _clean(part)
            if not alias:
                continue
            if len(alias) > MAX_WORD_LENGTH:
                return None, _problem(
                    number, alias, f"alias longer than {MAX_WORD_LENGTH} characters"
                )
            bad = _bad_character(alias)
            if bad is not None:
                if bad in FORBIDDEN_CHARACTERS:
                    return None, _problem(number, alias, f"{bad!r} is not allowed")
                return None, _problem(number, alias, "control character is not allowed")
            folded = alias.casefold()
            if folded in seen_aliases:
                continue
            seen_aliases.add(folded)
            aliases.append(alias)
    return Entry(word, tuple(aliases)), None


def parse(text: str) -> tuple[tuple[Entry, ...], tuple[str, ...]]:
    """Parse word list text into entries and readable line-numbered problems."""
    entries: list[Entry] = []
    problems: list[str] = []
    seen_words: set[str] = set()
    normalised = text.replace("\r\n", "\n").replace("\r", "\n")
    for number, raw in enumerate(normalised.split("\n"), 1):
        raw = raw.replace("\t", " ")  # pasted from a spreadsheet
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if any(unicodedata.category(char) in ("Cc", "Cf", "Zl", "Zp") for char in raw):
            problems.append(f"line {number}: control character is not allowed")
            continue
        entry, problem = _parse_line(line, number)
        if problem is not None:
            problems.append(problem)
            continue
        assert entry is not None
        folded = entry.word.casefold()
        if folded in seen_words:
            continue
        if len(entries) >= MAX_ENTRIES:
            problems.append(
                f"line {number}: {entry.word!r}: more than {MAX_ENTRIES} entries"
            )
            continue
        seen_words.add(folded)
        entries.append(entry)
    return tuple(entries), tuple(problems)


@lru_cache(maxsize=None)
def preset_entries(preset: Preset) -> tuple[Entry, ...]:
    """Parsed entries of a constant preset."""
    return parse(preset.text)[0]


# --------------------------------------------------------------------------
# Sound key and corrector

_KEY_REPLACEMENTS = (
    ("sch", "S"),
    ("ph", "f"),
    ("th", "t"),
    ("ck", "k"),
    ("qu", "k"),
    ("q", "k"),
    ("ey", "i"),
    ("ie", "i"),
    ("ee", "i"),
    ("ea", "i"),
    ("y", "i"),
    ("j", "i"),
    ("c", "k"),
    ("z", "s"),
    ("ou", "u"),
    ("oo", "u"),
)

_TOKEN = re.compile(r"[^\W_]+(?:['’-][^\W_]+)*")
_PUNCTUATION = frozenset(".,!?;:")

#: Everyday words that sound like a preset entry (Roomba, UniFi, Markise); found
#: by running a dictionary through the presets.  An explicit alias still works.
_EVERYDAY = frozenset(
    (word,)
    for word in (
        *("rumba", "unify", "marquise"),
        "hitting",  # heating; only the command rules may change it, before a number
        *("böse", "tiber", "thuja", "tuja", "bosse", "dieser"),  # German
        *("bossé", "codée", "unifie", "unifié", "marrants"),  # French
        *("boze", "bosé", "bozze", "tappo"),  # Dutch, Spanish, Italian
        *("dizer", "disser", "boże", "bože", "kody", "kódy", "tuija"),  # others
    )
) | {("raspberry", "pie")}
_UMLAUTS = frozenset("äöü")


def key(s: str) -> str:
    """Sound key from the hotwords prototype; kept verbatim in its logic."""
    s = unicodedata.normalize("NFKD", s.lower().replace("ß", "ss"))
    s = "".join(ch for ch in s if ch.isalnum())
    for a, b in _KEY_REPLACEMENTS:
        s = s.replace(a, b)
    return re.sub(r"(.)\1+", r"\1", s)


def _token_tuple(value: str) -> tuple[str, ...]:
    return tuple(match.group(0).casefold() for match in _TOKEN.finditer(value))


def _inflected(span: tuple[str, ...], target: tuple[str, ...]) -> bool:
    """True when span is target plus a possessive or plural suffix."""
    if not span or len(span) != len(target) or span[:-1] != target[:-1]:
        return False
    last, base = span[-1], target[-1]
    if last in (base + "s", base + "es", base + "'s", base + "’s"):
        return True
    return base.endswith("y") and last == base[:-1] + "ies"


class Corrector:
    """One-pass longest-match spelling fixes for a word list snapshot."""

    def __init__(self, entries: Iterable[Entry]) -> None:
        self._entries = tuple(entries)
        self._canonical: dict[tuple[str, ...], str] = {}
        self._exact: dict[tuple[str, ...], str] = {}
        self._target_tokens: dict[str, tuple[str, ...]] = {}

        for entry in self._entries:
            tokens = _token_tuple(entry.word)
            if not tokens:
                continue
            self._canonical.setdefault(tokens, entry.word)
            self._target_tokens[entry.word] = tokens
        self._exact.update(self._canonical)
        for entry in self._entries:
            for alias in entry.aliases:
                tokens = _token_tuple(alias)
                if not tokens or tokens in self._canonical:
                    continue
                self._exact[tokens] = entry.word

        by_key: dict[str, set[str]] = {}
        for entry in self._entries:
            for form in (entry.word, *entry.aliases):
                sound = key(form)
                if len(sound) >= 4:
                    by_key.setdefault(sound, set()).add(entry.word)
        self._sound = {
            sound: next(iter(targets))
            for sound, targets in by_key.items()
            if len(targets) == 1
        }
        self._canonical_set = set(self._canonical)
        lengths = [len(tokens) for tokens in self._exact]
        lengths.extend(len(tokens) for tokens in self._target_tokens.values())
        # One more than listed, so a word the model splits in two is still found.
        self._max_tokens = max(lengths, default=0) + 1

    def _sound_match(
        self,
        text: str,
        starts: list[int],
        ends: list[int],
        index: int,
        count: int,
        span_tokens: tuple[str, ...],
    ) -> str | None:
        if span_tokens in self._canonical_set or span_tokens in _EVERYDAY:
            return None
        span = text[starts[index] : ends[index + count - 1]]
        sound = key(span)
        target = self._sound.get(sound)
        if target is None:
            return None
        target_tokens = self._target_tokens[target]
        joined = count != len(target_tokens)
        if len(sound) < (7 if joined else 4):
            return None
        if _inflected(span_tokens, target_tokens):
            return None
        if _UMLAUTS & set(span.lower()) and not _UMLAUTS & set(target.lower()):
            # An umlaut is heard, not guessed: "Dachböden" is not "Dachboden".
            return None
        return target

    def fix(self, text: str) -> str:
        if not text or not self._entries:
            return text
        text = _nfc(text)
        matches = list(_TOKEN.finditer(text))
        if not matches:
            return text
        starts = [match.start() for match in matches]
        ends = [match.end() for match in matches]
        lowers = tuple(match.group(0).casefold() for match in matches)
        count = len(matches)
        prefix = [0] * count
        for index in range(1, count):
            gap = text[ends[index - 1] : starts[index]]
            blocked = any(char in _PUNCTUATION for char in gap)
            prefix[index] = prefix[index - 1] + (1 if blocked else 0)

        out: list[str] = []
        last = 0
        index = 0
        while index < count:
            limit = min(self._max_tokens, count - index)
            replaced = False
            for size in range(limit, 0, -1):
                if size > 1 and prefix[index + size - 1] - prefix[index] > 0:
                    continue
                span_tokens = lowers[index : index + size]
                target = self._exact.get(span_tokens)
                if target is None:
                    target = self._sound_match(
                        text, starts, ends, index, size, span_tokens
                    )
                if target is None:
                    continue
                start = starts[index]
                end = ends[index + size - 1]
                original = text[start:end]
                if (
                    target == target.lower()
                    and target != target.upper()
                    and original.lower() == target.lower()
                ):
                    # Listed word is all lowercase and only the case differs:
                    # keep the speaker's capitalisation ("Turn on" stays).
                    replacement = original
                else:
                    replacement = target
                    if (
                        not text[:start].strip()
                        and original[:1].isupper()
                        and target == target.lower()
                        and target != target.upper()
                    ):
                        # A fix at the very start keeps a leading capital.
                        replacement = target[:1].upper() + target[1:]
                out.append(text[last:start])
                out.append(replacement)
                last = end
                index += size
                replaced = True
                break
            if not replaced:
                index += 1
        out.append(text[last:])
        return "".join(out)


# --------------------------------------------------------------------------
# Store


@dataclass(frozen=True)
class Snapshot:
    """Immutable settings plus the corrector built from them."""

    presets: tuple[str, ...]
    strength: str
    words: str
    entries: tuple[Entry, ...]
    problems: tuple[str, ...]
    corrector: Corrector
    commands: bool = True


def _build_snapshot(
    presets: Iterable[str], strength: str, words: str, commands: bool = True
) -> Snapshot:
    enabled = {key for key in presets if key in {p.key for p in PRESETS}}
    merged: dict[str, Entry] = {}
    for preset in PRESETS:
        if preset.key in enabled:
            for entry in preset_entries(preset):
                merged[entry.word.casefold()] = entry
    user_entries, problems = parse(words)
    for entry in user_entries:
        # Same word in user text replaces the preset entry entirely.
        merged[entry.word.casefold()] = entry
    entries = tuple(merged.values())
    ordered = tuple(p.key for p in PRESETS if p.key in enabled)
    return Snapshot(
        presets=ordered,
        strength=strength,
        words=words,
        entries=entries,
        problems=tuple(problems),
        corrector=Corrector(entries),
        commands=commands,
    )


def _validate_file(data: object) -> tuple[tuple[str, ...], str, str, bool]:
    if not isinstance(data, dict):
        raise ValueError("not a JSON object")
    version = data.get("version")
    if isinstance(version, bool) or version != 1:
        raise ValueError("unsupported version")
    presets = data.get("presets")
    strength = data.get("strength")
    words = data.get("words")
    if not isinstance(presets, list) or not all(
        isinstance(item, str) for item in presets
    ):
        raise ValueError("presets must be a list of names")
    if strength not in STRENGTHS:
        raise ValueError(f"unknown strength {strength!r}")
    if not isinstance(words, str):
        raise ValueError("words must be text")
    commands = data.get("commands", True)
    if not isinstance(commands, bool):
        raise ValueError("commands must be true or false")
    return tuple(presets), strength, words, commands


class WordStore:
    """Word list settings backed by a JSON file, safe across threads.

    ``path`` None keeps everything in memory (the CLI default without
    ``--words-file``); saving is then unavailable.  A missing file starts with
    defaults.  An unreadable or invalid file logs a warning and leaves the file
    untouched until the user saves.
    """

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path else None
        self._mutex = threading.Lock()
        self._snapshot = _build_snapshot(DEFAULT_PRESETS, DEFAULT_STRENGTH, "", True)
        self._booster = None
        if self.path is None:
            return
        loaded = self._load()
        if loaded is not None:
            presets, strength, words, commands = loaded
            self._snapshot = _build_snapshot(presets, strength, words, commands)

    @property
    def snapshot(self) -> Snapshot:
        return self._snapshot

    @property
    def booster(self):
        return self._booster

    @property
    def unboosted(self) -> tuple[str, ...]:
        booster = self._booster
        if booster is None:
            return ()
        try:
            return booster.plan(self._snapshot).unboosted
        except Exception:  # noqa: BLE001 - the page can live without the list
            _LOGGER.exception("could not list words not boosted by this model")
            return ()

    @property
    def can_save(self) -> bool:
        return self.path is not None

    def set_booster(self, booster) -> None:
        self._booster = booster

    def _load(self) -> tuple[tuple[str, ...], str, str, bool] | None:
        assert self.path is not None
        try:
            text = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        except (OSError, UnicodeError) as err:
            _LOGGER.warning(
                "cannot read word list %s: %s; using defaults", self.path, err
            )
            return None
        try:
            data = json.loads(text)
            presets, strength, words, commands = _validate_file(data)
        except (ValueError, TypeError) as err:
            _LOGGER.warning(
                "invalid word list file %s: %s; using defaults", self.path, err
            )
            return None
        known = {preset.key for preset in PRESETS}
        return tuple(p for p in presets if p in known), strength, words, commands

    def _write(self, payload: dict) -> None:
        assert self.path is not None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".words-", suffix=".tmp", dir=str(self.path.parent)
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, ensure_ascii=False))
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, self.path)
        except BaseException:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    def save(
        self,
        *,
        presets: Iterable[str] | None = None,
        strength: str | None = None,
        words: str | None = None,
        commands: bool | None = None,
    ) -> Snapshot:
        """Write the settings atomically, then publish the new snapshot."""
        with self._mutex:
            current = self._snapshot
            if presets is None:
                chosen_presets = current.presets
            else:
                known = {preset.key for preset in PRESETS}
                chosen_presets = tuple(key for key in presets if key in known)
            chosen_strength = current.strength if strength is None else strength
            if chosen_strength not in STRENGTHS:
                raise ValueError(f"unknown strength {chosen_strength!r}")
            chosen_words = current.words if words is None else words
            if not isinstance(chosen_words, str):
                raise ValueError("words must be text")
            chosen_commands = current.commands if commands is None else commands
            if not isinstance(chosen_commands, bool):
                raise ValueError("commands must be true or false")
            if self.path is None:
                raise OSError("no words file configured; changes cannot be saved")
            candidate = _build_snapshot(
                chosen_presets, chosen_strength, chosen_words, chosen_commands
            )
            payload = {
                "version": 1,
                "presets": list(candidate.presets),
                "strength": candidate.strength,
                "words": candidate.words,
                "commands": candidate.commands,
            }
            self._write(payload)
            # A failed write never reaches this line, so workers keep the old
            # snapshot; a successful write publishes one frozen snapshot.
            self._snapshot = candidate
            return candidate
