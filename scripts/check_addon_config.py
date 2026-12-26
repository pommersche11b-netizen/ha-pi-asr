"""Local Home Assistant add-on config sanity check.

The official linter (ghcr.io/frenck/action-addon-linter) needs the HA add-on
schema; this script encodes the subset this add-on uses so the gate can run
without network access.  It is deliberately strict: unknown top-level keys are
reported, because HA silently ignores typos.

    python scripts/check_addon_config.py wyoming-parakeet/config.yaml
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import yaml

REQUIRED = (
    "name",
    "version",
    "slug",
    "description",
    "arch",
    "startup",
    "boot",
    "options",
    "schema",
)
ALLOWED_ARCH = {"aarch64", "amd64", "armv7", "armhf", "i386"}
OPTIONAL = {
    "init",
    "ingress",
    "ingress_port",
    "panel_icon",
    "panel_title",
    "ports",
    "ports_description",
    "discovery",
    "hassio_api",
    "homeassistant_api",
    "host_network",
    "auth_api",
    "stdin",
    "legacy",
    "map",
    "devices",
    "uart",
    "usb",
    "webui",
    "watchdog",
    "image",
    "url",
    "stage",
    "tmpfs",
    "backup",
    "backup_exclude",
    "advanced",
    "apparmor",
    "kernel_modules",
    "environment",
}
VALID_STARTUP = {"initialize", "system", "services", "application", "once"}
VALID_BOOT = {"auto", "manual"}
SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,62}$")
VERSION_RE = re.compile(r"^\d+\.\d+\.\d+$")


def check(config_path: Path) -> list[str]:
    errors: list[str] = []
    config = yaml.safe_load(config_path.read_text())
    if not isinstance(config, dict):
        return ["config.yaml is not a mapping"]

    for key in REQUIRED:
        if key not in config:
            errors.append(f"missing required key: {key}")

    unknown = set(config) - set(REQUIRED) - OPTIONAL
    for key in sorted(unknown):
        errors.append(f"unknown key (HA would ignore it): {key}")

    slug = str(config.get("slug", ""))
    if not SLUG_RE.match(slug):
        errors.append(f"bad slug: {slug!r}")

    version = str(config.get("version", ""))
    if not VERSION_RE.match(version):
        errors.append(f"version must be x.y.z, got {version!r}")

    arch = config.get("arch") or []
    if not arch:
        errors.append("arch must not be empty")
    for item in arch:
        if item not in ALLOWED_ARCH:
            errors.append(f"unsupported arch: {item!r}")

    if config.get("startup") not in VALID_STARTUP:
        errors.append(f"bad startup: {config.get('startup')!r}")
    if config.get("boot") not in VALID_BOOT:
        errors.append(f"bad boot: {config.get('boot')!r}")

    ports = config.get("ports") or {}
    if not isinstance(ports, dict):
        errors.append("ports must be a mapping")
    else:
        for key, value in ports.items():
            if not re.match(r"^\d+/tcp$|^\d+/udp$", str(key)):
                errors.append(f"bad port key: {key!r} (want '10300/tcp')")
            if not isinstance(value, int):
                errors.append(f"bad port value for {key}: {value!r}")

    discovery = config.get("discovery") or []
    if not isinstance(discovery, list):
        errors.append("discovery must be a list")

    options = config.get("options") or {}
    schema = config.get("schema") or {}
    if not isinstance(options, dict) or not isinstance(schema, dict):
        errors.append("options and schema must be mappings")
        return errors

    for key in options:
        if key not in schema:
            errors.append(f"option {key!r} has no schema entry")

    for key, rule in schema.items():
        rule_str = str(rule)
        optional = rule_str.endswith("?")
        if optional:
            rule_str = rule_str[:-1]
        if key not in options:
            if not optional:
                errors.append(f"schema entry {key!r} has no default in options")
            continue
        if rule_str.startswith("list("):
            allowed = rule_str[len("list(") : -1].split("|")
            if str(options[key]) not in allowed:
                errors.append(f"default {options[key]!r} not in {rule_str}")
        elif rule_str.startswith("int("):
            lo, hi = (int(part) for part in rule_str[len("int(") : -1].split(","))
            value = options[key]
            if not isinstance(value, int) or not lo <= value <= hi:
                errors.append(f"default {value!r} outside {rule_str}")
        elif rule_str == "bool":
            if not isinstance(options[key], bool):
                errors.append(f"default {options[key]!r} is not a boolean")

    # SPEC section 6: no image key in v0.1 - HA builds the Dockerfile locally.
    if "image" in config:
        errors.append("image: must not be set in v0.1 (HA builds locally)")

    for lang in ("en", "de"):
        translation = config_path.parent / "translations" / f"{lang}.yaml"
        if not translation.is_file():
            errors.append(f"missing translation file: {translation.name}")
            continue
        try:
            text = yaml.safe_load(translation.read_text()) or {}
        except yaml.YAMLError as err:
            errors.append(f"translations/{lang}.yaml is not valid YAML: {err}")
            continue
        entries = text.get("configuration") if isinstance(text, dict) else None
        if not isinstance(entries, dict):
            errors.append(f"translations/{lang}.yaml has no configuration mapping")
            continue
        for key in options:
            if key not in entries:
                errors.append(f"option {key!r} lacks a translation in {lang}.yaml")
            elif not isinstance(entries[key], dict) or not entries[key].get("name"):
                errors.append(f"option {key!r} has no name in {lang}.yaml")

    if (config_path.parent / "Dockerfile").is_file() is False:
        errors.append("Dockerfile missing next to config.yaml")

    for doc in ("DOCS.md", "CHANGELOG.md", "run.sh", "requirements.txt"):
        if not (config_path.parent / doc).is_file():
            errors.append(f"missing {doc} next to config.yaml")

    return errors


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    path = Path(argv[0] if argv else "wyoming-parakeet/config.yaml")
    errors = check(path)
    if errors:
        print(f"FAIL {path}")
        for error in errors:
            print(f"  - {error}")
        return 1
    print(f"OK {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
