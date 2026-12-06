"""The model-facing form of the credential-carrying `env`/`headers` mappings.

Both connection families hand a model its whole entry, and both carry a
credential in a mapping: `mcp:` in `env` and `headers`, `rest-api:` in `env`.
A model that reads one of those literals has the secret in its context, its
turn record and every later provider request — so the rule is one rule, and it
lives here rather than in either family's tool module:

* `shown` returns a reference as written and a literal as empty;
* `kept_hidden` reads that empty value back as "the file's literal" on a full
  set, or `set(get())` would delete what `get` could not show;
* `unresolved` names the references that resolve to nothing yet, which is the
  fact a `ready` link hides until the child's first call fails.

**The rule is `show_api_key`'s**, the same one `model_set`/`rest_api_set` use
for a single credential, so the three tools cannot disagree about what a
reference is.  **And "is this still a reference" is `unresolved_reference`'s**,
the single reader of that question, with `resolve_secret` making a variable
that *does* resolve stop appearing here.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from slife2.libs.host.config import resolve_secret, unresolved_reference
from slife2.libs.host.model_config import show_api_key


def shown(values: Mapping[str, str] | None) -> dict[str, str] | None:
    """One `env`/`headers` mapping as a model may see it.

    A well-formed `${VAR}` comes back as written; anything else — a literal, or
    a malformed reference the chain could never resolve — comes back empty.
    The value's own spelling is kept rather than `show_api_key`'s normalized
    one, because a reference with a space around it still resolves and
    `set(get())` is a no-op only when it is handed the spelling the file holds.
    """
    if values is None:
        return None
    return {key: value if show_api_key(value) else "" for key, value in values.items()}


def kept_hidden(
    values: Mapping[str, str] | None, before: Mapping[str, Any] | None
) -> dict[str, str] | None:
    """A set's mapping with the literals its `get` could not show left in place.

    **An empty value cannot be told from a hidden literal**, so the file
    decides: a key the entry already has, whose value `get` hides, keeps that
    value.  A reference is shown by `get`, so an empty one is the caller
    clearing it; a key the file does not have is a new empty value and is
    dropped, because an environment entry with no value is not a setting.
    """
    if values is None:
        return None
    previous = before if isinstance(before, Mapping) else {}
    kept: dict[str, str] = {}
    for key, value in values.items():
        existing = previous.get(key)
        if (
            value == ""
            and isinstance(existing, str)
            and existing
            and not show_api_key(existing)
        ):
            # A literal `get` hid: the caller was handed "" and passed it back,
            # so the file's value is the one it meant to keep.
            kept[key] = existing
        elif value:
            kept[key] = value
    return kept or None


def unresolved(*mappings: Mapping[str, Any] | None) -> list[str]:
    """Every reference in these mappings that resolves to nothing yet, sorted.

    **Named where it is written and not saved for the call that fails.**  A
    `${VAR}` nothing resolves to is not an error — the loader keeps the
    reference and `resolved_env` omits it with a warning — but the warning is
    in a log the model does not read, and the place the omission surfaces is a
    child that starts without its key one turn later.  The field is the
    difference between that and knowing now, and each name is a value the model
    can fix.
    """
    found = {
        reference
        for values in mappings
        for value in (values or {}).values()
        if (reference := unresolved_reference(resolve_secret(value)))
    }
    return sorted(found)


__all__ = ["kept_hidden", "shown", "unresolved"]
