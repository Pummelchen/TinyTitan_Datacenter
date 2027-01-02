"""Small test checks that keep running under Python's optimized mode."""

from __future__ import annotations

from collections.abc import Container, Iterator
from contextlib import contextmanager
import re
from reprlib import repr as short_repr


def equal(actual: object, expected: object, message: str = "") -> None:
    if actual != expected:
        detail = f"{message}: " if message else ""
        raise AssertionError(f"{detail}expected {short_repr(expected)}, got {short_repr(actual)}")


def contains(item: object, collection: Container, *, absent: bool = False) -> None:
    if (item in collection) == absent:
        relation = "unexpectedly present in" if absent else "missing from"
        raise AssertionError(f"{item!r} {relation} {short_repr(collection)}")


@contextmanager
def raises(expected: type[Exception], match: str | None = None) -> Iterator[None]:
    try:
        yield
    except expected as error:
        if match is not None and re.search(match, str(error)) is None:
            raise AssertionError(f"{expected.__name__} text {str(error)!r} did not match {match!r}") from error
    else:
        raise AssertionError(f"expected {expected.__name__} to be raised")
