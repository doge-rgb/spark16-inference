"""One append-only prefix per worker. GPU pages and state belong to the runtime.

A ticket is an authorization to *try* the native hybrid lookup. Only an exact
full-state match can be adopted. No page numbers or pointers are cached here.
"""
from array import array
from dataclasses import dataclass
from hashlib import sha256
import json
import re


def digest_ids(ids, stop):
    """Hash the actual templated IDs, using one fixed integer encoding."""
    import sys
    if not 0 <= stop <= len(ids):
        raise ValueError("invalid token span")
    data = array("I", ids[:stop])
    if data.itemsize != 4:
        raise RuntimeError("expected 32-bit unsigned tokens")
    if sys.byteorder == "big":
        data.byteswap()
    return sha256(data).digest()


def signature(items):
    return sha256(json.dumps(items, separators=(",", ":"), sort_keys=True,
                             ensure_ascii=True, allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class Checkpoint:
    scope: str
    namespace: str
    input_length: int
    rendered_digest: bytes
    boundary: int


@dataclass
class Ticket:
    scope: str
    namespace: str
    input_length: int
    rendered_digest: bytes
    expected: int
    generation: int
    writable: bool
    boundary: int = 0
    restored: int = 0


class AppendOnly:
    """Call on the scheduler thread in the same order on all tensor ranks.

    The most recently admitted writer owns publication. A second request
    cannot see a running writer's pages, even with an identical session salt.
    Releasing an old writer after a cancellation or a flush has no effect.
    """

    def __init__(self, identity):
        required = {"target", "draft", "precision", "tokenizer", "template", "layout"}
        if not required.issubset(identity) or not all(identity[k] for k in required):
            raise ValueError("incomplete cache identity")
        self.domain = signature(identity)
        self.generation = 0
        self.last = None

    def flush(self):
        self.generation += 1
        self.last = None

    def begin(self, ids, salt, extra=None, eligible=True):
        writable = bool(eligible and isinstance(salt, str)
                        and re.fullmatch(r"c16-[0-9a-f]{32}", salt) and len(ids))
        scope = signature([self.domain, salt, extra]) if writable else ""
        previous = self.last
        self.flush()
        expected = 0
        namespace = signature([self.domain, self.generation, scope])
        if (writable and previous is not None and previous.scope == scope
                and len(ids) > previous.input_length
                and digest_ids(ids, previous.input_length) == previous.rendered_digest):
            namespace = previous.namespace
            expected = previous.boundary
        return Ticket(scope, namespace, len(ids), digest_ids(ids, len(ids)) if writable else b"",
                      expected, self.generation, writable)

    def may_restore(self, ticket, length):
        return bool(ticket and ticket.writable and length > 0
                    and ticket.generation == self.generation and ticket.expected == length)

    def restored(self, ticket, length, *, cow_source):
        if not cow_source or not self.may_restore(ticket, length):
            raise ValueError("inconsistent recurrent state at matched prefix")
        ticket.restored = length

    def stage(self, ticket, *, protected, recurrent, injected, page_size):
        # Nothing past the rendered prompt is eligible, even on an accepted
        # speculative branch. All components must reference the same grid.
        if not (ticket and ticket.writable and ticket.generation == self.generation
                and 0 < protected == recurrent <= ticket.input_length == injected
                and page_size > 0 and protected % page_size == 0):
            return False
        ticket.boundary = protected
        return True

    def finish(self, ticket, *, success):
        if ticket is None or ticket.generation != self.generation:
            return False
        self.flush()
        if not (success and ticket.writable and ticket.boundary):
            return False
        self.last = Checkpoint(ticket.scope, ticket.namespace, ticket.input_length,
                               ticket.rendered_digest, ticket.boundary)
        return True
