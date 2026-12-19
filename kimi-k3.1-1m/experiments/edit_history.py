"""One bounded lineage of completed prompts, layered on the public append gate.

The scheduler owns this object. Native storage owns the pages, recurrent
buffers and copy source. A digest only authorizes a native lookup.
"""
from dataclasses import dataclass

from experiments.session_prefix import AppendOnly, Ticket, digest_ids

APPEND = "trial/coolbase"
EDIT = "trial/coolreuse"
WINDOW = 1 << 20
PAGE = 64
KEEP = 4


@dataclass(frozen=True)
class Mark:
    length: int
    fingerprint: bytes


@dataclass
class Turn:
    ticket: Ticket
    parents: tuple[Mark, ...]
    injected: int = 0
    pending: Mark | None = None


class History:
    def __init__(self, identity):
        self.admission = AppendOnly(identity)
        self.clear()

    def clear(self):
        self.admission.flush()
        self.current = None
        self.committed = ()

    def open(self, ids, scope, mode, *, text_only=True):
        """Consume the previous lineage. A stale release cannot replace this one."""
        old = self.admission.last
        previous, self.committed = self.committed, ()
        self.current = None
        eligible = bool(text_only and mode in (APPEND, EDIT) and 0 < len(ids) <= WINDOW)
        ticket = self.admission.begin(ids, scope, mode if eligible else None, eligible)
        retained = ()
        if mode == EDIT and ticket.writable and old and ticket.scope == old.scope:
            if ticket.expected:
                # Strict extension already checked the complete previous input.
                retained = previous
            else:
                # Never reuse the final position required for new logits.
                for pos, mark in reversed(list(enumerate(previous))):
                    if mark.length < len(ids) and digest_ids(ids, mark.length) == mark.fingerprint:
                        ticket.namespace = old.namespace
                        ticket.expected = mark.length
                        retained = previous[:pos + 1]
                        break
        self.current = Turn(ticket, retained)
        return self.current

    def accepts(self, turn, length):
        return (turn is not None and turn is self.current
                and self.admission.may_restore(turn.ticket, length))

    def record_copy(self, turn, length, source):
        if not self.accepts(turn, length) or source is None:
            self.clear()
            raise RuntimeError("native restoration has no matching KDA copy")
        self.admission.restored(turn.ticket, length, cow_source=True)

    def can_save(self, turn, end, aligned):
        return (turn is not None and turn is self.current and turn.ticket.writable
                and turn.pending is None and turn.injected == end == turn.ticket.input_length
                and type(aligned) is int and 0 < aligned <= end and aligned % PAGE == 0)

    def stage(self, turn, ids, protected, recurrent):
        if not self.can_save(turn, len(ids), recurrent):
            return False
        ticket = turn.ticket
        if digest_ids(ids, len(ids)) != ticket.rendered_digest:
            self.clear()
            raise RuntimeError("rendered prompt changed during prefill")
        if not self.admission.stage(ticket, protected=protected, recurrent=recurrent,
                                    injected=turn.injected, page_size=PAGE):
            return False
        fingerprint = ticket.rendered_digest if protected == len(ids) else digest_ids(ids, protected)
        turn.pending = Mark(protected, fingerprint)
        return True

    def close(self, turn, *, success):
        if turn is None or turn is not self.current:
            return False
        self.current = None
        saved = self.admission.finish(turn.ticket, success=success and turn.pending is not None)
        if saved:
            lineage = tuple(p for p in turn.parents if p.length < turn.pending.length)
            self.committed = (lineage + (turn.pending,))[-KEEP:]
        return saved
