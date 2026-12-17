"""Reuse one immutable prompt checkpoint across a bounded diagnostic comparison.

Use inside the append-only policy from session_prefix. Native storage, locks,
eviction, copying and cancellation stay with the runtime. A successful reader
never publishes its suffix. A missing or invalidated checkpoint ends the trial.
Only use an equivalence group after proving the same prefill representation.
"""
import re


def fixed_prefix(base, groups, max_reads=16):
    if (type(max_reads) is not int or not 1 <= max_reads <= 64 or
            not isinstance(groups, dict) or not groups or
            not all(isinstance(k, str) and k and isinstance(v, str) and v
                    for k, v in groups.items())):
        raise ValueError("supply explicit equivalent prompt layouts and a read bound")
    groups = dict(groups)

    class Fixed(base):
        _source = None
        _remaining = 0

        def flush(self):
            self._source = None
            self._remaining = 0
            super().flush()

        def begin(self, ids, salt, extra=None, eligible=True):
            mode = re.fullmatch(r"bench-(fill|read)-([0-9a-f]{32})", salt or "") if isinstance(salt, str) else None
            if mode is None:
                return super().begin(ids, salt, extra, eligible)
            group = groups.get(extra) if isinstance(extra, str) else None
            reader = mode[1] == "read"
            previous, left = self.last, self._remaining
            if not reader:
                self.flush()
            # A list is a separate scope from every ordinary string key.
            ticket = super().begin(ids, "c16-" + mode[2], ["fixed", group],
                                   eligible and group is not None)
            if reader:
                ticket.writable = False
                if not ticket.expected or left <= 0 or not previous:
                    ticket.expected = 0
                    # Never let a denied reader address the old native tree.
                    ticket.namespace = "disabled-" + str(ticket.generation)
                    return ticket
                self._source, self._remaining = previous, left - 1
                ticket.fixed_read = True
            else:
                ticket.fixed_fill = True
            return ticket

        def may_restore(self, ticket, length):
            if not getattr(ticket, "fixed_read", False):
                return super().may_restore(ticket, length)
            return bool(ticket.generation == self.generation and self._source
                        and ticket.namespace == self._source.namespace
                        and not ticket.writable and length > 0
                        and self._source.boundary == ticket.expected == length)

        def finish(self, ticket, *, success):
            if ticket is None or ticket.generation != self.generation:
                return False
            if getattr(ticket, "fixed_read", False):
                source, left = self._source, self._remaining
                ok = success and self.may_restore(ticket, ticket.restored) and not ticket.boundary
                self.flush()
                if ok and left:
                    self.last, self._remaining = source, left
                return False
            committed = super().finish(ticket, success=success)
            if committed and getattr(ticket, "fixed_fill", False):
                self._remaining = max_reads
            return committed

    return Fixed
