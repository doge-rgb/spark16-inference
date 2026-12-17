"""Adapter for a storage backend keyed independently by namespace and salt."""

def native_cache_salt(ticket, incoming):
    """Normalize the two diagnostic verbs only after the gate admitted a ticket.

    The namespace binds the identity, authorized layout group, experiment ID and
    fill generation. It is identical for successful readers of this fill only.
    Keep the original user salt on ordinary traffic and on rejected readers.
    """
    filling = getattr(ticket, "fixed_fill", False) and ticket.writable
    reading = getattr(ticket, "fixed_read", False) and not ticket.writable and ticket.expected > 0
    if not filling and not reading:
        return incoming
    import re
    verb = "fill" if filling else "read"
    if (filling and reading or not isinstance(incoming, str)
            or not re.fullmatch("bench-" + verb + "-[0-9a-f]{32}", incoming)
            or not re.fullmatch("[0-9a-f]{64}", ticket.namespace)):
        raise ValueError("invalid scope on admitted diagnostic ticket")
    return "fixed-" + ticket.namespace
