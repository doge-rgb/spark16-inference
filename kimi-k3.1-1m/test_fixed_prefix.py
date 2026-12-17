import unittest

from experiments.fixed_prefix import fixed_prefix
from experiments.session_prefix import AppendOnly


class Checks(unittest.TestCase):
    def setUp(self):
        self.base = list(range(256))
        self.id = "f" * 32
        self.write = "bench-fill-" + self.id
        self.read = "bench-read-" + self.id
        self.gate = fixed_prefix(AppendOnly, {"a":"shared","b":"shared","c":"separate"}, 3)(
            {k:"test" for k in ("target","draft","precision","tokenizer","template","layout")})

    def save(self, scope=None):
        t = self.gate.begin(self.base, scope or self.write, "a")
        self.assertEqual(0, t.expected)
        self.assertTrue(self.gate.stage(t, protected=256, recurrent=256, injected=256, page_size=64))
        self.assertTrue(self.gate.finish(t, success=True))
        return t

    def follow(self, option="b", count=1):
        return self.gate.begin(self.base + [8] * count, self.read, option)

    def test_successive_readers(self):
        root = self.save()
        for j, mode in enumerate(["b","a","b"], 1):
            t = self.follow(mode, j*64)
            self.assertEqual(t.namespace, root.namespace)
            self.assertFalse(t.writable)
            self.assertFalse(self.gate.may_restore(t, 192))
            self.gate.restored(t, 256, cow_source=True)
            self.assertFalse(self.gate.stage(t, protected=256, recurrent=256, injected=len(self.base)+j*64, page_size=64))
            self.assertFalse(self.gate.finish(t, success=True))
        self.assertEqual(0, self.follow().expected)

    def test_edits_and_isolation(self):
        for ids, salt, extra, eligible in (
            (self.base, self.read, "a", True),
            (self.base[:-1], self.read, "a", True),
            ([1] + self.base[1:] + [2], self.read, "a", True),
            (self.base + [2], self.read, "c", True),
            (self.base + [2], self.read, "missing", True),
            (self.base + [2], self.read, "a", False),
            (self.base + [2], "bench-read-" + "1" * 32, "a", True),
            (self.base + [2], "c16-" + self.id, "a", True)):
            root = self.save()
            t = self.gate.begin(ids, salt, extra, eligible)
            self.assertNotEqual(root.namespace, t.namespace)
            self.assertFalse(t.expected)
            self.assertFalse(self.follow().expected)

    def test_fail_closed(self):
        for cancel, evicted in [(True, False), (False, True)]:
            self.save()
            t = self.follow()
            if not evicted:
                self.gate.restored(t, 256, cow_source=True)
            self.assertFalse(self.gate.finish(t, success=not cancel))
            self.assertFalse(self.follow().expected)
        self.save()
        t = self.follow()
        self.gate.flush()
        self.assertFalse(self.gate.may_restore(t, 256))
        self.assertFalse(self.gate.finish(t, success=True))
        self.assertFalse(self.follow().expected)

    def test_interleaving(self):
        self.save()
        reader = self.follow()
        current = self.save()
        self.assertFalse(self.gate.finish(reader, success=True))
        self.assertEqual(current.namespace, self.follow().namespace)
        self.save("c16-" + self.id)
        self.assertFalse(self.follow().expected)
        plain = self.save("c16-" + self.id)
        t = self.gate.begin(self.base + [1], "c16-" + self.id, "a")
        self.assertEqual(plain.namespace, t.namespace)
        self.assertTrue(t.writable and self.gate.may_restore(t, 256))

    def test_parameters(self):
        for args in [({}, 3), ({"a":""}, 3), ({"a":"a"}, True), ({"a":"a"}, 1000)]:
            with self.assertRaises(ValueError):
                fixed_prefix(AppendOnly, *args)
