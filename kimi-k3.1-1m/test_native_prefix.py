import unittest
from experiments.fixed_prefix import fixed_prefix
from experiments.native_prefix import native_cache_salt
from experiments.session_prefix import AppendOnly


class NativeKey(unittest.TestCase):
    def setUp(self):
        self.gate = fixed_prefix(AppendOnly, {"a":"x", "b":"x", "c":"y"}, 3)(
            {k:"fixture" for k in ("target","draft","precision","tokenizer","template","layout")})
        self.suffix = "a" * 32
        self.write = "bench-fill-" + self.suffix
        self.read = "bench-read-" + self.suffix
        self.ids = list(range(64))

    def key(self, ticket, salt, fixed=True):
        return ticket.namespace, native_cache_salt(ticket, salt) if fixed else salt

    def prime(self):
        t = self.gate.begin(self.ids, self.write, "a")
        self.assertTrue(self.gate.stage(t, protected=64, recurrent=64, injected=64, page_size=64))
        self.assertTrue(self.gate.finish(t, success=True))
        return t

    def test_both_key_fields(self):
        original = self.prime()
        for _ in range(3):
            t = self.gate.begin(self.ids+[99], self.read, "b")
            self.assertNotEqual(self.key(original, self.write, False), self.key(t, self.read, False))
            self.assertEqual(self.key(original, self.write), self.key(t, self.read))
            self.gate.restored(t, 64, cow_source=True)
            self.assertFalse(self.gate.finish(t, success=True))
        fourth = self.gate.begin(self.ids+[99], self.read, "b")
        self.assertNotEqual(self.key(original, self.write), self.key(fourth, self.read))
        self.assertEqual(native_cache_salt(fourth, self.read), self.read)

    def test_isolation(self):
        for ids, salt, layout in ((self.ids+[1],self.read,"c"), ([5]*65,self.read,"b"),
                                  (self.ids+[1],"bench-read-"+"1"*32,"b")):
            original = self.prime()
            t = self.gate.begin(ids, salt, layout)
            self.assertEqual(native_cache_salt(t, salt), salt)
            self.assertNotEqual(self.key(original, self.write), self.key(t, salt))
        original = self.prime()
        self.assertNotEqual(self.key(original,self.write), self.key(self.prime(),self.write))
        with self.assertRaises(ValueError):
            native_cache_salt(original, self.read)
        normal = "c16-" + self.suffix
        self.assertEqual(native_cache_salt(self.gate.begin(self.ids, normal, "a"), normal), normal)
