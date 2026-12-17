import unittest
from experiments.session_prefix import AppendOnly, digest_ids


class SessionTests(unittest.TestCase):
    salt = "c16-" + "a"*32
    prompt = list(range(270))

    def setUp(self):
        self.gate = AppendOnly(dict(target="t", draft="d", precision="p", tokenizer="u",
                                    template="c", layout="l"))
        self.head = self.gate.begin(self.prompt, self.salt)
        assert self.stage(self.head)
        self.assertTrue(self.gate.finish(self.head, success=True))

    def stage(self, t, **changes):
        params = dict(protected=256, recurrent=256, injected=t.input_length, page_size=64)
        return self.gate.stage(t, **(params | changes))

    def test_append_and_shared_pages(self):
        t = self.gate.begin(self.prompt+[1], self.salt)
        self.assertEqual((t.expected,t.namespace),(256,self.head.namespace))
        for invalid in (0, 128, 257, 320):
            self.assertFalse(self.gate.may_restore(t, invalid))
        with self.assertRaises(ValueError):
            self.gate.restored(t, 256, cow_source=False)
        self.gate.restored(t, 256, cow_source=True)
        self.assertEqual(t.restored, 256)
        self.assertTrue(self.stage(t))
        self.assertTrue(self.gate.finish(t, success=True))

    def test_mutation_including_untracked_tail(self):
        for i in [1, 129, 267]:
            self.setUp()
            changed = self.prompt + [1]
            changed[i] += 1
            t = self.gate.begin(changed, self.salt)
            self.assertNotEqual(t.namespace,self.head.namespace)
            self.assertEqual(t.expected,0)

    def test_nonappend(self):
        for ids,salt,extra in [(self.prompt[:-5], self.salt,None),
                               (self.prompt, self.salt,None),
                               (self.prompt+[1], "c16-"+"b"*32,None),
                               (self.prompt+[1], self.salt,"new-adapter")]:
            self.setUp()
            self.assertEqual(self.gate.begin(ids,salt,extra).expected,0)

    def test_no_session_no_write(self):
        for salt in ("",None,"c16-b","test","c16-"+"a"*33):
            t = self.gate.begin(self.prompt, salt)
            self.assertFalse(t.writable)
            self.assertFalse(self.stage(t))

    def test_isolation_and_stale_completions(self):
        a = self.gate.begin(self.prompt+[1],self.salt)
        self.assertTrue(self.stage(a))
        b = self.gate.begin(self.prompt+[1,2],self.salt)
        self.assertEqual(b.expected,0)
        self.assertFalse(self.gate.may_restore(a,256))
        self.assertNotEqual(a.namespace,b.namespace)
        self.assertFalse(self.gate.finish(a, success=True))
        self.assertTrue(self.stage(b))
        self.gate.flush()
        self.assertFalse(self.gate.finish(b, success=True))

    def test_no_decode_or_inconsistent_publication(self):
        for change in [dict(protected=320,recurrent=320),dict(injected=269),
                       dict(recurrent=255),dict(protected=255,recurrent=255),
                       dict(protected=0,recurrent=0)]:
            t = self.gate.begin(self.prompt, self.salt)
            self.assertFalse(self.stage(t, **change))
            self.assertFalse(self.gate.finish(t, success=True))

    def test_cancel_then_cold_rebuild(self):
        t = self.gate.begin(self.prompt+[1],self.salt)
        self.assertTrue(self.stage(t))
        self.assertFalse(self.gate.finish(t,success=False))
        u = self.gate.begin(self.prompt+[1,2],self.salt)
        self.assertEqual(u.expected,0)
        self.assertTrue(self.stage(u))
        self.assertTrue(self.gate.finish(u,success=True))
        self.assertEqual(self.gate.begin(self.prompt+[1,2,3],self.salt).expected,256)

    def test_key_encoding(self):
        self.assertEqual(digest_ids([1,2,3],2),digest_ids([1,2],2))
        with self.assertRaises(ValueError):
            digest_ids([1],2)
        with self.assertRaises(ValueError):
            AppendOnly({"target":"t"})


if __name__ == "__main__":
    unittest.main()
