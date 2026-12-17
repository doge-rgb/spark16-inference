import unittest
from experiments.front_pipeline import ordered_branches


class Forward(unittest.TestCase):
    def test_boundary(self):
        for concurrent in (True, False):
            for fail in (True, False):
                trace = []
                class Rows:
                    def __getitem__(self, view):
                        self_test.assertEqual(view, (slice(None), slice(768)))
                        return "gate"

                self_test = self
                front = Rows()
                ticket = object()
                target = object()

                def post(x):
                    self.assertIs(x, front)
                    trace.append("post")
                    return ticket

                def finish(item):
                    self.assertIs(item, ticket)
                    trace.append("finish")
                    return "router", "latent"

                def local(x, y):
                    self.assertEqual(x, "gate")
                    self.assertIs(y, target)
                    trace.append("shared")
                    if fail:
                        raise IOError("local failure")

                args = front, target, local, post, finish, concurrent
                if fail:
                    with self.assertRaises(IOError):
                        ordered_branches(*args)
                else:
                    self.assertEqual(ordered_branches(*args), ("router", "latent"))
                self.assertEqual(trace, (["post", "shared", "finish"] if concurrent
                                         else ["post", "finish", "shared"]))


if __name__ == "__main__":
    unittest.main()
