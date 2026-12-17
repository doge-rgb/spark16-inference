from hashlib import sha256
import unittest
from experiments import projection_layout as layouts


class Layout(unittest.TestCase):
    def test_locked(self):
        self.assertEqual(sha256(layouts.HEADER.read_bytes()).hexdigest(), layouts.DIGEST)

    def test_dimensions(self):
        self.assertEqual(layouts.ROW_BYTES, (4 * (112 + 448), 112 * 4 + 448 * 2, 896 * 2))
        for size in layouts.ROW_BYTES:
            self.assertEqual(size % 16, 0)
        self.assertEqual(5 * layouts.ROW_BYTES[1], 3 * layouts.ROW_BYTES[0])


if __name__ == "__main__":
    unittest.main()
