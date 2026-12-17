from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from experiments.whole_k import ANCHOR, CHANGE, patched_header, prepare_headers


class StripeBoundary(TestCase):
    def test_layout(self):
        for threads_k in (64, 128):
            for threads_n in (64, 128, 256):
                for k,n in ((3584,768),(384,3584)):
                    self.assertEqual(k % threads_k,0)
                    self.assertEqual(n % threads_n,0)
                    rows=k//threads_k
                    for grid in (24,48,72,96,128):
                        for active in range(1,129):
                            cols=active*n//threads_n
                            iters=rows*((cols+grid-1)//grid)
                            self.assertEqual(iters%rows,0)
                            self.assertGreaterEqual(iters*grid,rows*cols)
                            self.assertLess((iters-rows)*grid,rows*cols)
                            blocks_used=(rows*cols+iters-1)//iters
                            self.assertLessEqual(blocks_used,grid)
                            self.assertEqual((rows*cols)%rows,0)
                            self.assertGreater(rows*cols-(blocks_used-1)*iters,0)

    def test_fail_closed(self):
        old='prefix\n'+ANCHOR+'\nend'
        self.assertEqual(patched_header(old).replace(CHANGE,''),old)
        for invalid in (old*2,'no such statement'):
            with self.assertRaises(ValueError):patched_header(invalid)
        with TemporaryDirectory() as src, TemporaryDirectory() as dst:
            p=Path(src)/'marlin_moe'
            p.mkdir()
            (p/'marlin_template.h').write_text(old)
            with self.assertRaises(ValueError):prepare_headers(src,dst)
            self.assertEqual((p/'marlin_template.h').read_text(),old)
