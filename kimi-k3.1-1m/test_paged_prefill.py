from math import ceil
from unittest import TestCase
from experiments.paged_prefill import row_plan


class PagePlan(TestCase):
    def test_fixed_geometry(self):
        self.assertEqual(row_plan(1045504,64,18,"native"),
                         [(0,18),(18,36),(36,54),(54,64)])
        self.assertEqual(row_plan(1045504,64,18,"compact"),
                         [(0,16),(16,32),(32,48),(48,64)])
        self.assertEqual(row_plan(524288,64,37,"compact"),[(0,32),(32,64)])
        self.assertEqual(row_plan(262144,64,64,"compact"),[(0,64)])
        self.assertEqual(row_plan(786432,64,24,"compact"),[(0,24),(24,48),(48,64)])

    def test_slab_and_extent(self):
        for n in (2048,2049,4097,65536,262145,524289,786432,1045504,1048576):
            for rows in (16,32,64,128):
                for native in range(8,rows+1):
                    for method in ("compact","balanced","wide"):
                        plan=row_plan(n,rows,native,method)
                        start=0
                        for lo,hi in plan:
                            count=hi-lo
                            self.assertEqual(lo,start)
                            self.assertTrue(0<count<=rows)
                            self.assertEqual(count%8,0)
                            score=4*count*ceil(n/256)*256
                            table=4*ceil(n/64)*(count//8)
                            self.assertLessEqual(score+table,n*(4*native+132))
                            if method=="compact":self.assertLessEqual(count,native)
                            start=hi
                        self.assertEqual(start,rows)

    def test_invalid_shapes(self):
        for args in [(262144,64,7,"compact"),(2047,64,64,"compact"),
                     (1048577,16,16,"native"),(262144,65,64,"compact"),
                     (262144,64,65,"native"),(262144,64,True,"native"),
                     (262144,64,64,"arbitrary")]:
            with self.assertRaises(ValueError):row_plan(*args)
