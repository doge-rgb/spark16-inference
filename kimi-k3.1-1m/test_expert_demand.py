from experiments.expert_demand import describe, per_expert_bytes, token_tile
import unittest


def rows(n, split):
    return ([[i if i < split else -1 for i in range(16)] for _ in range(n)],
            [[-1 if i < split else i for i in range(16)] for _ in range(n)])


class ShardDemand(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(per_expert_bytes(),2193408)
        self.assertEqual([token_tile(i) for i in (1,8,128,512,1024,4096)],[8,8,8,32,48,64])
        for n in [1,3,4,8,16]:
            for m in [0,7,8,9,16]:
                data=describe(*rows(n,m))[n]
                self.assertEqual(data["distinct"],16)
                self.assertEqual(data["left"]["assigned"],n*m)
                self.assertEqual(data["right"]["assigned"],n*(16-m))
                self.assertEqual(data["heavier"],max(m,16-m))
                self.assertEqual(data["ideal_even"],8)
                self.assertEqual(data["left"]["active_tiles"],m*((n+7)//8))

    def test_widths(self):
        x,y=rows(8,8)
        for i,v in enumerate(x):
            for j in range(8):v[j]+=i*8
        result=describe(x,y,[1,2,4,6,8])
        self.assertEqual([v['distinct'] for v in result.values()],[16,24,40,56,72])
        self.assertEqual(result[8]["heavier_bytes"],64*per_expert_bytes())
        with self.assertRaises(ValueError):describe(x,y,[0])
        with self.assertRaises(ValueError):describe(x,y,[4,4])
        y[-1][0]=0
        with self.assertRaises(ValueError):describe(x,y,[1])

    def test_invalid(self):
        for col,value in [(0,1),(0,448),(0,-1),(0,True),(0,3.2),(15,31)]:
            a,b=rows(1,8)
            a[0][col]=value
            with self.assertRaises(ValueError):describe(a,b)
        a,b=rows(8,8)
        with self.assertRaises(ValueError):describe(a,b[:-1])
        with self.assertRaises(ValueError):describe(a+[[]],b+[[]])
        with self.assertRaises(ValueError):describe([],[])
