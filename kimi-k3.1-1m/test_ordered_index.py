"""Scalar oracle for cutoff ties and physical page reuse. No GPU claims."""
import random
import unittest

from experiments.paged_selection import stripe_length
from experiments.ordered_index import install


def take(pairs, count):
    return sorted(pairs, key=lambda p: (-p[0], p[1]))[:count]


def oracle(scores, length, pages, count=2048):
    selected=sorted(p for _,p in take(((scores[i],i) for i in range(length)),count))
    answer=[pages[i//64]*64+i%64 for i in selected]
    return answer+[-1]*(count-len(answer))


def striped(scores, length, pages, count=2048):
    parts=[]
    for rank in range(8):
        n=stripe_length(length,rank)
        ids=[(i//64*8+rank)*64+i%64 for i in range(n)]
        parts.extend(take(((scores[i],i) for i in ids),count))
    positions=sorted(i for _,i in take(parts,count))
    result=[pages[i//64]*64+i%64 for i in positions]
    return result+[-1]*(count-len(result))


class OrderedIndex(unittest.TestCase):
    def test_ties_and_reused_pages(self):
        rng=random.Random(92181)
        n=65537
        table=list(range(1,(n+63)//64+1))
        for scores in ([0]*n,[rng.randrange(-15,16) for i in range(n)]):
            for length in (0,1,63,64,65,512,2047,2048,2049,4095,65537,65530,4097,2176):
                rng.shuffle(table)
                self.assertEqual(oracle(scores,length,table),striped(scores,length,table))
                if length>=2048 and scores[0]==0 and len(set(scores))==1:
                    first=oracle(scores,length,table)
                    self.assertEqual(first[-1],table[31]*64+63)

    def test_reduce_in_global_index_order(self):
        # Sender-major order would retain positions 512..575 ahead of 64.
        scores=[0]*1024
        table=list(range(16))
        self.assertEqual(striped(scores,1024,table,65),list(range(65)))

    def test_explicit_install(self):
        regs={}
        install(regs.__setitem__)
        self.assertEqual(list(regs),['sglang.srt.layers.attention.dsa.dsa_topk_backend'])


class ExtraSlots(unittest.TestCase):
    def test_tied_positions_across_a_full_window(self):
        rng=random.Random(4872)
        for scores in ([0]*2200,[rng.randrange(0,8) for _ in range(2200)],[0]*2112+[5]*88):
            for n in (0,9,2048,2100,2112,2113,2130,2200):
                pages=list(range(1,36))
                rng.shuffle(pages)
                self.assertEqual(oracle(scores,n,pages),striped(scores,n,pages))

    def test_transform_uses_original_lengths(self):
        from types import SimpleNamespace as Obj
        from unittest.mock import Mock, patch
        from experiments.ordered_index import paged_positions
        fake=Obj(int32="int32",float32="float32",zeros_like=Mock(return_value="zero"))
        lens=Obj(shape=(8,),dtype=fake.int32)
        for extra in (-64,0,1,64,4096,4097):
            width=(1<<20)+extra
            ops=Mock()
            scores=Obj(shape=(8,width),dtype=fake.float32,
                       stride=lambda i: 1 if i else (width+3)//4*4,
                       new_empty=Mock(return_value="out"))
            with patch.dict("sys.modules",torch=fake):
                if extra>4096:
                    with self.assertRaises(ValueError):
                        paged_positions(ops,scores,lens,2048,64,"plan")
                    continue
                self.assertEqual(paged_positions(ops,scores,lens,2048,64,"plan"),"out")
            if extra>0:
                ops.topk_transform_ragged_v2.assert_called_once_with(scores,lens,
                    out_offsets="zero",out_indices="out",deterministic=True)
                ops.topk_transform_paged_v2.assert_not_called()
            else:
                ops.topk_transform_paged_v2.assert_called_once_with(scores,lens,
                    None,"out",64,"plan",deterministic=True)
                ops.topk_transform_ragged_v2.assert_not_called()
