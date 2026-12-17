from itertools import product
from types import SimpleNamespace as Bag
import unittest

from experiments.verify_gate import WIDTHS, capped_kwargs, check_width, greedy_reference, prefix_length


class VerifyGateTests(unittest.TestCase):
    def test_early_rejection(self):
        for pattern in product((False, True), repeat=7):
            for width in WIDTHS:
                k=next((i for i,y in enumerate(pattern) if not y),7)
                self.assertEqual(prefix_length(pattern,width),min(k,width-1))
                draft=list(range(20,28))
                predicted=[21+j if ok else 51+j for j,ok in enumerate(pattern)]+[58]
                result=greedy_reference(draft,predicted,width)
                self.assertEqual(len(result),min(k+1,width))
                self.assertEqual(result[-1],predicted[len(result)-1])
                self.assertEqual(result[:-1],draft[1:len(result)])
                predicted[width:]=[0]*(8-width)
                draft[width:]=[-1]*(8-width)
                self.assertEqual(result,greedy_reference(draft,predicted,width))

    def test_shape_and_width(self):
        for n in (None,True,0,1,5,7,9,2.0):
            with self.assertRaises(ValueError):check_width(n)
        for v in ([True]*8,[True]*6,[0]*7):
            with self.assertRaises(ValueError):prefix_length(v,4)
        with self.assertRaises(ValueError):greedy_reference([1],[2],2)

    def test_reject_unsupported_modes(self):
        executor=Bag(verify_epilogue=None,_simulated_correct_len=None,gamma=7,verify_num_draft_tokens=8)
        gate=Bag(layout=object(),device=object())
        def tensor(*shape):return Bag(shape=shape,device=gate.device,ndim=len(shape))
        kw=dict(bs=1,folded_accept=False,layout=None,sampling_info=Bag(is_all_greedy=True),
                draft_tokens=tensor(1,7),verify_ids_2d=tensor(1,8),target_logits=tensor(8,163840),
                prefix_lens=tensor(1))
        self.assertIs(capped_kwargs(executor,gate,kw)['layout'],gate.layout)
        self.assertIsNone(kw['layout'])
        for k,v in [('layout',object()),('bs',2),('folded_accept',True),
                    ('sampling_info',Bag(is_all_greedy=False)),('target_logits',tensor(4,4096)),
                    ('draft_tokens',tensor(1,6)),('simulate_bonus_sampling_info',object())]:
            with self.assertRaises(ValueError):capped_kwargs(executor,gate,dict(kw,**{k:v}))
        for k,v in [('verify_epilogue',object()),('_simulated_correct_len',3),('gamma',3)]:
            with self.assertRaises(ValueError):capped_kwargs(Bag(**dict(vars(executor),**{k:v})),gate,kw)
