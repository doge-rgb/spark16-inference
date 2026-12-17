from math import prod
from types import SimpleNamespace as Bag
import unittest
from unittest.mock import Mock

from experiments import chain_verify as chain


class Tensor:
    def __init__(self, shape, dtype="bf16"):
        self.device, self.is_cuda = "cuda", True
        self.shape, self.ndim = tuple(shape), len(shape)
        self.dtype, self.packed = dtype, True

    def stride(self, i):
        return 1 if i == -1 else None

    def numel(self):
        return prod(self.shape)

    def is_contiguous(self):
        return self.packed


class ChainCase(unittest.TestCase):
    def setUp(self):
        self.torch = Bag(cuda=Bag(get_device_capability=lambda d:(12, 1)),
                         bfloat16="bf16", float32="f32", int32="i32", Tensor=Tensor)
        self.backend = Bag(accept_lens_pool=None, _replayssm_ring_ok=Mock(return_value=True))
        layer = Bag(num_q_heads=6, num_k_heads=6, num_v_heads=6,
                    head_q_dim=128, head_k_dim=128, head_v_dim=128,
                    A_log=Tensor((1,1,6,1),"f32"), dt_bias=Tensor((768,),"f32"),
                    conv_weights=Tensor((2304,4),"f32"), bias=None, lower_bound=-5.0)
        self.args = dict(layer=layer, mixed_qkv=Tensor((8,2304)), draft_token_num=8,
                         retrieve_next_token=None, retrieve_next_sibling=None,
                         retrieve_parent_token=None, intermediate_state_cache=None,
                         cache_indices=Tensor((1,),"i32"), intermediate_state_indices=Tensor((1,),"i32"),
                         a=Tensor((1,8,768)), b=Tensor((1,8,6)), conv_states=Tensor((4,3,2304)),
                         ssm_states=Tensor((4,6,128,128),"f32"),
                         intermediate_conv_window_cache=Tensor((4,8,3,2304)),
                         replayssm_rawv=Tensor((4,6,16,128)), replayssm_rawk=Tensor((4,6,16,128)),
                         replayssm_g=Tensor((4,6,16,128),"f32"), replayssm_beta=Tensor((4,6,16),"f32"))

    def check(self, **kw):
        return chain.eligible(self.backend,self.torch,dict(self.args,**kw))

    def test_exact_scope(self):
        self.assertTrue(self.check())
        for key,value in (("mixed_qkv",Tensor((16,2304))), ("draft_token_num",4),
                          ("retrieve_next_sibling",True), ("retrieve_parent_token",True),
                          ("intermediate_state_cache",True), ("replayssm_rawv",None),
                          ("replayssm_rawv",Tensor((3,6,16,128))),
                          ("ssm_states",Tensor((4,6,128,128))),
                          ("cache_indices",Tensor((2,),"i32")), ("b",Tensor((1,8,6),"f32"))):
            self.assertFalse(self.check(**{key:value}),key)
        self.backend._replayssm_ring_ok.return_value=False
        self.assertFalse(self.check())
        self.backend._replayssm_ring_ok.return_value=True
        self.args["intermediate_conv_window_cache"].packed=False
        self.assertFalse(self.check())

    def test_preserve_arithmetic(self):
        self.torch.cuda.get_device_capability=lambda d:(10,0)
        self.assertFalse(self.check())
        self.torch.cuda.get_device_capability=lambda d:(12,1)
        self.args['layer'].conv_weights.dtype="bf16"
        self.assertFalse(self.check())
        self.args['layer'].conv_weights.dtype="f32"
        self.args['layer'].lower_bound=None
        self.assertFalse(self.check())
        self.args['layer'].lower_bound=-5.
        self.assertTrue(self.check())
        self.backend.accept_lens_pool=object()
        self.assertFalse(self.check())

    def test_fail_closed(self):
        with self.assertRaises(RuntimeError):
            chain.bind_chain(chain,lambda:True,lambda i:None)


if __name__=="__main__":unittest.main()
