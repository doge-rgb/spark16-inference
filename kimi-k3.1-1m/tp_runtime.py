"""Portable, rank-local SGLang TP16 / EP2 adaptation for the pinned K3.1 checkpoint."""
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
import os
import shutil
import tempfile

import compat
import owner_cache
from topology import GROUPS

@contextmanager
def local_collectives():
    saved={name:os.environ.get(name) for name in ('NCCL_IB_HCA','NCCL_IB_SUBNET_AWARE_ROUTING','NCCL_ALGO')}
    try:
        os.environ.update(NCCL_IB_HCA='='+os.environ['K3_SWITCH_HCAS'],NCCL_IB_SUBNET_AWARE_ROUTING='0')
        os.environ.pop('NCCL_ALGO',None)
        yield
    finally:
        for name,old in saved.items():
            if old is None:os.environ.pop(name,None)
            else:os.environ[name]=old

def initialize_group(group):
    import torch
    import torch.distributed as dist
    from sglang.srt.distributed.device_communicators.pynccl import PyNcclCommunicator, StatelessProcessGroup
    if hasattr(group,'k3_group'):return group.k3_group
    if dist.get_world_size()!=16 or group.world_size!=16 or dist.get_rank()!=group.rank_in_group:
        raise RuntimeError('requires a single 16-rank TP world')
    rank=group.rank_in_group
    class OnCurrentStream(PyNcclCommunicator):
        def _resolve_stream(self):return torch.cuda.current_stream()
    # Gloo uses sorted process ranks. Assign the NCCL ranks in physical
    # pair order independently so both groups own the same three layers
    # in a given slot. Bootstrap with a fixed-width byte tensor.
    class Ordered(StatelessProcessGroup):
        def __init__(self,members,rendezvous):
            self.rank=members.index(rank)
            self.world_size=len(members)
            self.root=members[0]
            self.rendezvous=rendezvous

        def broadcast_obj(self,uid,src):
            if src!=0:raise ValueError('only group bootstrap is supported')
            data=torch.tensor(list(uid.internal),device='cpu',dtype=torch.int8)
            dist.broadcast(data,src=self.root,group=self.rendezvous)
            for j,item in enumerate(data.tolist()):uid.internal[j]=item
            return uid

    for ranks in GROUPS:
        cpu=dist.new_group(sorted(ranks),backend='gloo')
        if rank in ranks:selected=Ordered(ranks,cpu)
    slot=selected.rank
    with tempfile.TemporaryDirectory() as d,local_collectives():
        lib=shutil.copyfile(os.environ['SGLANG_NCCL_SO_PATH'],str(Path(d)/'intra.so'))
        comm=OnCurrentStream(selected,torch.cuda.current_device(),library_path=lib)
        if not comm.available or comm.world_size!=8 or slot!=comm.rank:raise RuntimeError('local group initialization failed')
        comm.disabled=False
    group.k3_group=(slot,comm)
    return group.k3_group

def current_group():
    from sglang.srt.models.kimi_k3 import get_parallel
    return initialize_group(get_parallel().tp_group)

def assemble_rows(tensor,comm):
    import torch
    parts=tensor.new_empty((8,*tensor.shape))
    comm.all_gather(parts,tensor.contiguous())
    return parts.movedim(0,-2).flatten(-2)

def localize(linear,slot,dim):
    import torch
    weight=linear.weight
    if tuple(weight.shape)!=dim or weight.dtype!=torch.bfloat16:
        raise ValueError('incompatible projection')
    local=dim[0]//8
    weight.data=weight.new_empty((local,dim[1]))
    def load(param,tensor,*args,**kwargs):
        if tensor.shape!=dim or tensor.dtype!=weight.dtype or param is not weight:
            raise ValueError('wrong checkpoint tensor')
        param.data.copy_(tensor.chunk(8,dim=0)[slot])
        param.has_k3_rows=True
    weight.weight_loader=load

def projections(module):
    import torch
    expert=module.KimiK3MoE
    init,merge,front=expert.__init__,expert._merge_front_weights,expert._fused_front
    @wraps(init)
    def setup(block,*args,**kwargs):
        init(block,*args,**kwargs)
        slot,comm=current_group()
        rank=module.get_parallel().tp_group.rank_in_group
        e=block.experts
        if (not block.use_latent_moe or e.moe_tp_size!=8
                or (e.moe_ep_rank,e.moe_tp_rank)!=divmod(rank,8)):
            raise RuntimeError('wrong expert layout')
        for linear,dim in [(block.gate,(896,7168)),(block.routed_expert_down_proj,(3584,7168)),
                           (block.routed_expert_up_proj,(7168,3584))]:
            localize(linear,slot,dim)
        layer=block.routed_expert_up_proj
        single=layer.forward
        @wraps(single)
        def project(*args,**kwargs):
            values,bias=single(*args,**kwargs)
            if bias is not None:raise RuntimeError('unexpected up-projection bias')
            return assemble_rows(values,comm),None
        layer.forward=project
        block.local_gather=comm
    @wraps(merge)
    def consolidate(block):
        for linear in (block.gate,block.routed_expert_down_proj,block.routed_expert_up_proj):
            if not getattr(linear.weight,'has_k3_rows',False):raise RuntimeError('incomplete checkpoint')
        merge(block)
        if (not block._front_fp32 or block._front_shard is not None or
                tuple(block._front_sizes)!=(768,112,448)):
            raise RuntimeError('unexpected router precision or shape')
        block._derived_weight_cache_error='Restart to change a sharded checkpoint'
    @wraps(front)
    def parallel_front(block,hidden_states,cast_routed=True):
        shared,scores,latent=front(block,hidden_states,cast_routed=False)
        joint=torch.cat([scores,latent],dim=-1)
        out=assemble_rows(joint,block.local_gather).unflatten(-1,(8,joint.size(-1)))
        logits,routed=out.split((scores.size(-1),latent.size(-1)),dim=-1)
        routed=routed.flatten(-2)
        if cast_routed and block._moe_front_needs_dense_bf16:routed=routed.to(hidden_states.dtype).contiguous()
        return shared,logits.flatten(-2),routed
    expert.__init__,expert._merge_front_weights,expert._fused_front=setup,consolidate,parallel_front

def register():
    hook=compat._register_lazy_post_import
    for path,patch in [
        ('arg_groups.overrides',compat._patch_kimi_k31_overrides_for_sm121),
        ('arg_groups.kimi_k3_hook',compat._patch_kimi_k3_spec_sm121),
        ('hf_transformers.config',compat._patch_speculators_dspark_config),
        ('model_loader.weight_utils',compat._patch_streaming_safetensors),
        ('model_loader.loader',compat._patch_loader_no_prefetch_streaming),
        ('layers.quantization.marlin_utils_fp4',compat._patch_inplace_marlin_mxfp4),
        ('models.kimi_k3',projections),
    ]:hook('sglang.srt.'+path,patch)
    for name in ('triton_sparse_mla','triton_sparse_mla_decode'):
        hook('sglang.kernels.ops.attention.dsa.'+name,compat._patch_triton_sparse_mla_smem)
    layout=os.environ.get('K3_HEAD_LAYOUT','separate')
    if layout=='resident6':
        # The daily path keeps native full-sized layer buffers. Never install
        # the owner-only cell size or scratch allocator in this process.
        from daily_runtime import install
        install(hook)
        return
    if layout=='session':
        from session_runtime import install
        install(hook)
    if layout in ('joined', 'session'):
        from joined_heads import exchange
        owner_cache.exchange=exchange
    elif layout!='separate':
        raise ValueError('Unknown attention head layout')
    owner_cache.install(hook,current_group)
