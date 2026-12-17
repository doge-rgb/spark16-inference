"""Exact distributed key selection for a single eight-row DSpark verify.

Experimental, opt-in. Each switch has its own full FP8 key bank. Distribute
64-token pages inside it, retain all local top-2048 sets, gather (score, id)
pairs, and select 2048 from their union. The approximations here are those of
the original quantized indexer. The default can resolve cutoff ties differently.
The ordered option resolves ties by logical position before translation.
"""

def stripe_length(n,slot):
    """Integer reference for round-robin assignments of 64-token pages."""
    if n<0 or not 0<=slot<8:raise ValueError('bad position or rank')
    whole,part=divmod(n,512)
    return whole*64+min(64,max(0,part-64*slot))


def select_keys(slot,comm,q,bank,weight,table,lens,sms,observe=None,*,ordered=False):
    import torch
    from sglang.srt.layers.attention.dsa.utils import (
        resolve_paged_mqa_logits_metadata_fn,resolve_fp8_paged_mqa_logits_fn)
    from sglang.kernels.ops.attention.dsv4.topk import (
        topk_transform_paged_candidates_v2,topk_transform_ragged_v2)
    rows,k=8,2048
    if (comm.rank!=slot or comm.world_size!=8 or q.shape!=(8,32,128) or
            bank.shape[1:]!=(64,1,132) or weight.shape!=(8,32) or
            lens.dtype!=torch.int32 or lens.numel()!=rows or table.ndim!=2 or
            table.shape[0] not in (1,8) or table.dtype!=torch.int32):
        raise ValueError('This experiment requires 8 query rows, 32 heads and 64-token FP8 pages')
    # Verify output is causal. Handle a last page that ends inside this rank,
    # and stripes that are empty in the graph-capture or short-prompt case.
    lengths=lens.reshape(-1)
    lengths=(lengths>>9)*64+((lengths&511)-slot*64).clamp(0,64)
    base=table[:1]
    if base.shape[1]%8:
        base=torch.nn.functional.pad(base,(0,(-base.shape[1])%8),value=0)
    pages=base[:,slot::8].contiguous()
    pages=torch.where(lengths[-1:].view(1,1)>0,pages,0)
    ctx=lengths.clamp_min(1).reshape(1,rows)
    schedule=resolve_paged_mqa_logits_metadata_fn()(ctx,64,sms)
    scores=resolve_fp8_paged_mqa_logits_fn()(
        q.unsqueeze(0),bank,weight,ctx,pages,schedule,pages.shape[1]*64,clean_logits=False)
    # Invalid positions are tagged -1 by the candidate kernel. The two
    # int32 words preserve the whole FP32 score and global token position.
    part=table.new_empty((rows,k,2))
    topk_transform_paged_candidates_v2(scores,lengths,out_candidates=part,
        world=8,rank=slot,page_bits=6,deterministic=ordered)
    union=part.new_empty((8,rows,k,2))
    comm.all_gather(union,part)
    values,ids=union.transpose(0,1).reshape(rows,k*8,2).unbind(-1)
    values=values.contiguous().view(torch.float32).masked_fill_(ids<0,-torch.inf)
    if ordered:
        from .ordered_index import ordered_union,logical_order
        values,ids=ordered_union(values,ids)
    out=table.new_empty((rows,k))
    topk_transform_ragged_v2(values,lengths.new_full((rows,),8*k),
        out_offsets=torch.zeros_like(lengths),out_indices=out,deterministic=ordered)
    logical=ids.gather(1,out.long())
    # For a short sequence retain the original chronological filler order.
    trivial=torch.arange(k,dtype=torch.int32,device=table.device)[None,:]
    n=lens.view(rows,1)
    logical=torch.where(n<=k,torch.where(trivial<n,trivial,-1),logical)
    if ordered:logical=logical_order(logical)
    if observe is not None:observe(logical)
    page=table[:1].expand(rows,-1).gather(1,(logical.clamp_min(0)>>6).long())
    return torch.where(logical>=0,page*64+(logical&63),-1)


def register_key_striping(hook,lookup,*,ordered=False,policy=None):
    import functools
    def patch(module):
        original=module.Indexer._get_topk_paged
        seen=set()
        @functools.wraps(original)
        def verify(self,forward_batch,layer_id,q_fp8,weights,metadata):
            table=metadata.get_page_table_64()
            pool=module.get_token_to_kv_pool()
            if (not forward_batch.forward_mode.is_target_verify() or
                    metadata.get_seqlens_int32().numel()!=1 or
                    q_fp8.shape!=(8,32,128) or weights.shape!=(8,32,1) or
                    metadata.get_seqlens_expanded().numel()!=8 or
                    self.num_init_tokens or self.num_local_tokens or
                    self.index_topk!=2048 or self.fp4_index_k or metadata.dcp_size!=1 or
                    self.paged_mqa_logits_backend.is_cutedsl() or
                    metadata.topk_transform_method.name!='PAGED' or metadata.force_unfused_topk or
                    not metadata.topk_backend.should_use_topk_v2() or
                    pool.index_page_size!=64 or table.shape[1]<512):
                return original(self,forward_batch,layer_id,q_fp8,weights,metadata)
            if policy is not None and not policy.stripe(layer_id):
                return original(self,forward_batch,layer_id,q_fp8,weights,metadata)
            slot,comm=lookup()
            cache=self._get_index_k_read_buffer(pool,layer_id).view(-1,64,1,132)
            if layer_id not in seen:
                seen.add(layer_id)
                print(f'StripedSelection layer={layer_id} page=64 slot={slot}',flush=True)
            return select_keys(slot,comm,q_fp8,cache,weights.squeeze(-1),table,
                               metadata.get_seqlens_expanded(),self.sm_count,ordered=ordered)
        module.Indexer._get_topk_paged=verify
    hook('sglang.srt.layers.attention.dsa.dsa_indexer',patch)
