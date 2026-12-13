"""Score eight sets of six heads against one Kimi top-k selection per switch.

Use only with replicated index queries and identical physical token locations.
An owner provides the canonical selection, including the ordering of ties.
The logit projection, top-k width and KV precision are unchanged.
"""

def exchange(call, pos, comm, q_nope, q_rope, kv, indices, owns, **options):
    import torch
    rows,heads,width=q_nope.shape
    if not rows:
        return call(q_nope=q_nope,q_rope=q_rope,kv=kv,indices=indices,**options)
    if (heads,width,q_rope.shape)!=(6,512,(rows,6,64)) or comm.world_size!=8 or comm.rank!=pos:
        raise ValueError('unsupported head layout')
    if q_nope.dtype!=torch.bfloat16 or q_rope.dtype!=torch.bfloat16 or indices.dtype!=torch.int32:
        raise ValueError('expected BF16 query and int32 indices')
    if indices.shape[:2]!=(rows,1) or options.get('return_lse') or any(
            options.get(k) is not None for k in ('lengths','topk_length')):
        raise ValueError('unsupported score shape')
    # [shard,row,head,d]. Only move the query and its rotary tail.
    query=torch.cat([q_nope,q_rope],dim=-1)
    sharded=query.new_empty((8,rows,heads,576))
    comm.all_gather(sharded,query)
    if owns:
        combined=sharded.transpose(0,1).reshape(rows,48,576)
        ans=call(q_nope=combined[...,:512],q_rope=combined[...,512:],kv=kv,
                 indices=indices,**options)
        if ans.shape!=(1,rows,48,512) or ans.dtype!=q_nope.dtype:
            raise RuntimeError('unexpected DSA output')
        pieces=ans.view(rows,8,heads,width).transpose(0,1).contiguous()
    else:
        pieces=query.new_zeros((8,rows,heads,width))
    out=query.new_empty((rows,heads,width))
    comm.reduce_scatter(out,pieces)
    return out.unsqueeze(0)
