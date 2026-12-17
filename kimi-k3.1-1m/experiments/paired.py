"""C=1 matched comparisons. Failed or unmatched trials stay in the denominator."""
from collections import defaultdict
from statistics import median
import math


def orders(pairs):
    if type(pairs) is not int or pairs < 1:
        raise ValueError('invalid number of pairs')
    for i in range(pairs):
        for position,arm in enumerate('AB' if i%2==0 else 'BA'):
            yield i,position,arm


def bucket(n):
    if type(n) is not int or n<0: return 'not measured'
    for upper in (0,32,128,256,512,1024,2048):
        if n<=upper: return '<='+str(upper)
    return '>2048'


def summary(values):
    if not values: return None
    x=sorted(values)
    if not all(math.isfinite(v) for v in x):raise ValueError('nonfinite observation')
    return dict(n=len(x),p50=median(x),p95=x[math.ceil(.95*len(x))-1],worst_low=x[0],worst_high=x[-1])


def compare(records, required=5):
    """One cell only. Caller must keep model, client, endpoint and task fixed."""
    if type(required) is not int or required<5: raise ValueError('at least five pairs required')
    pairs=defaultdict(dict)
    for r in records:
        arm=r['arm']
        if arm not in ('A','B') or arm in pairs[r['pair']]:
            raise ValueError('bad or duplicate arm')
        pairs[r['pair']][arm]=r
    skipped={}
    bins=defaultdict(list)
    keys=['tokenizer_input_sha256','output_budget','reasoning_mode','seed','clients',
          'model','input_positions','server_limit']
    for i,pair in pairs.items():
        if set(pair)!={'A','B'}:
            skipped[i]='missing arm'
            continue
        a,b=pair['A'],pair['B']
        if any(x['status']!='ok' or x.get('quality')!='pass' or not x.get('stream_complete')
               for x in [a,b]):
            skipped[i]='failed, incomplete or unverified'
        elif (any(k not in a or k not in b or a[k]!=b[k] for k in keys)
              or a['clients']!=1 or not a['tokenizer_input_sha256']):
            skipped[i]='unmatched workload'
        elif ((a['position'],b['position'])!=((1,0) if i%2 else (0,1))):
            skipped[i]='incorrect order'
        elif any(not x.get('visible_e2e_to_done') or not x.get('ttft_seconds')
                 or not x.get('visible_text_tokens') for x in (a,b)):
            skipped[i]='missing timing'
        elif bucket(a['visible_text_tokens'])!=bucket(b['visible_text_tokens']):
            skipped[i]='different output buckets'
        elif not all(x.get('ids_sha256') for x in (a,b)):
            skipped[i]='missing output IDs'
        elif a['ids_sha256']!=b['ids_sha256']:
            skipped[i]='different output IDs'
        else:
            bins[bucket(a['visible_text_tokens'])].append((a,b))
    good=sum(map(len,bins.values()))
    result=dict(planned=len(pairs),valid=good,excluded=skipped,buckets={},
                status='partial' if skipped or good<required else 'screened')
    for key,group in bins.items():
        cell={'matched':len(group),'enough_pairs':len(group)>=required}
        for j,arm in enumerate('AB'):
            rows=[p[j] for p in group]
            cell[arm]={name:summary([x[name] for x in rows]) for name in
                       ['visible_e2e_to_done','ttft_seconds','visible_text_tokens']}
        cell['paired_e2e_ratio']=summary([b['visible_e2e_to_done']/a['visible_e2e_to_done']
                                          for a,b in group])
        cell['paired_ttft_s_saved']=summary([a['ttft_seconds']-b['ttft_seconds'] for a,b in group])
        result['buckets'][key]=cell
        if not cell['enough_pairs']: result['status']='partial'
    return result
