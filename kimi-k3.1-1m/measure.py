"""Time one compatible streamed text request without storing input or output.

The caller provides a local JSON array of chat messages. Use a fresh synthetic
input and the same maximum output for a matched comparison. This client reports
the visible stream boundary. It does not check semantic accuracy.
"""
import argparse
from datetime import datetime, timezone
import http.client
import json
from pathlib import Path
import socket
import time
from urllib.parse import urlsplit

SERVE_ID='Kimi-K3.1-Pro-DERISKED-v2'
LIMIT=1<<20

def events(source):
    pending=[]
    for raw in source:
        line=raw.decode('utf-8').rstrip('\n\r')
        if line.startswith('data:'):
            pending.append(line[5:].lstrip(' '))
        elif not line and pending:
            yield '\n'.join(pending)
            pending=[]
    if pending:yield '\n'.join(pending)

def summarize(source,start,clock=time.perf_counter):
    first=last=None
    usage={}
    reason=None
    wrong_model=False
    extra=False
    text_events=0
    for payload in events(source):
        now=clock()
        if payload=='[DONE]':
            last=now
            break
        data=json.loads(payload)
        if 'error' in data:return {'status':'failed','error':'server event'}
        if 'model' in data and data['model']!=SERVE_ID:wrong_model=True
        if data.get('usage'):usage=data['usage']
        for choice in data.get('choices',[]):
            delta=choice.get('delta') or {}
            if choice.get('index',0)!=0 or any(delta.get(k) for k in ('reasoning','reasoning_content','tool_calls')):
                extra=True
            if isinstance(delta.get('content'),str) and delta['content']:
                if first is None:first=now
                text_events+=1
            if choice.get('finish_reason'):reason=choice['finish_reason']
    n=usage.get('completion_tokens')
    hidden=(usage.get('completion_tokens_details') or {}).get('reasoning_tokens')
    cache=(usage.get('prompt_tokens_details') or {}).get('cached_tokens')
    valid=(not wrong_model and not extra and hidden in (0,None) and
            isinstance(n,int) and n>1 and first is not None and last is not None
            and last>first>=start and reason in ('stop','length') and text_events>1)
    return dict(status='ok' if valid else 'partial',finish=reason if reason in ('length','stop') else None,
        prompt_tokens=usage.get('prompt_tokens'),completion_tokens=n,cached=cache,reasoning=hidden,
        ttft_seconds=round(first-start,6) if first is not None else None,
        duration_seconds=round(last-start,6) if last is not None else None,
        visible_tokens_per_second=round((n-1)/(last-first),4) if valid else None,
        end_to_end_tokens_per_second=round(n/(last-start),4) if valid else None)

def connection(uri,seconds):
    kind={'http':http.client.HTTPConnection,'https':http.client.HTTPSConnection}.get(uri.scheme)
    if kind is None or uri.username or uri.password or uri.query or uri.fragment or not uri.hostname:
        raise ValueError('invalid API origin')
    return kind(uri.hostname,uri.port,timeout=seconds)

def send(uri,suffix,body=None,stream=False):
    msg=json.dumps(body,ensure_ascii=False,separators=(',',':')).encode() if body is not None else None
    conn=connection(uri,10800 if stream else 300)
    path=uri.path.rstrip('/')+suffix
    try:
        start=time.perf_counter()
        conn.connect()
        conn.sock.setsockopt(socket.SOL_SOCKET,socket.SO_KEEPALIVE,1)
        option=getattr(socket,'TCP_KEEPIDLE',getattr(socket,'TCP_KEEPALIVE',None))
        if option is not None:conn.sock.setsockopt(socket.IPPROTO_TCP,option,45)
        conn.request('GET' if msg is None else 'POST',path,msg,{'Content-Type':'application/json'})
        reply=conn.getresponse()
        if reply.status!=200:raise RuntimeError('HTTP '+str(reply.status))
        return summarize(reply,start) if stream else json.load(reply)
    finally:conn.close()

def run(uri,messages,maximum,expected):
    if not isinstance(messages,list) or not messages:raise ValueError('empty messages')
    if any(not isinstance(m,dict) or not isinstance(m.get('content'),str) or
           m.get('role') not in ('user','assistant','system') for m in messages):
        raise ValueError('invalid message')
    candidates=[m.get('max_model_len') for m in send(uri,'/models')['data'] if m['id']==SERVE_ID]
    if candidates!=[LIMIT]:raise RuntimeError('unexpected capacity')
    base=dict(model=SERVE_ID,messages=messages,reasoning_effort='none')
    counted=send(uri,'/tokenize',base)
    size=counted['count']
    if size!=len(counted['tokens']) or not 2<=maximum<=LIMIT-size:
        raise ValueError('invalid allocation')
    if expected is not None and size!=expected:raise ValueError('input shape mismatch')
    del counted
    params=dict(base,stream=True,stream_options={'include_usage':True},temperature=0,max_tokens=maximum)
    stamp=datetime.now(timezone.utc).isoformat()
    result=send(uri,'/chat/completions',params,True)
    result.update(utc=stamp,server_limit=LIMIT,input_positions=size,output_budget=maximum,
                  clients=1,quality='not measured',model=SERVE_ID)
    if result['status']=='ok':
        # K3 API usage omits the three generation-stub positions.
        if (result['prompt_tokens']!=size-3 or result['cached']!=0 or
                result['reasoning']!=0 or result['completion_tokens']>maximum):
            result['status']='partial'
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',default='http://127.0.0.1:8000/v1')
    parser.add_argument('messages',type=Path,help='private file containing a JSON array')
    parser.add_argument('--max-output',type=int,default=3072)
    parser.add_argument('--expect-input',type=int)
    args=parser.parse_args()
    try:
        out=run(urlsplit(args.base),json.loads(args.messages.read_text()),args.max_output,args.expect_input)
    except (ValueError,RuntimeError,OSError,KeyError,TypeError,http.client.HTTPException) as exc:
        out=dict(status='failed',error=type(exc).__name__)
    print(json.dumps(out,indent=2))
    return 0 if out['status']=='ok' else 1

if __name__=='__main__':raise SystemExit(main())
