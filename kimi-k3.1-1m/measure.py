"""Time one compatible streamed text request without storing input or output.

The caller provides a local JSON array of chat messages. Use a fresh synthetic
input and the same maximum output for a matched comparison. This client reports
the visible stream boundary. It does not check semantic accuracy.
"""
import argparse
from datetime import datetime, timezone
import http.client
import hashlib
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

def _count(value):
    return value if type(value) is int and value >= 0 else None


def distribution(values):
    """Milliseconds, nearest-rank percentiles. Empty sets stay unmeasured."""
    import math
    xs = sorted(values)
    result = {"count": len(xs)}
    for key, q in (("p50_ms", .5), ("p95_ms", .95), ("max_ms", 1.)):
        result[key] = round(xs[math.ceil(q * len(xs)) - 1], 6) if xs else None
    return result


def emitted_tpot_ns(stamps, count):
    """Accept one server monotonic timestamp per *emitted* token, in ns."""
    if not stamps or _count(count) is None or len(stamps) != count:
        raise ValueError("missing emitted timestamps")
    if any(_count(t) is None for t in stamps) or any(b < a for a,b in zip(stamps,stamps[1:])):
        raise ValueError("invalid emitted timestamps")
    return distribution([(b-a) / 1e6 for a,b in zip(stamps,stamps[1:])])


def summarize(source, start, clock=time.perf_counter, *, count_text=None, agent=False, review=None):
    """Read one SSE stream. Optional retokenization happens after DONE.

    The historical usage-based fields are emitted only for unambiguous plain
    text. A tool or reasoning stream needs an independent visible-token counter.
    """
    times, parts = [], []
    reasoning, tools, thought_times = [], {}, []
    usage = {}
    finish = done = None
    wrong = False
    previous = start
    for payload in events(source):
        now = clock()
        if now < previous:
            raise ValueError("non-monotonic clock")
        previous = now
        if payload == "[DONE]":
            done = now
            break
        data = json.loads(payload)
        if "error" in data:
            return {"status": "failed", "error": "server event"}
        wrong |= data.get("model", SERVE_ID) != SERVE_ID
        usage = data.get("usage") or usage
        choices = data.get("choices") or []
        wrong |= len(choices) > 1
        for choice in choices:
            delta = choice.get("delta") or {}
            wrong |= choice.get("index", 0) != 0
            content = delta.get("content")
            if content:
                if not isinstance(content, str):
                    wrong = True
                else:
                    parts.append(content)
                    times.append(now)
            thinking = delta.get("reasoning_content") or delta.get("reasoning")
            if thinking:
                if not isinstance(thinking, str):
                    wrong = True
                else:
                    reasoning.append(thinking)
                    thought_times.append(now)
            calls = delta.get("tool_calls") or []
            if delta.get("function_call"):
                calls = [{"function": delta["function_call"]}]
            for call in calls:
                fn = call.get("function") or {}
                slot = tools.setdefault(call.get("index", 0), [[], []])
                for i, key in enumerate(("name", "arguments")):
                    if fn.get(key):
                        slot[i].append(fn[key])
            finish = choice.get("finish_reason") or finish

    n = _count(usage.get("completion_tokens"))
    details = usage.get("completion_tokens_details") or {}
    hidden = _count(details.get("reasoning_tokens"))
    cache = _count((usage.get("prompt_tokens_details") or {}).get("cached_tokens"))
    if "reasoning_tokens" in details and hidden is None or hidden and (n is None or hidden > n):
        wrong = True
    text = "".join(parts)
    first, last = (times[0],times[-1]) if times else (None, None)
    mixed = bool(reasoning or tools or hidden)
    complete = (not wrong and done is not None and done > start and n is not None and n > 0
                and finish in ("stop", "length", "tool_calls"))
    plain = (complete and not mixed and finish != "tool_calls" and n > 1
             and len(times) > 1 and done > first and bool(text.strip()))
    reviewed_short = (review is not None and complete and not mixed and len(times)==1
                      and finish=="stop" and bool(text.strip()) and count_text is not None)
    valid = plain or reviewed_short or bool(agent and complete and (text.strip() or tools) and count_text is not None)
    def token_count(s):
        if not s or count_text is None or not complete:
            return None
        value = _count(count_text(s))
        if value is None:
            raise ValueError("invalid text count")
        return value
    visible = token_count(text) if count_text is not None else (n if plain else None)
    tool_parts = [[token_count("".join(field)) for field in pair] for pair in tools.values()]
    first_count = token_count(parts[0]) if len(parts) > 1 else None
    def seconds(ts):
        return round(ts-start, 9) if ts is not None else None
    def rate(count, a, b):
        if count is None or count <= 0 or a is None or b is None or b <= a:
            return None
        return round(count/(b-a), 4)
    thought_count = token_count("".join(reasoning))
    first_thought = thought_times[0] if thought_times else None
    first_delta = min(times[:1] + thought_times[:1], default=None)
    eligible = valid and visible and text.strip() and first is not None
    quality = 'not measured'
    if complete and review is not None:
        calls = [tuple(''.join(parts) for parts in pair) for pair in tools.values()]
        quality = 'pass' if review(text, calls) is True else 'failed'
        if quality != 'pass':
            valid = False
    return dict(
        status="ok" if valid else "partial", stream_complete=complete, quality=quality,
        finish=finish if finish in ("length", "stop", "tool_calls") else None,
        prompt_tokens=_count(usage.get("prompt_tokens")), completion_tokens=n,
        cached=cache, reasoning=hidden, reasoning_chars=sum(map(len, reasoning)),
        reasoning_text_tokens=thought_count,
        first_thought_seconds=seconds(first_thought), first_delta_seconds=seconds(first_delta),
        last_thought_seconds=seconds(thought_times[-1]) if thought_times else None,
        reasoning_text_tps=rate(thought_count-1, first_thought, thought_times[-1])
            if valid and thought_count and len(thought_times)>1 else None,
        tool_calls=len(tools), tool_name_argument_text_tokens=tool_parts,
        draft_tokens=_count(details.get("draft_tokens")),
        visible_text_tokens=visible, visible_chars=len(text),
        visible_count_source=("retokenized" if count_text is not None else "plain_usage") if visible is not None else None,
        first_chunk_tokens=first_count, text_events=len(times),
        ttft_seconds=seconds(first), last_text_seconds=seconds(last),
        duration_seconds=seconds(done), done_seconds=seconds(done),
        text_arrival_ms=[round((t-start)*1000, 6) for t in times],
        text_gaps=distribution([(b-a)*1000 for a,b in zip(times,times[1:])]),
        server_emitted_tpot=None,
        visible_tokens_per_second=rate(n-1,first,done) if plain else None,
        end_to_end_tokens_per_second=rate(n,start,done) if plain else None,
        visible_e2e_to_done=rate(visible,start,done) if eligible else None,
        visible_e2e_to_text=rate(visible,start,last) if eligible else None,
        visible_after_first_to_done=rate(visible-1,first,done) if eligible and len(times)>1 else None,
        visible_after_first_to_text=rate(visible-1,first,last) if eligible else None,
        visible_after_first_chunk_to_text=rate(visible-first_count,first,last)
            if eligible and first_count is not None else None)


def connection(uri,seconds):
    kind={'http':http.client.HTTPConnection,'https':http.client.HTTPSConnection}.get(uri.scheme)
    if kind is None or uri.username or uri.password or uri.query or uri.fragment or not uri.hostname:
        raise ValueError('invalid API origin')
    return kind(uri.hostname,uri.port,timeout=seconds)

def send(uri,suffix,body=None,stream=False,**options):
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
        return summarize(reply,start,**options) if stream else json.load(reply)
    finally:conn.close()

def run(uri,messages,maximum,expected,*,reasoning='none',cache='cold',limit=LIMIT,tools=None,
        scope=None,review=None,transport=None,seed=None,session_mode=None):
    request = send if transport is None else transport
    if cache == 'either': cache='observe'
    if cache not in ('cold','hit','observe'):
        raise ValueError('invalid cache condition')
    if not isinstance(messages,list) or not messages:raise ValueError('empty messages')
    if any(not isinstance(m,dict) or not isinstance(m.get('content'),str) or
           m.get('role') not in ('user','assistant','system') for m in messages):
        raise ValueError('invalid message')
    candidates=[m.get('max_model_len') for m in request(uri,'/models')['data'] if m['id']==SERVE_ID]
    if type(limit) is not int or not 1<=limit<=LIMIT or candidates!=[limit]:raise RuntimeError('unexpected capacity')
    base=dict(model=SERVE_ID,messages=messages,reasoning_effort=reasoning)
    if tools is not None:
        if not isinstance(tools,list) or not tools:
            raise ValueError('invalid tools')
        base['tools']=tools
    counted=request(uri,'/tokenize',base)
    size=counted['count']
    if size!=len(counted['tokens']) or not 2<=maximum<=limit-size:
        raise ValueError('invalid allocation')
    if expected is not None and size!=expected:raise ValueError('input shape mismatch')
    rendered_hash=hashlib.sha256(json.dumps(counted['tokens'],separators=(',',':')).encode()).hexdigest()
    del counted
    def text_count(value):
        data=request(uri,'/tokenize',dict(model=SERVE_ID,prompt=value,add_special_tokens=False))
        if data['count']!=len(data['tokens']):
            raise ValueError('bad token count')
        return data['count']
    params=dict(base,stream=True,stream_options={'include_usage':True},temperature=0,max_tokens=maximum)
    if scope is not None:
        if not isinstance(scope,str) or not scope: raise ValueError('invalid session scope')
        params['cache_salt']=scope
    if session_mode is not None:
        import re
        from experiments.edit_history import APPEND, EDIT
        if (session_mode not in (APPEND, EDIT) or limit != LIMIT or reasoning != 'medium'
                or not scope or not re.fullmatch(r'c16-[0-9a-f]{32}', scope)):
            raise ValueError('invalid 1M session profile')
        params['extra_key']=session_mode
    if seed is not None:
        if type(seed) is not int: raise ValueError('invalid seed')
        params['seed']=seed
    stamp=datetime.now(timezone.utc).isoformat()
    result=request(uri,'/chat/completions',params,True,count_text=text_count,review=review,agent=bool(reasoning!='none' or tools))
    result.update(utc=stamp,server_limit=limit,input_positions=size,output_budget=maximum,
                  tokenizer_input_sha256=rendered_hash,reasoning_mode=reasoning,cache_expectation=cache,
                  clients=1,model=SERVE_ID,seed=seed)
    if result['status']=='ok':
        # K3 API usage omits the three generation-stub positions.
        if (result['prompt_tokens']!=size-3 or
                (cache=='cold' and result['cached']!=0) or
                (cache=='hit' and not result['cached']) or
                (reasoning=='none' and (result['reasoning']!=0 or result['reasoning_chars'])) or
                result['completion_tokens']>maximum):
            result['status']='partial'
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',default='http://127.0.0.1:8000/v1')
    parser.add_argument('messages',type=Path,help='private file containing a JSON array')
    parser.add_argument('--max-output',type=int,default=3072)
    parser.add_argument('--expect-input',type=int)
    parser.add_argument('--cache',choices=['cold','hit','observe','either'],default='cold')
    parser.add_argument('--limit',type=int,default=LIMIT,help='expected server capacity, including the answer')
    parser.add_argument('--reasoning',choices=['none','low','medium','high'],default='none')
    parser.add_argument('--tools',type=Path,help='private JSON tool schemas, no tool execution')
    args=parser.parse_args()
    try:
        out=run(urlsplit(args.base),json.loads(args.messages.read_text()),args.max_output,args.expect_input,
                reasoning=args.reasoning,cache=args.cache,limit=args.limit,
                tools=json.loads(args.tools.read_text()) if args.tools else None)
    except (ValueError,RuntimeError,OSError,KeyError,TypeError,http.client.HTTPException) as exc:
        out=dict(status='failed',error=type(exc).__name__)
    print(json.dumps(out,indent=2))
    return 0 if out['status']=='ok' else 1

if __name__=='__main__':raise SystemExit(main())
