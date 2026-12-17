"""Exercise the stream clock and measurement exclusions with synthetic events."""
import io,json
from unittest import TestCase
from measure import summarize

def fixture(parts,hidden=False,done=True):
    def emit(event):return b'data: '+json.dumps(event).encode()+b'\r\n\r\n'
    events=b': ping\r\n\r\n'
    if hidden:events+=emit({'choices':[{'delta':{'reasoning_content':chr(65)}}]})
    for part in parts:events+=emit({'choices':[{'delta':{'content':part}}]})
    events+=emit({'choices':[{'finish_reason':'stop'}],
                  'usage':{'completion_tokens':121,'completion_tokens_details':{'reasoning_tokens':int(hidden)}}})
    if done:events+=b'data: [DONE]\n\n'
    return io.BytesIO(events)

class Clock(TestCase):
    def test_interval(self):
        ticks=iter([.1,.75,2,3,4.75])
        r=summarize(fixture(['',chr(66),chr(67)]),0,lambda:next(ticks))
        self.assertEqual(r['ttft_seconds'],.75)
        self.assertEqual(r['visible_tokens_per_second'],30)
        self.assertEqual(r['status'],'ok')
        self.assertNotIn('content',r)
    def test_reject(self):
        for r in [fixture([chr(67)]),fixture([chr(67),chr(68)],True),fixture([chr(69),chr(70)],done=False)]:
            result=summarize(r,0)
            self.assertEqual(result['status'],'partial')
            self.assertIsNone(result['visible_tokens_per_second'])

class Boundaries(TestCase):
    def test_multitoken_chunks_and_last_text(self):
        ticks=iter([1, 1.025, 1.225, 1.345, 1.5])
        row=summarize(fixture(['abc','de','fg']),0,lambda:next(ticks),count_text=len)
        self.assertEqual(row['last_text_seconds'],1.225)
        self.assertEqual(row['done_seconds'],1.5)
        self.assertEqual(row['text_gaps'],dict(count=2,p50_ms=25,p95_ms=200,max_ms=200))
        self.assertEqual(row['visible_text_tokens'],7)
        self.assertEqual(row['visible_e2e_to_done'],round(7/1.5,4))
        self.assertEqual(row['visible_after_first_chunk_to_text'],round(4/.225,4))
        self.assertEqual(row['visible_tokens_per_second'],240)
        self.assertIsNone(row['server_emitted_tpot'])
        self.assertNotIn('abc',json.dumps(row))

    def test_agent_with_tools(self):
        packets=[
            {'choices':[{'delta':{'reasoning_content':'hidden'}}]},
            {'choices':[{'delta':{'content':'ok'}}]},
            {'choices':[{'delta':{'tool_calls':[{'index':0,'function':{'name':'read','arguments':'{"'}}]}}]},
            {'choices':[{'delta':{'tool_calls':[{'index':0,'function':{'arguments':'x":1}'}}]},
                         'finish_reason':'tool_calls'}],
             'usage':{'completion_tokens':30,'completion_tokens_details':{'reasoning_tokens':10,'draft_tokens':45}}},
        ]
        stream=io.BytesIO((''.join('data: '+json.dumps(e)+'\n\n' for e in packets)+'data: [DONE]\n\n').encode())
        ticks=iter([1,2,3,4,5])
        row=summarize(stream,0,lambda:next(ticks),count_text=len,agent=True)
        self.assertEqual(row['visible_text_tokens'],2)
        self.assertEqual(row['visible_e2e_to_done'],.4)
        self.assertEqual(row['ttft_seconds'],2)
        self.assertIsNone(row['visible_tokens_per_second'])
        self.assertEqual(row['draft_tokens'],45)
        self.assertEqual(row['tool_name_argument_text_tokens'],[[4,7]])
        self.assertEqual(row['reasoning'],10)
        self.assertNotIn('hidden',json.dumps(row))

    def test_missing_done_and_clock(self):
        from measure import emitted_tpot_ns
        row=summarize(fixture(['word','1'],done=False),0,count_text=len)
        self.assertIsNone(row['visible_e2e_to_done'])
        self.assertEqual(row['status'],'partial')
        with self.assertRaises(ValueError): emitted_tpot_ns([1,2],3)
        with self.assertRaises(ValueError): emitted_tpot_ns([2,1],2)
        self.assertEqual(emitted_tpot_ns([100,100,2000100],3)['max_ms'],2)
        self.assertEqual(emitted_tpot_ns([100,100,2000100],3)['p50_ms'],0)

class Quality(TestCase):
    def test_callback_gets_text_only_in_memory(self):
        for valid in (True,False):
            rec=summarize(fixture(['alpha','beta']),0,count_text=len,
                          review=lambda s,c:s=='alphabeta' and c==[] and valid)
            self.assertEqual(rec['status'],'ok' if valid else 'partial')
            self.assertEqual(rec['quality'],'pass' if valid else 'failed')
            self.assertNotIn('alpha',json.dumps(rec))

    def test_short_reviewed_reply_has_no_stream_rate(self):
        r=summarize(fixture(['short']),0,iter([.5,.6,.7]).__next__,count_text=len,review=lambda s,c:len(s)==5 and not c)
        self.assertEqual(r['status'],'ok')
        self.assertGreater(r['visible_e2e_to_done'],0)
        self.assertIsNone(r['visible_after_first_to_done'])
        self.assertIsNone(r['visible_tokens_per_second'])

    def test_cache_cli_choices_pass_validation(self):
        from measure import run
        def unavailable(*a,**kw):
            raise RuntimeError("reached catalog")
        for mode in ("cold","hit","observe","either"):
            with self.assertRaisesRegex(RuntimeError, "reached catalog"):
                run(None,[{"role":"user","content":"x"}],32,5,cache=mode,transport=unavailable)
        with self.assertRaisesRegex(ValueError,"cache condition"):
            run(None,[],32,5,cache="bad",transport=unavailable)
