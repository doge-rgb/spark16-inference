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
