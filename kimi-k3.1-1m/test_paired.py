import unittest
from experiments.paired import compare,orders,bucket


def rows(n=5):
    return [dict(pair=i,position=j,arm=arm,status='ok',quality='pass',stream_complete=True,
                 ids_sha256=f"{i:064x}",tokenizer_input_sha256=str(i),output_budget=100,reasoning_mode='none',seed=i,
                 clients=1,model='frozen',input_positions=64,server_limit=256,visible_text_tokens=90,
                 visible_e2e_to_done=12 if arm=='A' else 24,ttft_seconds=1 if arm=='B' else 2)
            for i,j,arm in orders(n)]


class Paired(unittest.TestCase):
    def test_arms(self):
        self.assertEqual(''.join(x[2] for x in orders(5)),'ABBAABBAAB')
        result=compare(rows())
        self.assertEqual(result['buckets']['<=128']['paired_e2e_ratio']['p50'],2)
        self.assertEqual(result['status'],'screened')
        self.assertEqual(compare(rows(4))['status'],'partial')

    def test_missing_output_ids(self):
        cases=rows()
        for index in (0,1,2,5):
            del cases[index]['ids_sha256']
        result=compare(cases)
        self.assertEqual(result['valid'],2)
        self.assertEqual(result['status'],'partial')
        self.assertEqual(result['excluded'],dict.fromkeys(range(3),'missing output IDs'))

    def test_rejections(self):
        cases=rows()
        cases[0]['status']='failed'
        cases[3]['seed']=8
        cases[4]['visible_text_tokens']=4
        cases[6]['ids_sha256']='mismatch'
        cases[8]['quality']='not measured'
        r=compare(cases)
        self.assertEqual((r['valid'],len(r['excluded'])),(0,5))
        self.assertEqual(compare(rows()[:-1])['valid'],4)
        with self.assertRaises(ValueError):
            compare(rows()+rows())
