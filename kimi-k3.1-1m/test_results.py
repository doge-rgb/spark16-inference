"""Cross-check public counters without accessing a model, host or network."""
from pathlib import Path
import json
import unittest

ROOT=Path(__file__).parent/'benchmarks'

class Results(unittest.TestCase):
    def test_completed(self):
        r=json.loads((ROOT/'ranges.json').read_text())
        manifest=json.loads((ROOT/'manifest.json').read_text())
        self.assertEqual(r['rendered_input'],r['api_input']+3)
        self.assertEqual([x['profile'] for x in r['runs']],list(manifest['profiles']))
        for row in r['runs']:
            self.assertEqual(row['chunk'],manifest['profiles'][row['profile']]['chunk'])
            self.assertAlmostEqual((row['output']-1)/(row['duration_s']-row['ttft_ms']/1000),
                                   row['visible_decode_tps'],delta=0.001)
            self.assertAlmostEqual(row['output']/row['duration_s'],row['end_to_end_tps'],delta=0.001)
            self.assertTrue(row['retrieval'] and row['python_structure'])
            self.assertEqual(row['cached'],0)
            self.assertLessEqual(row['gpu_request']['valid'],row['gpu_request']['total'])

    def test_extension_grid(self):
        import csv
        with (ROOT/'daily-grid-d1-20261217.csv').open(newline='') as f:
            rows=list(csv.DictReader(f))
        self.assertEqual([(int(r['prefix']),int(r['appended'])) for r in rows],
                         [(a,b) for a in (65536,32768,8192) for b in (2048,512,128)])
        self.assertEqual(sum(r['quality']=='pass' for r in rows),8)
        self.assertEqual(sum(r['quality']=='pass' and float(r['e2e_tps'])>30 for r in rows),2)
        for row in rows:
            first,last,done=(float(row[k+'_s']) for k in ('first','last','done'))
            visible=int(row['visible'])
            self.assertTrue(0<first<last<done)
            self.assertAlmostEqual((visible-1)/(done-first),float(row['stream_tps']),delta=.00006)
            self.assertAlmostEqual(visible/done,float(row['e2e_tps']),delta=.00006)
            for k in ('input','output_ids'):
                self.assertRegex(row[k+'_sha256_prefix'],'^[a-f0-9]{16}$')

    def test_prefix_d1(self):
        from statistics import median
        data=json.loads((ROOT/'prefix-d1-20261217.json').read_text())
        self.assertEqual(data['status'],'partial')
        for item in data['paired']:
            self.assertEqual(item['valid_pairs'],sum(item['equal_output_ids']))
            for k in 'AB':
                row=item[k]
                self.assertEqual(median(row['e2e_by_seed']),row['e2e_tps'])
                self.assertLess(row['first_s'],row['last_s'])
                self.assertLess(row['last_s'],row['done_s'])
                self.assertEqual(row['restored'],8192 if k=='B' else 0)
        self.assertEqual(data['paired'][0]['A']['visible'],data['paired'][0]['B']['visible'])
        for row in data['client']:
            self.assertAlmostEqual(row['visible']/row['exit_s'],row['e2e_tps'],delta=.00001)

    def test_daily_controls(self):
        data=json.loads((ROOT/'daily-c-20261217.json').read_text())
        self.assertEqual([r['input'] for r in data['runs']],[65664,32896,8320])
        for r in data['runs']:
            self.assertEqual(r['cached'],0)
            self.assertTrue(r['first']<r['last']<r['done'])
            self.assertAlmostEqual(r['visible']/r['done'],r['e2e_tps'],delta=.00006)
            self.assertAlmostEqual((r['visible']-1)/(r['done']-r['first']),r['stream_tps'],delta=.00006)
            self.assertEqual(r['quality']=='pass',r['assert_examples']>=4 and
                             r['retrieved']==3 and r['independent_tests_passed']==4)
            self.assertEqual(sorted(r['gap_ms']),r['gap_ms'])
        client=data['client']
        self.assertAlmostEqual(client['visible']/client['client_process_s'],
                               client['visible_process_tps'],delta=.000006)
        self.assertEqual(client['client_stream_ttft'],'not measured')

    def test_capacity_trial(self):
        r=json.loads((ROOT/'capacity-c-20261217.json').read_text())
        self.assertEqual(r['prefill_launches']*r['prefill_chunk'],r['rendered_input'])
        self.assertEqual(r['api_input']+3,r['rendered_input'])
        self.assertEqual(r['rendered_input']+r['output_budget'],r['model_context'])
        self.assertLessEqual(r['output_usage'],r['output_budget'])
        self.assertTrue(r['sse_done'] and r['retrieved'])
        self.assertFalse(r['python_structure'])
        self.assertEqual(r['status'],'partial')
        self.assertEqual(r['unit_tests'],'not measured')
        first=r['request_to_first_visible_ms']
        for key,clock in [('done','done'),('last_text','last_visible')]:
            end=r['request_to_'+clock+'_ms']
            n=r['retokenized_visible']
            self.assertAlmostEqual(n*1000/end,r['visible_e2e_to_'+key+'_tps'],delta=1e-5)
            self.assertAlmostEqual((n-1)*1000/(end-first),r['visible_after_first_to_'+key+'_tps'],delta=1e-5)
        for phase in r['gpu'].values():
            self.assertEqual(phase['valid']==phase['total'],phase['status']=='ok')

    def test_preempted(self):
        r=json.loads((ROOT/'near-capacity.json').read_text())
        self.assertEqual(r['rendered_input']+r['output_budget'],r['model_context'])
        for row in r['runs']:
            self.assertEqual(row['scheduled']+row['pending'],r['rendered_input'])
            self.assertEqual(row['status'],'interrupted')
            self.assertIsNone(row['ttft_ms'])
            self.assertIsNone(row['visible_decode_tps'])
            self.assertEqual(row['gpu_decode']['status'],'not measured')

if __name__=='__main__':unittest.main()
