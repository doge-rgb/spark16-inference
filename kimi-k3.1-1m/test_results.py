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
