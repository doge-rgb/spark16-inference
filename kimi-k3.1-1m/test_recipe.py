"""Local invariants. The deployment itself requires the pinned ARM64 image."""
import collections
import os
from pathlib import Path
import subprocess
import unittest

from topology import layout,GROUPS
from owner_cache import LOCAL_BYTES,DENSE_BYTES,owner

class Placement(unittest.TestCase):
    def test_switches(self):
        ranks=layout()
        self.assertEqual([r.rank for r in ranks],list(range(16)))
        self.assertEqual([r.rank for r in ranks if r.partner is None],[2,9])
        self.assertEqual([(r.rank,r.partner) for r in ranks if r.switch=='A' and r.partner is not None],
                         [(0,10),(1,12),(3,8),(4,13),(5,11),(6,7),(15,14)])
        for r in ranks:
            if r.partner is not None:
                self.assertEqual(ranks[r.partner].partner,r.rank)
            self.assertEqual(r.tensor_slice,r.rank%8)
            self.assertEqual(r.experts,(0,447) if r.rank<8 else (448,895))
        self.assertEqual([r.rank for r in ranks if r.switch!=ranks[(r.rank+1)%16].switch],[6,14])

    def test_wiring(self):
        import xml.etree.ElementTree as ET
        from draw_wiring import OUTPUT, render
        data = OUTPUT.read_text(encoding="utf-8")
        self.assertEqual(data, render())
        svg = ET.fromstring(data)
        pairs = {g.attrib["id"]: g for g in svg.iter() if g.get("id", "").startswith("pair-")}
        self.assertEqual(len(pairs), 8)
        for left, right in zip(*GROUPS):
            group = pairs[f"pair-{left}-{right}"]
            labels = [t.text for t in group.findall("{*}text")]
            self.assertEqual(labels[:-1], ["200G", "200G", f"R{left}", f"R{right}"])
            expected = "200 GbE · TP ring" if (left, right) in ((15, 14), (6, 7)) else "200 GbE"
            self.assertEqual(labels[-1], "No cable" if (left, right) == (2, 9) else expected)
            self.assertEqual(len(group.findall("{*}circle")), 4)
        self.assertTrue(all(e.tag.split("}")[-1] in
                            {"svg", "g", "title", "desc", "rect", "text", "circle", "path"}
                            for e in svg.iter()))
        self.assertFalse(any("href" in key or key.startswith("on") or "url(" in value
                             for e in svg.iter() for key, value in e.attrib.items()))

    def test_storage(self):
        self.assertEqual((LOCAL_BYTES,DENSE_BYTES),(5792,18912))
        ranks=layout()
        for group in GROUPS:
            layers=collections.Counter(l for rank in group for l in ranks[rank].cache_layers)
            self.assertEqual(layers,collections.Counter(range(24)))
            for i in range(24):self.assertIn(i,ranks[group[owner(i)]].cache_layers)
        for i in (-1,24):
            with self.assertRaises(ValueError):owner(i)

    def test_page_partition(self):
        from experiments.paged_selection import stripe_length
        for n in (*range(1025),2048,2049,65536,1045504,1048576):
            sizes=[stripe_length(n,i) for i in range(8)]
            self.assertEqual(n,sum(sizes))
            self.assertLessEqual(max(sizes)-min(sizes),64)
            if n:
                self.assertEqual(stripe_length(n,(n-1)//64%8)-stripe_length(n-1,(n-1)//64%8),1)
        for length,slot in [(-1,0),(1,-1),(5,8)]:
            with self.assertRaises(ValueError):stripe_length(length,slot)

    def test_parameters(self):
        root=Path(__file__).resolve().parent
        env=dict(os.environ,RENDEZVOUS='example.invalid:1234',K3_SWITCH_HCAS='switch',
                 GLOO_SOCKET_IFNAME='bootstrap',NCCL_IB_HCA='ring')
        for i in range(16):
            result=subprocess.check_output(['bash',str(root/'deploy.sh'),'args'],
                                    text=True,env=dict(env,RANK_ID=str(i))).splitlines()
            for k,v in [('node-rank',i),('nnodes',16),('context-length',1048576),('max-total-tokens',1048704),
                        ('tp-size',16),('pp-size',1),('ep-size',2),('speculative-num-draft-tokens',8)]:
                self.assertEqual(result[result.index('--'+k)+1],str(v))
            self.assertIn('--disable-radix-cache',result)
        for mode,ok in [('separate',True),('joined',True),('unknown',False)]:
            code=subprocess.run(['bash',str(root/'deploy.sh'),'args'],capture_output=True,
                env=dict(env,RANK_ID='0',K3_HEAD_LAYOUT=mode)).returncode
            self.assertEqual(code==0,ok)
        for i in ('','01','-1','16','1a'):
            code=subprocess.run(['bash',str(root/'deploy.sh'),'args'],env=dict(env,RANK_ID=i),
                                capture_output=True).returncode
            self.assertNotEqual(code,0)

if __name__=='__main__':unittest.main()
