import unittest

from layout_planner import (
    ENGRAM_HIDDEN,
    NUM_HEADS,
    ROUTED_EXPERTS,
    ROUTED_INTERMEDIATE,
    SHARED_INTERMEDIATE_PADDED,
    audit_plan,
    collective_geometry,
    plan_rank,
)


class TestDeepSeek16Layout(unittest.TestCase):
    def test_ep8_8lane_full_bipartite_audit(self):
        plan = audit_plan(ep=8, lanes=8)
        self.assertEqual(len(plan), 16)
        for p in plan:
            self.assertIsNotNone(p.cross_island_peer_rank)
            self.assertEqual(p.local_q_heads[1] - p.local_q_heads[0], NUM_HEADS // 16)
            self.assertEqual(p.expert_id_range[1] - p.expert_id_range[0], ROUTED_EXPERTS // 8)
            self.assertEqual(
                p.expert_intermediate_slice[1] - p.expert_intermediate_slice[0],
                ROUTED_INTERMEDIATE // 2,
            )
            sh_width = p.shared_intermediate_slice[1] - p.shared_intermediate_slice[0]
            self.assertEqual(sh_width, SHARED_INTERMEDIATE_PADDED // 16)
            self.assertEqual(sh_width % 32, 0)
            self.assertEqual(
                p.engram_col_slice[1] - p.engram_col_slice[0],
                ENGRAM_HIDDEN // 16,
            )

    def test_ep8_7lane_ablation_leaves_slot7_unbridged(self):
        plan = audit_plan(ep=8, lanes=7)
        unbridged = [p for p in plan if p.cross_island_peer_rank is None]
        self.assertEqual(len(unbridged), 2)
        self.assertTrue(all(p.island_slot == 7 for p in unbridged))

    def test_ep16_full_expert_width(self):
        plan = audit_plan(ep=16, lanes=8)
        for p in plan:
            self.assertEqual(p.expert_id_range[1] - p.expert_id_range[0], ROUTED_EXPERTS // 16)
            self.assertEqual(p.expert_intermediate_slice, (0, ROUTED_INTERMEDIATE))

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            collective_geometry(6)
        with self.assertRaises(ValueError):
            plan_rank(16)
        with self.assertRaises(ValueError):
            plan_rank(0, ep=4)


if __name__ == "__main__":
    unittest.main()
