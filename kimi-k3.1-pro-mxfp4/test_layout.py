import unittest

from layout_planner import (
    LATENT_HIDDEN,
    MLA_QKV_A_OUT,
    MODEL_HIDDEN,
    NUM_ATTN_HEADS,
    NUM_MLA_LAYERS,
    ROUTED_EXPERTS,
    ROUTED_INTERMEDIATE,
    audit_plan,
    collective_geometry,
    plan_rank,
)


class TestKimi16Layout(unittest.TestCase):
    def test_ep8_8lane_ownercache_full_bipartite_audit(self):
        plan = audit_plan(ep=8, lanes=8, owner_kv=True)
        self.assertEqual(len(plan), 16)
        for p in plan:
            self.assertIsNotNone(p.cross_island_peer_rank)
            self.assertEqual(p.local_attn_heads[1] - p.local_attn_heads[0], NUM_ATTN_HEADS // 16)
            self.assertEqual(len(p.owned_mla_cache_slots), NUM_MLA_LAYERS // 8)
            self.assertEqual(p.kv_bytes_per_token, 5200)
            self.assertEqual(p.expert_id_range[1] - p.expert_id_range[0], ROUTED_EXPERTS // 8)
            self.assertEqual(
                p.expert_intermediate_slice[1] - p.expert_intermediate_slice[0],
                ROUTED_INTERMEDIATE // 2,
            )
            self.assertEqual(p.gate_row_slice[1] - p.gate_row_slice[0], ROUTED_EXPERTS // 16)
            self.assertEqual(p.latent_down_row_slice[1] - p.latent_down_row_slice[0], LATENT_HIDDEN // 16)
            self.assertEqual(p.latent_up_row_slice[1] - p.latent_up_row_slice[0], MODEL_HIDDEN // 16)
            self.assertEqual(p.mla_qkv_a_row_slice[1] - p.mla_qkv_a_row_slice[0], MLA_QKV_A_OUT // 16)

    def test_ep8_7lane_ablation_leaves_slot7_unbridged(self):
        plan = audit_plan(ep=8, lanes=7, owner_kv=True)
        unbridged = [p for p in plan if p.cross_island_peer_rank is None]
        self.assertEqual(len(unbridged), 2)
        self.assertTrue(all(p.island_slot == 7 for p in unbridged))
        r0 = [p for p in plan if p.tp_rank == 0][0]
        self.assertIsNotNone(r0.cross_island_peer_rank)

    def test_ep16_full_expert_width(self):
        plan = audit_plan(ep=16, lanes=8, owner_kv=True)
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
