import unittest

from layout_planner import (
    DENSE_INTERMEDIATE,
    EFFECTIVE_LAYERS,
    LOOP_LAYERS,
    NUM_ATTN_HEADS,
    ROUTED_EXPERTS,
    ROUTED_INTERMEDIATE,
    SHARED_INTERMEDIATE,
    VOCAB_SIZE,
    audit_plan,
    collective_geometry,
    effective_to_physical_layer,
    plan_rank,
)


class TestGlm54LoopLayout(unittest.TestCase):
    def test_ep8_8lane_hybrid_ownercache_bipartite_audit(self):
        plan = audit_plan(ep=8, lanes=8, owner_kv=True)
        self.assertEqual(len(plan), 16)
        for p in plan:
            self.assertIsNotNone(p.cross_island_peer_rank)
            self.assertEqual(p.local_attn_heads[1] - p.local_attn_heads[0], NUM_ATTN_HEADS // 16)
            self.assertIn(len(p.owned_full_effective_slots), (9, 10))
            self.assertIn(len(p.owned_swa_effective_slots), (3, 4))
            self.assertLessEqual(p.full_cell_bytes, 10120)
            self.assertLessEqual(p.swa_cell_bytes, 2624)
            # SM121 DeepGEMM masked MoE invariant: D // 8 >= E_local (1024 // 8 = 128 >= 32)
            e_local = p.expert_id_range[1] - p.expert_id_range[0]
            d_local = p.expert_intermediate_slice[1] - p.expert_intermediate_slice[0]
            self.assertEqual(e_local, ROUTED_EXPERTS // 8)
            self.assertEqual(d_local, ROUTED_INTERMEDIATE // 2)
            self.assertGreaterEqual(d_local // 8, e_local)
            # SM121 b12x K % 128 == 0 alignment on 16-way TP slices
            self.assertEqual((p.shared_expert_intermediate_slice[1] - p.shared_expert_intermediate_slice[0]) % 128, 0)
            self.assertEqual((p.dense_mlp_intermediate_slice[1] - p.dense_mlp_intermediate_slice[0]) % 128, 0)
            self.assertEqual(p.vocab_slice[1] - p.vocab_slice[0], VOCAB_SIZE // 16)
            # Dual-bank LoopLM co-ownership: every Cycle-1 SWA slot co-resides with Cycle-0
            for swa_slot in p.owned_swa_effective_slots:
                self.assertIn(swa_slot - LOOP_LAYERS, p.owned_full_effective_slots)

    def test_looplm_slot_mapping(self):
        self.assertEqual(EFFECTIVE_LAYERS, 106)
        self.assertEqual(effective_to_physical_layer(0), 0)
        self.assertEqual(effective_to_physical_layer(26), 26)
        self.assertEqual(effective_to_physical_layer(53), 53)
        self.assertEqual(effective_to_physical_layer(54), 26)
        self.assertEqual(effective_to_physical_layer(81), 53)
        self.assertEqual(effective_to_physical_layer(82), 54)
        self.assertEqual(effective_to_physical_layer(105), 77)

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
        with self.assertRaises(ValueError):
            effective_to_physical_layer(106)


if __name__ == "__main__":
    unittest.main()
