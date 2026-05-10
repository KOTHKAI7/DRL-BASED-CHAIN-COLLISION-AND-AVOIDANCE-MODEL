from __future__ import annotations

import unittest

import torch

from models.hazard_intent_predictor import HazardIntentPredictor


class HazardIntentPredictorTests(unittest.TestCase):
    def test_shapes_and_finiteness(self) -> None:
        model = HazardIntentPredictor(input_dim=12, hidden_dim=32, latent_dim=16, history_len=4, ttc_cap_s=10.0)
        history = torch.randn(3, 5, 4, 12)
        outputs = model(history)
        self.assertEqual(outputs["hazard_latent"].shape, (3, 5, 16))
        self.assertEqual(outputs["rear_end_risk"].shape, (3, 5))
        self.assertEqual(outputs["lane_change_risk"].shape, (3, 5))
        self.assertEqual(outputs["predicted_min_ttc_raw"].shape, (3, 5))
        for tensor in outputs.values():
            self.assertTrue(torch.isfinite(tensor).all().item())

    def test_lightweight_mode_disables_relational_attention(self) -> None:
        model = HazardIntentPredictor(
            input_dim=12,
            hidden_dim=24,
            latent_dim=10,
            history_len=3,
            ttc_cap_s=8.0,
            use_relational_attention=False,
        )
        history = torch.randn(2, 4, 3, 12)
        outputs = model(history)
        self.assertEqual(outputs["hazard_latent"].shape, (2, 4, 10))
        self.assertIsNone(model.query)
        self.assertTrue(torch.isfinite(outputs["predicted_min_ttc_capped"]).all().item())


if __name__ == "__main__":
    unittest.main()
