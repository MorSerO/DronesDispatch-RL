from __future__ import annotations

import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is not installed")
class TensorMapTests(unittest.TestCase):
    def _maps(self):
        from dronesim.maps import ManualMapBuilder, MapBounds

        populated = (
            ManualMapBuilder(MapBounds(0, 0, 64, 64))
            .add_building(0, 0, 16, 16, 50)
            .add_pad(0, 32, 32)
            .add_no_fly_zone([(48, 48), (64, 48), (64, 64), (48, 64)])
            .build()
        )
        empty = ManualMapBuilder(MapBounds(0, 0, 64, 64)).add_pad(0, 8, 8).build()
        return populated, empty

    def test_batched_raster_shape_channels_and_device(self) -> None:
        from dronesim.maps.tensors import MapTensorBatch

        batch = MapTensorBatch.from_maps(self._maps(), device="cpu")
        features = batch.rasterize(grid_size=16, chunk_size=1)

        self.assertEqual(tuple(features.shape), (2, 4, 16, 16))
        self.assertEqual(features.device.type, "cpu")
        self.assertEqual(features[0, 0, 0, 0].item(), 1.0)
        self.assertAlmostEqual(features[0, 1, 0, 0].item(), 0.5)
        self.assertEqual(features[0, 3, 15, 15].item(), 1.0)
        self.assertEqual(features[1, 0].count_nonzero().item(), 0)

    def test_rl_observation_contract(self) -> None:
        from dronesim.maps.tensors import MapTensorBatch
        from dronesim.rl.api import validate_actions
        from dronesim.rl.observations import MapObservationBuilder

        batch = MapTensorBatch.from_maps(self._maps())
        builder = MapObservationBuilder(batch, max_drones=4)
        observation = builder.build()
        actions = torch.zeros((2, 4, 3), dtype=torch.float32)
        validate_actions(actions, 2, 4, observation["drone_mask"])

        self.assertEqual(tuple(observation["map_feat"].shape), (2, 4, 64, 64))
        self.assertEqual(tuple(observation["drones"].shape), (2, 4, 20))
        self.assertEqual(observation["drone_mask"].dtype, torch.bool)

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_smoke(self) -> None:
        from dronesim.maps.tensors import MapTensorBatch

        batch = MapTensorBatch.from_maps(self._maps(), device="cuda")
        features = batch.rasterize(grid_size=64)
        self.assertEqual(features.device.type, "cuda")
        self.assertTrue(torch.isfinite(features).all().item())


if __name__ == "__main__":
    unittest.main()
