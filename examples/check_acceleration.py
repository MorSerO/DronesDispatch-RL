"""Smoke-test tensor residency and rasterization on CUDA when available."""

import time

import torch

from dronesim.maps import RandomMapConfig, generate_random_map
from dronesim.maps.tensors import MapTensorBatch
from dronesim.rl.observations import MapObservationBuilder

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
maps = [generate_random_map(RandomMapConfig(), seed=index) for index in range(8)]
started = time.perf_counter()
batch = MapTensorBatch.from_maps(maps, device=device)
observation = MapObservationBuilder(batch, max_drones=64).build()
if device.type == "cuda":
    torch.cuda.synchronize()
elapsed_ms = (time.perf_counter() - started) * 1000

print(f"torch={torch.__version__} device={device} cuda_available={torch.cuda.is_available()}")
print(
    f"map_feat={tuple(observation['map_feat'].shape)} "
    f"drones={tuple(observation['drones'].shape)} elapsed_ms={elapsed_ms:.1f}"
)
print(f"all_on_device={all(tensor.device == device for tensor in observation.values())}")
