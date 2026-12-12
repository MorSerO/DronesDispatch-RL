"""Padded, batched map tensors and vectorized RL observation rasterization."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from dronesim.maps.models import MapData


@dataclass(frozen=True, slots=True)
class MapTensorBatch:
    """Map geometry resident on one PyTorch device.

    Variable-length geometry is padded and paired with masks. Rasterization is
    chunked over environments to bound setup-time memory, while all geometry and
    pixel tests inside a chunk remain vectorized on the selected device.
    """

    bounds: Tensor  # [B, 4]
    buildings: Tensor  # [B, M, 5]
    building_mask: Tensor  # [B, M]
    pads: Tensor  # [B, P, 4] = x, y, z, yaw
    pad_ids: Tensor  # [B, P]
    pad_mask: Tensor  # [B, P]
    no_fly_vertices: Tensor  # [B, Z, V, 2]
    no_fly_next_vertices: Tensor  # [B, Z, V, 2]
    no_fly_edge_mask: Tensor  # [B, Z, V]
    no_fly_zone_mask: Tensor  # [B, Z]

    @property
    def device(self) -> torch.device:
        return self.bounds.device

    @property
    def num_envs(self) -> int:
        return self.bounds.shape[0]

    @classmethod
    def from_maps(
        cls,
        maps: Sequence[MapData],
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> MapTensorBatch:
        if not maps:
            raise ValueError("maps cannot be empty")
        target = torch.device(device)
        max_buildings = max(1, max(len(map_data.buildings) for map_data in maps))
        max_pads = max(1, max(len(map_data.pads) for map_data in maps))
        max_zones = max(1, max(len(map_data.no_fly_zones) for map_data in maps))
        max_vertices = max(
            3,
            max(
                (len(zone.polygon) for map_data in maps for zone in map_data.no_fly_zones),
                default=3,
            ),
        )

        bounds_data: list[list[float]] = []
        building_data = [[[0.0] * 5 for _ in range(max_buildings)] for _ in maps]
        building_mask_data = [[False] * max_buildings for _ in maps]
        pad_data = [[[0.0] * 4 for _ in range(max_pads)] for _ in maps]
        pad_id_data = [[-1] * max_pads for _ in maps]
        pad_mask_data = [[False] * max_pads for _ in maps]
        vertex_data = [
            [[[0.0, 0.0] for _ in range(max_vertices)] for _ in range(max_zones)] for _ in maps
        ]
        next_vertex_data = [
            [[[0.0, 0.0] for _ in range(max_vertices)] for _ in range(max_zones)] for _ in maps
        ]
        edge_mask_data = [[[False] * max_vertices for _ in range(max_zones)] for _ in maps]
        zone_mask_data = [[False] * max_zones for _ in maps]

        for env_index, map_data in enumerate(maps):
            bounds = map_data.bounds
            bounds_data.append([bounds.x_min, bounds.y_min, bounds.x_max, bounds.y_max])
            for index, building in enumerate(map_data.buildings):
                building_data[env_index][index] = [
                    building.x_min,
                    building.y_min,
                    building.x_max,
                    building.y_max,
                    building.height,
                ]
                building_mask_data[env_index][index] = True
            for index, pad in enumerate(map_data.pads):
                pad_data[env_index][index] = [pad.x, pad.y, pad.z, pad.yaw]
                pad_id_data[env_index][index] = pad.id
                pad_mask_data[env_index][index] = True
            for zone_index, zone in enumerate(map_data.no_fly_zones):
                zone_mask_data[env_index][zone_index] = True
                for vertex_index, vertex in enumerate(zone.polygon):
                    vertex_data[env_index][zone_index][vertex_index] = list(vertex)
                    next_vertex_data[env_index][zone_index][vertex_index] = list(
                        zone.polygon[(vertex_index + 1) % len(zone.polygon)]
                    )
                    edge_mask_data[env_index][zone_index][vertex_index] = True

        return cls(
            bounds=torch.tensor(bounds_data, dtype=dtype, device=target),
            buildings=torch.tensor(building_data, dtype=dtype, device=target),
            building_mask=torch.tensor(building_mask_data, dtype=torch.bool, device=target),
            pads=torch.tensor(pad_data, dtype=dtype, device=target),
            pad_ids=torch.tensor(pad_id_data, dtype=torch.int64, device=target),
            pad_mask=torch.tensor(pad_mask_data, dtype=torch.bool, device=target),
            no_fly_vertices=torch.tensor(vertex_data, dtype=dtype, device=target),
            no_fly_next_vertices=torch.tensor(next_vertex_data, dtype=dtype, device=target),
            no_fly_edge_mask=torch.tensor(edge_mask_data, dtype=torch.bool, device=target),
            no_fly_zone_mask=torch.tensor(zone_mask_data, dtype=torch.bool, device=target),
        )

    def to(self, device: str | torch.device) -> MapTensorBatch:
        target = torch.device(device)
        return MapTensorBatch(
            **{
                field_name: getattr(self, field_name).to(target)
                for field_name in self.__dataclass_fields__
            }
        )

    def rasterize(
        self,
        grid_size: int = 64,
        altitude_limit: float = 100.0,
        pad_sigma_cells: float = 1.5,
        chunk_size: int = 32,
    ) -> Tensor:
        """Return `[B, 4, H, W]` float features on the batch device."""

        if grid_size <= 0 or altitude_limit <= 0 or pad_sigma_cells <= 0 or chunk_size <= 0:
            raise ValueError("rasterization parameters must be positive")
        chunks = []
        for start in range(0, self.num_envs, chunk_size):
            stop = min(self.num_envs, start + chunk_size)
            chunks.append(
                self._rasterize_chunk(start, stop, grid_size, altitude_limit, pad_sigma_cells)
            )
        return torch.cat(chunks, dim=0)

    def _rasterize_chunk(
        self,
        start: int,
        stop: int,
        grid_size: int,
        altitude_limit: float,
        pad_sigma_cells: float,
    ) -> Tensor:
        bounds = self.bounds[start:stop]
        dtype = bounds.dtype
        device = bounds.device
        unit = (torch.arange(grid_size, dtype=dtype, device=device) + 0.5) / grid_size
        x = (
            bounds[:, 0, None, None]
            + unit[None, None, :] * (bounds[:, 2] - bounds[:, 0])[:, None, None]
        )
        y = (
            bounds[:, 1, None, None]
            + unit[None, :, None] * (bounds[:, 3] - bounds[:, 1])[:, None, None]
        )

        buildings = self.buildings[start:stop]
        building_mask = self.building_mask[start:stop, :, None, None]
        inside_building = (
            (x[:, None] >= buildings[:, :, 0, None, None])
            & (x[:, None] <= buildings[:, :, 2, None, None])
            & (y[:, None] >= buildings[:, :, 1, None, None])
            & (y[:, None] <= buildings[:, :, 3, None, None])
            & building_mask
        )
        occupancy = inside_building.any(dim=1).to(dtype)
        height = torch.where(
            inside_building,
            buildings[:, :, 4, None, None],
            torch.zeros((), dtype=dtype, device=device),
        ).amax(dim=1)
        normalized_height = (height / altitude_limit).clamp_(0.0, 1.0)

        pads = self.pads[start:stop]
        pad_mask = self.pad_mask[start:stop, :, None, None]
        cell_x = (bounds[:, 2] - bounds[:, 0]) / grid_size
        cell_y = (bounds[:, 3] - bounds[:, 1]) / grid_size
        distance_squared_cells = (
            (x[:, None] - pads[:, :, 0, None, None]) / cell_x[:, None, None, None]
        ).square() + (
            (y[:, None] - pads[:, :, 1, None, None]) / cell_y[:, None, None, None]
        ).square()
        pad_heat = torch.where(
            pad_mask,
            torch.exp(-0.5 * distance_squared_cells / (pad_sigma_cells**2)),
            torch.zeros((), dtype=dtype, device=device),
        ).amax(dim=1)

        vertices = self.no_fly_vertices[start:stop]
        next_vertices = self.no_fly_next_vertices[start:stop]
        edge_mask = self.no_fly_edge_mask[start:stop, :, :, None, None]
        x_pixel = x[:, None, None]
        y_pixel = y[:, None, None]
        x1 = vertices[:, :, :, 0, None, None]
        y1 = vertices[:, :, :, 1, None, None]
        x2 = next_vertices[:, :, :, 0, None, None]
        y2 = next_vertices[:, :, :, 1, None, None]
        safe_denominator = torch.where(
            (y2 - y1).abs() > torch.finfo(dtype).eps,
            y2 - y1,
            torch.ones((), dtype=dtype, device=device),
        )
        crosses = (
            ((y1 > y_pixel) != (y2 > y_pixel))
            & (x_pixel < (x2 - x1) * (y_pixel - y1) / safe_denominator + x1)
            & edge_mask
        )
        inside_zone = (crosses.sum(dim=2) % 2 == 1) & self.no_fly_zone_mask[
            start:stop, :, None, None
        ]
        no_fly_mask = inside_zone.any(dim=1).to(dtype)

        return torch.stack((occupancy, normalized_height, pad_heat, no_fly_mask), dim=1)

    def sample_local_patches(
        self,
        positions: Tensor,
        drone_mask: Tensor,
        grid_size: int = 11,
        radius_m: float = 50.0,
        altitude_limit: float = 100.0,
    ) -> Tensor:
        """Sample `[B, N, 4, G, G]` egocentric local maps directly from raw vector geometry.

        Channels at local offset `(dx, dy) in [-radius_m, +radius_m]^2` around `(x, y, z)`:
        0: building footprint occupancy (0 or 1)
        1: relative building height clearance `(building_height - z) / altitude_limit` in `[-1, 1]`
           where occupied, else 0
        2: no-fly polygon occupancy (0 or 1)
        3: out-of-bounds mask (1 outside map bounds, 0 inside)
        """
        if grid_size <= 0 or radius_m <= 0.0 or altitude_limit <= 0.0:
            raise ValueError("local patch grid_size, radius_m, and altitude_limit must be positive")
        batch, num_drones, _ = positions.shape
        dtype = positions.dtype
        device = positions.device
        offsets = torch.linspace(-radius_m, radius_m, grid_size, dtype=dtype, device=device)
        oy, ox = torch.meshgrid(offsets, offsets, indexing="ij")  # [G, G]
        num_pts = grid_size * grid_size
        px = positions[:, :, 0:1] + ox.reshape(1, 1, num_pts)  # [B, N, P]
        py = positions[:, :, 1:2] + oy.reshape(1, 1, num_pts)  # [B, N, P]
        pz = positions[:, :, 2:3]  # [B, N, 1]

        # 1) Buildings: [B, M, N, P]
        buildings = self.buildings
        b_mask = self.building_mask[:, :, None, None]
        inside_b = (
            (px[:, None] >= buildings[:, :, 0, None, None])
            & (px[:, None] <= buildings[:, :, 2, None, None])
            & (py[:, None] >= buildings[:, :, 1, None, None])
            & (py[:, None] <= buildings[:, :, 3, None, None])
            & b_mask
        )
        b_occ = inside_b.any(dim=1).to(dtype)  # [B, N, P]
        b_height = torch.where(
            inside_b,
            buildings[:, :, 4, None, None],
            torch.zeros((), dtype=dtype, device=device),
        ).amax(dim=1)  # [B, N, P]
        rel_height = torch.where(
            b_occ > 0.0,
            ((b_height - pz) / altitude_limit).clamp(-1.0, 1.0),
            torch.zeros_like(b_height),
        )

        # 2) No-fly polygons: vectorized ray-cast over [B, Z, V, N*P]
        flat_x = px.reshape(batch, num_drones * num_pts)
        flat_y = py.reshape(batch, num_drones * num_pts)
        vx = self.no_fly_vertices[:, :, :, None, 0]
        vy = self.no_fly_vertices[:, :, :, None, 1]
        nx = self.no_fly_next_vertices[:, :, :, None, 0]
        ny = self.no_fly_next_vertices[:, :, :, None, 1]
        dy = ny - vy
        safe_dy = torch.where(
            dy.abs() > torch.finfo(dtype).eps,
            dy,
            torch.ones((), dtype=dtype, device=device),
        )
        qx = flat_x[:, None, None, :]
        qy = flat_y[:, None, None, :]
        crosses = (
            ((vy > qy) != (ny > qy))
            & (qx < (nx - vx) * (qy - vy) / safe_dy + vx)
            & self.no_fly_edge_mask[:, :, :, None]
        )
        inside_nfz = (crosses.sum(dim=2) % 2 == 1) & self.no_fly_zone_mask[:, :, None]
        nfz_occ = inside_nfz.any(dim=1).reshape(batch, num_drones, num_pts).to(dtype)

        # 3) Map bounds: [B, N, P]
        bounds = self.bounds
        out_of_bounds = (
            (px < bounds[:, 0, None, None])
            | (px > bounds[:, 2, None, None])
            | (py < bounds[:, 1, None, None])
            | (py > bounds[:, 3, None, None])
        ).to(dtype)

        stacked = torch.stack((b_occ, rel_height, nfz_occ, out_of_bounds), dim=2)
        patches = stacked.reshape(batch, num_drones, 4, grid_size, grid_size)
        return torch.where(
            drone_mask[:, :, None, None, None], patches, torch.zeros_like(patches)
        )
