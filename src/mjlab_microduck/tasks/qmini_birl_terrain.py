"""Heightfield configuration shared by the QMini BIRL experiment and playback."""

from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.interpolate import RegularGridInterpolator

from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeneratorCfg, TerrainGeometry, TerrainOutput


TERRAIN_TILES = 20
TILE_SIZE = 15.
HEIGHT_SPACING = 0.1
TILE_SAMPLES = round(TILE_SIZE / HEIGHT_SPACING)
MAX_TERRAIN_HEIGHT = 0.04


@dataclass(kw_only=True)
class Q2TerrainCfg(SubTerrainCfg):
    """Q2's quantized uniform height grid represented by a MuJoCo heightfield."""

    mixed_stance: bool = False
    grid_stance: bool = False

    def function(self, difficulty, spec, rng):
        del difficulty
        width, length = self.size
        # The original samples at 0.05 m, linearly resamples to the 0.1 m grid,
        # then rounds to the 0.01 m elevation units used by the collision map.
        x = np.linspace(0., width, round(width / 0.05))
        y = np.linspace(0., length, round(length / 0.05))
        samples = rng.integers(0, 5, size=(len(x), len(y)))
        grid = np.meshgrid(np.linspace(0., width, TILE_SAMPLES),
                           np.linspace(0., length, TILE_SAMPLES), indexing="ij")
        height = np.rint(RegularGridInterpolator((x, y), samples)(tuple(grid)))
        vertical_scale = MAX_TERRAIN_HEIGHT
        if self.grid_stance:
            column = len(spec.hfields) % TERRAIN_TILES
            if column < 12:
                height.fill(0.)
            elif column < 18:
                vertical_scale = .01
            else:
                # Opposite 2 degree grades within the central 2 m of the tile.
                vertical_scale = 2 * np.tan(np.deg2rad(2.))
                ramp = ((np.arange(TILE_SAMPLES) - TILE_SAMPLES // 2) * HEIGHT_SPACING)
                height[:] = 2 + (1 if column == 18 else -1) * 2 * ramp.clip(-1, 1)[:, None]
        elif self.mixed_stance:
            # mjlab generates row-major tiles and distributes environments evenly
            # across columns. MuJoCo normalizes each field independently.
            column = len(spec.hfields) % TERRAIN_TILES
            if column < 14:
                height.fill(0.)
            elif column < 18:
                vertical_scale = 0.01
        # Pad the last sample so collision vertices remain 0.1 m apart.
        vertices = np.pad(height, ((0, 1), (0, 1)), mode="edge")
        field = spec.add_hfield(
            name=f"q2_height_{len(spec.hfields)}", size=(width / 2, length / 2, vertical_scale, 0.05),
            nrow=vertices.shape[1], ncol=vertices.shape[0], userdata=(vertices.T / 4.).ravel().tolist(),
        )
        geom = spec.body("terrain").add_geom(
            type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname=field.name,
            pos=(width / 2, length / 2, 0.), group=0,
            friction=(1., 0.005, 0.0001), rgba=(0.43, 0.46, 0.42, 1.),
        )
        center = height[65:85, 65:85]
        return TerrainOutput(origin=np.array([width / 2, length / 2, center.max() * vertical_scale / 4.]),
                             geometries=[TerrainGeometry(geom=geom, hfield=field)])


def make_q2_terrain(seed: int) -> TerrainGeneratorCfg:
    return TerrainGeneratorCfg(
        seed=seed, curriculum=False, size=(TILE_SIZE, TILE_SIZE),
        num_rows=TERRAIN_TILES, num_cols=TERRAIN_TILES,
        border_width=5., border_height=0.1, sub_terrains={"q2": Q2TerrainCfg()},
    )
