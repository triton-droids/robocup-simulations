"""Rough ground for the walk, as in B-Human's walk training (IsaacGymRL,
envs/K1.yaml "terrain" and utils/terrain.py): half of the patches have random
heights of +-5 cm (drawn every 0.2 m in 5 mm steps), half have 20 rectangles of
1-2 m that stand 1 or 2 cm above or below the ground, with a flat 3 m square
in the middle. A flat border surrounds the patches; a robot that walks far
into it is moved to the opposite border, as theirs is (wrap).

HeightMap gives the ground height under any point, which the environment needs
for the trunk height, the foot contacts and the start pose.

Contacts: with randomized foot friction the feet have contact priority, and
their stiff contact (time constant 1 ms) on a height field throws the robot
up; bwalk_cfg.ROUGH_FOOT_SOLREF softens it on this ground.

Differences from theirs: the patches are 10 m x 20 m in a 4 x 4 grid (theirs:
8 patches in a row); every patch has the same friction (theirs: a friction per
5 m square; here the friction is randomized per robot, bwalk_cfg.py).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

import mujoco
import numpy as np
import torch
from mjlab.terrains import TerrainGeneratorCfg
from mjlab.terrains.heightfield_terrains import HfDiscreteObstaclesTerrainCfg
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput

PATCH = (10.0, 20.0)  # m
ROWS, COLS = 4, 4
BORDER = 5.0  # m of flat ground around the patches
RANDOM_HEIGHT = 0.1  # m, peak to peak
DISCRETE_HEIGHT = 0.02  # m
RESOLUTION = 0.05  # m, of the height map


@dataclass(kw_only=True)
class RandomHeightsCfg(SubTerrainCfg):
    """Isaac Gym's random_uniform_terrain: heights drawn every ``spacing`` in
    steps of ``step`` within +-``height`` / 2 and joined by straight lines.
    (mjlab's HfRandomUniformTerrainCfg joins them by a cubic spline, which
    overshoots to almost twice the range, and puts the lowest point at 0.)"""

    height: float = RANDOM_HEIGHT
    step: float = 0.005
    spacing: float = 0.2
    horizontal_scale: float = 0.1

    def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
        cells = [int(a / self.horizontal_scale) for a in self.size]
        coarse = [int(a / self.spacing) for a in self.size]
        levels = np.arange(-0.5 * self.height, 0.5 * self.height + self.step, self.step)
        drawn = rng.choice(levels, size=coarse)
        at = [np.linspace(0, c - 1, k) for c, k in zip(coarse, cells, strict=True)]  # in drawn points
        i0 = [np.clip(np.floor(a).astype(int), 0, c - 2) for a, c in zip(at, coarse, strict=True)]
        fx, fy = (at[0] - i0[0])[:, None], (at[1] - i0[1])[None, :]
        heights = ((1 - fx) * (1 - fy) * drawn[np.ix_(i0[0], i0[1])] + fx * (1 - fy) * drawn[np.ix_(i0[0] + 1, i0[1])]
                   + (1 - fx) * fy * drawn[np.ix_(i0[0], i0[1] + 1)] + fx * fy * drawn[np.ix_(i0[0] + 1, i0[1] + 1)])
        low, span = float(heights.min()), float(heights.max() - heights.min())
        field = spec.add_hfield(
            name=f"hfield_{uuid.uuid4().hex}", size=[self.size[0] / 2, self.size[1] / 2, span, span],
            nrow=cells[1], ncol=cells[0],  # rows along y
            userdata=((heights.T - low) / span).flatten().astype(np.float32).tolist())
        geom = spec.body("terrain").add_geom(type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname=field.name,
                                             pos=[self.size[0] / 2, self.size[1] / 2, low])
        origin = np.array([self.size[0] / 2, self.size[1] / 2, 0.0])
        return TerrainOutput(origin=origin, geometries=[TerrainGeometry(geom=geom, hfield=field)])


def rough_terrain_cfg(seed: int | None = 0) -> TerrainGeneratorCfg:
    return TerrainGeneratorCfg(
        seed=seed, curriculum=False, size=PATCH, border_width=BORDER, num_rows=ROWS, num_cols=COLS,
        sub_terrains={
            "random": RandomHeightsCfg(proportion=0.5),
            "discrete": HfDiscreteObstaclesTerrainCfg(
                proportion=0.5, obstacle_height_mode="choice", obstacle_width_range=(1.0, 2.0),
                obstacle_height_range=(DISCRETE_HEIGHT, DISCRETE_HEIGHT), num_obstacles=20, platform_width=3.0,
                horizontal_scale=0.1, vertical_scale=0.005),
        })


class HeightMap:
    """The ground height (m) at world points, from the model's height fields
    (0 elsewhere: the plane or the border). Linear between grid points."""

    def __init__(self, model: mujoco.MjModel, device: str, resolution: float = RESOLUTION):
        fields = [g for g in range(model.ngeom) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_HFIELD]
        self.flat = not fields
        self.half = torch.zeros(2, device=device)
        self.resolution = resolution
        self.grid = torch.zeros(2, 2, device=device)
        if self.flat:
            return
        boxes = []
        for g in fields:
            assert np.allclose(model.geom_quat[g], (1, 0, 0, 0)), "rotated height field"
            h = model.geom_dataid[g]
            boxes.append((model.geom_pos[g], model.hfield_size[h]))
        half = np.max([np.abs(p[:2]) + s[:2] for p, s in boxes], axis=0)
        nodes = [int(np.ceil(2 * a / resolution)) + 1 for a in half]
        xs, ys = (np.linspace(-a, a, k) for a, k in zip(half, nodes, strict=True))
        grid = np.zeros((nodes[0], nodes[1]))
        for g, (pos, size) in zip(fields, boxes, strict=True):
            h = model.geom_dataid[g]
            rows, cols = model.hfield_nrow[h], model.hfield_ncol[h]
            adr = model.hfield_adr[h]
            data = model.hfield_data[adr:adr + rows * cols].reshape(rows, cols)  # [y, x], 0-1
            ix = np.nonzero(np.abs(xs - pos[0]) <= size[0])[0]
            iy = np.nonzero(np.abs(ys - pos[1]) <= size[1])[0]
            u = (xs[ix] - pos[0] + size[0]) / (2 * size[0]) * (cols - 1)
            v = (ys[iy] - pos[1] + size[1]) / (2 * size[1]) * (rows - 1)
            u0, v0 = np.clip(np.floor(u).astype(int), 0, cols - 2), np.clip(np.floor(v).astype(int), 0, rows - 2)
            fu, fv = (u - u0)[:, None], (v - v0)[None, :]
            d = data.T  # [x, y]
            value = ((1 - fu) * (1 - fv) * d[np.ix_(u0, v0)] + fu * (1 - fv) * d[np.ix_(u0 + 1, v0)]
                     + (1 - fu) * fv * d[np.ix_(u0, v0 + 1)] + fu * fv * d[np.ix_(u0 + 1, v0 + 1)])
            grid[np.ix_(ix, iy)] = pos[2] + size[2] * value
        self.half = torch.as_tensor(half, dtype=torch.float, device=device)
        self.step = torch.as_tensor([2 * a / (k - 1) for a, k in zip(half, nodes, strict=True)],
                                    dtype=torch.float, device=device)
        self.grid = torch.as_tensor(grid, dtype=torch.float, device=device)

    def __call__(self, xy: torch.Tensor) -> torch.Tensor:
        """Heights for points of shape (..., 2)."""
        if self.flat:
            return torch.zeros(xy.shape[:-1], device=xy.device)
        p = (xy + self.half) / self.step
        nx, ny = self.grid.shape
        x, y = p[..., 0].clamp(0, nx - 1), p[..., 1].clamp(0, ny - 1)
        x0, y0 = x.floor().long().clamp(max=nx - 2), y.floor().long().clamp(max=ny - 2)
        fx, fy = x - x0, y - y0
        g = self.grid
        return ((1 - fx) * (1 - fy) * g[x0, y0] + fx * (1 - fy) * g[x0 + 1, y0]
                + (1 - fx) * fy * g[x0, y0 + 1] + fx * fy * g[x0 + 1, y0 + 1])


def wrap_limits() -> tuple[tuple[float, float], tuple[float, float]]:
    """Per axis: (the distance from the middle beyond which a robot is moved,
    how far it is moved): three quarters into the border, to one quarter into
    the opposite border."""
    return tuple((0.5 * n * size + 0.75 * BORDER, n * size + BORDER)
                 for n, size in ((ROWS, PATCH[0]), (COLS, PATCH[1])))
