"""SWC → 二值 mask / 3D 高斯 heatmap。

坐标约定：SWC 的 x,y,z 映射到体素索引需与体积头文件一致；
各向异性默认体素尺寸 0.2×0.2×1.0 µm（CWMBS）。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np


@dataclass
class SwcNode:
    id: int
    type: int
    x: float
    y: float
    z: float
    radius: float
    parent: int


def parse_swc(path: Union[str, Path]) -> List[SwcNode]:
    """解析 SWC：`id type x y z radius parent`。跳过 `#` 注释行。"""
    nodes: List[SwcNode] = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.replace(",", " ").split()
            if len(parts) < 7:
                continue
            nodes.append(
                SwcNode(
                    id=int(float(parts[0])),
                    type=int(float(parts[1])),
                    x=float(parts[2]),
                    y=float(parts[3]),
                    z=float(parts[4]),
                    radius=float(parts[5]),
                    parent=int(float(parts[6])),
                )
            )
    return nodes


def _voxel_xyz(
    node: SwcNode,
    origin: Sequence[float] = (0.0, 0.0, 0.0),
    spacing: Sequence[float] = (1.0, 1.0, 1.0),
) -> Tuple[float, float, float]:
    """世界坐标 → 体素坐标（浮点）。"""
    return (
        (node.x - origin[0]) / spacing[0],
        (node.y - origin[1]) / spacing[1],
        (node.z - origin[2]) / spacing[2],
    )


def _draw_sphere(
    mask: np.ndarray,
    cz: float,
    cy: float,
    cx: float,
    radius: float,
) -> None:
    """在 mask 上画球体（前景=1）。"""
    r = max(float(radius), 1.0)
    z0, z1 = max(0, int(cz - r - 1)), min(mask.shape[0], int(cz + r + 2))
    y0, y1 = max(0, int(cy - r - 1)), min(mask.shape[1], int(cy + r + 2))
    x0, x1 = max(0, int(cx - r - 1)), min(mask.shape[2], int(cx + r + 2))
    if z0 >= z1 or y0 >= y1 or x0 >= x1:
        return
    zz, yy, xx = np.ogrid[z0:z1, y0:y1, x0:x1]
    dist2 = (zz - cz) ** 2 + (yy - cy) ** 2 + (xx - cx) ** 2
    mask[z0:z1, y0:y1, x0:x1] |= dist2 <= (r * r)


def _draw_cylinder(
    mask: np.ndarray,
    p0: Tuple[float, float, float],
    p1: Tuple[float, float, float],
    radius: float,
) -> None:
    """父→子圆柱栅格化（体素步进）。p = (z, y, x)。"""
    z0, y0, x0 = p0
    z1, y1, x1 = p1
    length = np.sqrt((z1 - z0) ** 2 + (y1 - y0) ** 2 + (x1 - x0) ** 2)
    n = max(int(np.ceil(length * 2)), 1)
    r = max(float(radius), 1.0)
    for t in np.linspace(0.0, 1.0, n):
        _draw_sphere(mask, z0 + t * (z1 - z0), y0 + t * (y1 - y0), x0 + t * (x1 - x0), r)


def swc_to_mask(
    nodes: Sequence[SwcNode],
    shape: Tuple[int, int, int],
    *,
    origin: Sequence[float] = (0.0, 0.0, 0.0),
    spacing: Sequence[float] = (1.0, 1.0, 1.0),
    default_radius: float = 1.5,
) -> np.ndarray:
    """SWC 半径圆柱/球体素化 → `uint8` 二值 mask，shape=(D,H,W)。"""
    mask = np.zeros(shape, dtype=np.uint8)
    by_id = {n.id: n for n in nodes}
    for node in nodes:
        cx, cy, cz = _voxel_xyz(node, origin, spacing)
        r = node.radius if node.radius > 0 else default_radius
        # SWC 常为 x,y,z → 我们存 (z,y,x)
        _draw_sphere(mask, cz, cy, cx, r / spacing[0] if spacing[0] else r)
        if node.parent < 0 or node.parent not in by_id:
            continue
        parent = by_id[node.parent]
        px, py, pz = _voxel_xyz(parent, origin, spacing)
        pr = parent.radius if parent.radius > 0 else default_radius
        rad = 0.5 * (r + pr)
        rad_vx = rad / max(min(spacing), 1e-6)
        _draw_cylinder(mask, (pz, py, px), (cz, cy, cx), rad_vx)
    return mask


def _children_count(nodes: Sequence[SwcNode]) -> dict:
    counts = {n.id: 0 for n in nodes}
    for n in nodes:
        if n.parent in counts:
            counts[n.parent] += 1
    return counts


def select_keypoints(
    nodes: Sequence[SwcNode],
    *,
    include_soma: bool = True,
    include_bifur: bool = True,
    include_tips: bool = False,
) -> Tuple[List[SwcNode], List[SwcNode]]:
    """返回 (soma_nodes, bifur_nodes)；tip 可选并入 bifur 列表末尾。"""
    children = _children_count(nodes)
    somas, bifurs = [], []
    for n in nodes:
        if include_soma and n.type == 1:
            somas.append(n)
        if include_bifur and children.get(n.id, 0) >= 2:
            bifurs.append(n)
        if include_tips and children.get(n.id, 0) == 0 and n.parent >= 0:
            bifurs.append(n)
    return somas, bifurs


def _place_gaussian(
    hm: np.ndarray,
    cz: float,
    cy: float,
    cx: float,
    sigma: Sequence[float],
) -> None:
    """写入 3D 高斯，多峰取 max。"""
    sz, sy, sx = sigma
    rz, ry, rx = int(3 * sz + 1), int(3 * sy + 1), int(3 * sx + 1)
    z0, z1 = max(0, int(cz) - rz), min(hm.shape[0], int(cz) + rz + 1)
    y0, y1 = max(0, int(cy) - ry), min(hm.shape[1], int(cy) + ry + 1)
    x0, x1 = max(0, int(cx) - rx), min(hm.shape[2], int(cx) + rx + 1)
    if z0 >= z1 or y0 >= y1 or x0 >= x1:
        return
    zz, yy, xx = np.mgrid[z0:z1, y0:y1, x0:x1]
    g = np.exp(
        -(((zz - cz) ** 2) / (2 * sz * sz + 1e-8)
          + ((yy - cy) ** 2) / (2 * sy * sy + 1e-8)
          + ((xx - cx) ** 2) / (2 * sx * sx + 1e-8))
    )
    patch = hm[z0:z1, y0:y1, x0:x1]
    np.maximum(patch, g, out=patch)


def swc_to_heatmap(
    nodes: Sequence[SwcNode],
    shape: Tuple[int, int, int],
    *,
    origin: Sequence[float] = (0.0, 0.0, 0.0),
    spacing: Sequence[float] = (1.0, 1.0, 1.0),
    sigma: Sequence[float] = (2.0, 2.0, 1.0),
    separate_channels: bool = False,
) -> np.ndarray:
    """SWC 关键点 → heatmap。

    - `separate_channels=False`：soma∪bifur 单通道 `(1,D,H,W)`
    - `True`：`(2,D,H,W)` — ch0=soma, ch1=bifur
    `sigma` 按 (z,y,x) 体素；CWMBS 各向异性推荐 `(2,2,1)` 对应文档 σ=(2,2,1)。
    """
    somas, bifurs = select_keypoints(nodes)
    if separate_channels:
        hm = np.zeros((2, *shape), dtype=np.float32)
        channels = [(0, somas), (1, bifurs)]
    else:
        hm = np.zeros((1, *shape), dtype=np.float32)
        channels = [(0, list(somas) + list(bifurs))]

    # 文档 σ=(2,2,1) 为 (x,y,z) 风格时，此处入参已约定 (z,y,x)
    for ch, group in channels:
        for node in group:
            cx, cy, cz = _voxel_xyz(node, origin, spacing)
            _place_gaussian(hm[ch], cz, cy, cx, sigma)
    return hm


def rasterize_swc_file(
    swc_path: Union[str, Path],
    shape: Tuple[int, int, int],
    *,
    origin: Sequence[float] = (0.0, 0.0, 0.0),
    spacing: Sequence[float] = (0.2, 0.2, 1.0),
    separate_channels: bool = False,
    default_radius: float = 1.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """便捷：路径 → (mask, heatmap)。spacing 默认 CWMBS µm/voxel。"""
    nodes = parse_swc(swc_path)
    mask = swc_to_mask(
        nodes, shape, origin=origin, spacing=spacing, default_radius=default_radius
    )
    # 文档 σ=(2,2,1) 适应各向异性 → 体素空间 (z,y,x)≈(1,2,2)
    hm = swc_to_heatmap(
        nodes,
        shape,
        origin=origin,
        spacing=spacing,
        sigma=(1.0, 2.0, 2.0),
        separate_channels=separate_channels,
    )
    return mask, hm
