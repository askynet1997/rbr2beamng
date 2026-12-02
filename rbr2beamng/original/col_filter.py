"""Filter downward-facing Original RBR COL triangles close to drivable surfaces.

RBR's COL ray-triangle intersection (``FUN_004FD760`` / ``FUN_004FD480``) is
strictly single-sided and backface-culled, so downward wheel rays ignore
downward-facing triangles. BeamNG's static triangle collider gives every face a
0.2 m backface thickness along its normal, so downward-facing COL triangles
close to an upward surface (stray inverted slivers above/below the road or thin
bridge deck undersides) grab or burst tires.

A strongly downward-facing triangle (``nz < -0.5`` in BeamNG winding) is
dropped when its XY projection has positive-area overlap with an upward-facing
triangle (``nz > 0.5``) and the vertical distance ``|z_down - z_up|`` is
strictly less than ``vertical_threshold`` (default 1.5 m) somewhere on the
overlap. Genuine ceilings with at least 1.5 m clearance from every overlapping
upward surface, vertical/steep walls (``nz >= -0.5``), and isolated overhangs
with no overlapping upward surface are preserved.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

DOWNWARD_COLLISION_VERTICAL_THRESHOLD_M = 1.5

_DOWNWARD_NORMAL_Z = -0.5
_UPWARD_NORMAL_Z = 0.5
_MIN_CROSS_LEN_SQ = 1e-20
_CELL_SIZES = (1.5, 8.0, 64.0)
_MAX_GRID_CELLS = 64
_QUERY_CHUNK_SIZE = 100_000
_OVERLAP_AREA_EPS = 1e-6
_FAST_DISK_RADIUS = 2e-3  # pi * r^2 ~= 1.26e-5 >> _OVERLAP_AREA_EPS


def _clip_triangle_xy(
    d0: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
    u0: np.ndarray,
    u1: np.ndarray,
    u2: np.ndarray,
) -> list[tuple[float, float]]:
    """Clip CCW triangle (d0, d1, d2) against CCW triangle (u0, u1, u2) in local XY."""
    ox, oy = float(d0[0]), float(d0[1])
    poly: list[tuple[float, float]] = [
        (0.0, 0.0),
        (float(d1[0]) - ox, float(d1[1]) - oy),
        (float(d2[0]) - ox, float(d2[1]) - oy),
    ]
    ux = (float(u0[0]) - ox, float(u1[0]) - ox, float(u2[0]) - ox)
    uy = (float(u0[1]) - oy, float(u1[1]) - oy, float(u2[1]) - oy)
    for i in range(3):
        ax, ay = ux[i], uy[i]
        j = (i + 1) % 3
        ex, ey = ux[j] - ax, uy[j] - ay
        clipped: list[tuple[float, float]] = []
        px, py = poly[-1]
        ps = ex * (py - ay) - ey * (px - ax)
        for cx, cy in poly:
            cs = ex * (cy - ay) - ey * (cx - ax)
            if cs >= 0.0:
                if ps < 0.0:
                    t = ps / (ps - cs)
                    clipped.append((px + t * (cx - px), py + t * (cy - py)))
                clipped.append((cx, cy))
            elif ps >= 0.0:
                t = ps / (ps - cs)
                clipped.append((px + t * (cx - px), py + t * (cy - py)))
            px, py, ps = cx, cy, cs
        if len(clipped) < 3:
            return []
        poly = clipped
    return poly


def _overlap_within_z(
    d_tri: np.ndarray,
    d_plane: np.ndarray,
    u_tri: np.ndarray,
    u_plane: np.ndarray,
    threshold: float,
) -> bool:
    """Exact interior XY overlap and affine vertical-separation test."""
    # In BeamNG winding, D (nz < -0.5) is CW in XY -> (d0, d2, d1) is CCW;
    # U (nz > 0.5) is already CCW in XY -> (u0, u1, u2).
    poly = _clip_triangle_xy(
        d_tri[0],
        d_tri[2],
        d_tri[1],
        u_tri[0],
        u_tri[1],
        u_tri[2],
    )
    if len(poly) < 3:
        return False
    area2 = 0.0
    px, py = poly[-1]
    for cx, cy in poly:
        area2 += px * cy - cx * py
        px, py = cx, cy
    if area2 <= 2.0 * _OVERLAP_AREA_EPS:
        return False
    # dz(x, y) = z_D(x, y) - z_U(x, y) is affine on the convex overlap polygon,
    # so its extrema lie at the polygon vertices.
    ox, oy = float(d_tri[0, 0]), float(d_tri[0, 1])
    da = float(d_plane[0] - u_plane[0])
    db = float(d_plane[1] - u_plane[1])
    dc = float(d_plane[2] - u_plane[2]) + da * ox + db * oy
    min_dz = float("inf")
    max_dz = float("-inf")
    for lx, ly in poly:
        dz = da * lx + db * ly + dc
        if dz < min_dz:
            min_dz = dz
        if dz > max_dz:
            max_dz = dz
    return min_dz < threshold and max_dz > -threshold


def _all_outside(
    ax: np.ndarray,
    ay: np.ndarray,
    bx: np.ndarray,
    by: np.ndarray,
    px0: np.ndarray,
    py0: np.ndarray,
    px1: np.ndarray,
    py1: np.ndarray,
    px2: np.ndarray,
    py2: np.ndarray,
) -> np.ndarray:
    ex = bx - ax
    ey = by - ay
    return (
        (ex * (py0 - ay) - ey * (px0 - ax) <= 0.0)
        & (ex * (py1 - ay) - ey * (px1 - ax) <= 0.0)
        & (ex * (py2 - ay) - ey * (px2 - ax) <= 0.0)
    )


def _process_candidate_pairs(
    cand_d: np.ndarray,
    cand_u: np.ndarray,
    dropped_d: np.ndarray,
    d_tris: np.ndarray,
    d_plane: np.ndarray,
    u_tris: np.ndarray,
    u_plane: np.ndarray,
    threshold: float,
) -> None:
    if len(cand_d) == 0:
        return
    dt = d_tris[cand_d]
    ut = u_tris[cand_u]
    u0x, u0y = ut[:, 0, 0], ut[:, 0, 1]
    u1x, u1y = ut[:, 1, 0], ut[:, 1, 1]
    u2x, u2y = ut[:, 2, 0], ut[:, 2, 1]
    d0x, d0y = dt[:, 0, 0], dt[:, 0, 1]
    d1x, d1y = dt[:, 2, 0], dt[:, 2, 1]
    d2x, d2y = dt[:, 1, 0], dt[:, 1, 1]

    separated = (
        _all_outside(u0x, u0y, u1x, u1y, d0x, d0y, d1x, d1y, d2x, d2y)
        | _all_outside(u1x, u1y, u2x, u2y, d0x, d0y, d1x, d1y, d2x, d2y)
        | _all_outside(u2x, u2y, u0x, u0y, d0x, d0y, d1x, d1y, d2x, d2y)
        | _all_outside(d0x, d0y, d1x, d1y, u0x, u0y, u1x, u1y, u2x, u2y)
        | _all_outside(d1x, d1y, d2x, d2y, u0x, u0y, u1x, u1y, u2x, u2y)
        | _all_outside(d2x, d2y, d0x, d0y, u0x, u0y, u1x, u1y, u2x, u2y)
    )
    keep = ~separated
    if not np.any(keep):
        return
    cand_d = cand_d[keep]
    cand_u = cand_u[keep]
    dt = dt[keep]
    ut = ut[keep]

    dp = d_plane[cand_d]
    up = u_plane[cand_u]
    da = dp[:, 0] - up[:, 0]
    db = dp[:, 1] - up[:, 1]
    dc_off = dp[:, 2] - up[:, 2]
    dz_d = da[:, None] * dt[:, :, 0] + db[:, None] * dt[:, :, 1] + dc_off[:, None]
    dz_u = da[:, None] * ut[:, :, 0] + db[:, None] * ut[:, :, 1] + dc_off[:, None]
    z_keep = ~(
        np.all(dz_d >= threshold, axis=1)
        | np.all(dz_d <= -threshold, axis=1)
        | np.all(dz_u >= threshold, axis=1)
        | np.all(dz_u <= -threshold, axis=1)
    )
    if not np.any(z_keep):
        return
    cand_d = cand_d[z_keep]
    cand_u = cand_u[z_keep]

    for di, ui in zip(cand_d.tolist(), cand_u.tolist()):
        if dropped_d[di]:
            continue
        if _overlap_within_z(
            d_tris[di],
            d_plane[di],
            u_tris[ui],
            u_plane[ui],
            threshold,
        ):
            dropped_d[di] = True


def _fast_centroid_pass(
    d_indices: np.ndarray,
    u_indices: np.ndarray,
    cell_size: float,
    dropped_d: np.ndarray,
    d_cent: np.ndarray,
    d_inradius_ok: np.ndarray,
    u_tris: np.ndarray,
    u_min: np.ndarray,
    u_max: np.ndarray,
    u_plane: np.ndarray,
    u_edge_len: np.ndarray,
    threshold: float,
) -> None:
    """Drop obvious overlaps in one vectorized pass using each D's centroid cell."""
    eligible = d_indices[d_inradius_ok[d_indices] & (~dropped_d[d_indices])]
    if len(eligible) == 0 or len(u_indices) == 0:
        return
    inv_cell = 1.0 / cell_size
    d_cx = np.floor(d_cent[eligible, 0] * inv_cell).astype(np.int64)
    d_cy = np.floor(d_cent[eligible, 1] * inv_cell).astype(np.int64)
    ox_c = int(d_cx.min())
    oy_c = int(d_cy.min())
    max_x_c = int(d_cx.max())
    max_y_c = int(d_cy.max())
    ny = max_y_c - oy_c + 1
    if (max_x_c - ox_c + 1) * ny >= 2**62:
        return

    d_keys = (d_cx - ox_c) * ny + (d_cy - oy_c)
    order = np.argsort(d_keys)
    d_keys_sorted = d_keys[order]
    d_ids_sorted = eligible[order]
    unique_keys, first_pos, key_counts = np.unique(
        d_keys_sorted,
        return_index=True,
        return_counts=True,
    )

    u_cmin = np.maximum(
        np.floor(u_min[u_indices, :2] * inv_cell).astype(np.int64),
        (ox_c, oy_c),
    )
    u_cmax = np.minimum(
        np.floor(u_max[u_indices, :2] * inv_cell).astype(np.int64),
        (max_x_c, max_y_c),
    )
    u_span = np.maximum(u_cmax - u_cmin + 1, 0)
    u_ncells = u_span[:, 0] * u_span[:, 1]
    fit_pos = np.flatnonzero((u_ncells > 0) & (u_ncells <= _MAX_GRID_CELLS))

    n_uk = len(unique_keys)
    for start in range(0, len(fit_pos), _QUERY_CHUNK_SIZE):
        sub = fit_pos[start : start + _QUERY_CHUNK_SIZE]
        su = u_indices[sub]
        usc = u_ncells[sub]
        u_rep = np.repeat(su, usc)
        ustarts = np.cumsum(usc) - usc
        ulocal = np.arange(len(u_rep), dtype=np.int64) - np.repeat(ustarts, usc)
        usy = np.repeat(u_span[sub, 1], usc)
        udx, udy = np.divmod(ulocal, usy)
        ucx = np.repeat(u_cmin[sub, 0], usc) + udx
        ucy = np.repeat(u_cmin[sub, 1], usc) + udy
        u_keys = (ucx - ox_c) * ny + (ucy - oy_c)

        pos = np.searchsorted(unique_keys, u_keys)
        hit = (pos < n_uk) & (unique_keys[np.minimum(pos, n_uk - 1)] == u_keys)
        if not np.any(hit):
            continue
        hit_u = u_rep[hit]
        hit_pos = pos[hit]
        hit_counts = key_counts[hit_pos]
        hit_first = first_pos[hit_pos]

        pair_u = np.repeat(hit_u, hit_counts)
        pstarts = np.cumsum(hit_counts) - hit_counts
        plocal = np.arange(len(pair_u), dtype=np.int64) - np.repeat(
            pstarts,
            hit_counts,
        )
        pair_d = d_ids_sorted[np.repeat(hit_first, hit_counts) + plocal]

        dc = d_cent[pair_d]
        ok = (
            (~dropped_d[pair_d])
            & (dc[:, 0] >= u_min[pair_u, 0])
            & (dc[:, 0] <= u_max[pair_u, 0])
            & (dc[:, 1] >= u_min[pair_u, 1])
            & (dc[:, 1] <= u_max[pair_u, 1])
            & (dc[:, 2] > u_min[pair_u, 2] - threshold)
            & (dc[:, 2] < u_max[pair_u, 2] + threshold)
        )
        if not np.any(ok):
            continue
        pd = pair_d[ok]
        pu = pair_u[ok]
        dc = dc[ok]
        ut = u_tris[pu]
        u0x, u0y = ut[:, 0, 0], ut[:, 0, 1]
        u1x, u1y = ut[:, 1, 0], ut[:, 1, 1]
        u2x, u2y = ut[:, 2, 0], ut[:, 2, 1]
        uel = u_edge_len[pu]
        inside = (
            (u1x - u0x) * (dc[:, 1] - u0y) - (u1y - u0y) * (dc[:, 0] - u0x)
            >= _FAST_DISK_RADIUS * uel[:, 0]
        ) & (
            (u2x - u1x) * (dc[:, 1] - u1y) - (u2y - u1y) * (dc[:, 0] - u1x)
            >= _FAST_DISK_RADIUS * uel[:, 1]
        ) & (
            (u0x - u2x) * (dc[:, 1] - u2y) - (u0y - u2y) * (dc[:, 0] - u2x)
            >= _FAST_DISK_RADIUS * uel[:, 2]
        )
        if not np.any(inside):
            continue
        pd = pd[inside]
        pu = pu[inside]
        dc = dc[inside]
        z_u = u_plane[pu, 0] * dc[:, 0] + u_plane[pu, 1] * dc[:, 1] + u_plane[pu, 2]
        dz_ok = np.abs(dc[:, 2] - z_u) < threshold
        if np.any(dz_ok):
            dropped_d[pd[dz_ok]] = True


def _direct_test_d_against_u(
    d_indices: np.ndarray,
    u_indices: np.ndarray,
    dropped_d: np.ndarray,
    d_tris: np.ndarray,
    d_min: np.ndarray,
    d_max: np.ndarray,
    d_plane: np.ndarray,
    u_tris: np.ndarray,
    u_min: np.ndarray,
    u_max: np.ndarray,
    u_plane: np.ndarray,
    threshold: float,
) -> None:
    d_indices = d_indices[~dropped_d[d_indices]]
    if len(d_indices) == 0 or len(u_indices) == 0:
        return
    uu_min = u_min[u_indices]
    uu_max = u_max[u_indices]
    for di in d_indices.tolist():
        if dropped_d[di]:
            continue
        cand_loc = np.flatnonzero(
            (uu_max[:, 0] >= d_min[di, 0])
            & (uu_min[:, 0] <= d_max[di, 0])
            & (uu_max[:, 1] >= d_min[di, 1])
            & (uu_min[:, 1] <= d_max[di, 1])
            & (uu_max[:, 2] > d_min[di, 2] - threshold)
            & (uu_min[:, 2] < d_max[di, 2] + threshold)
        )
        if len(cand_loc):
            _process_candidate_pairs(
                np.full(len(cand_loc), di, dtype=np.int64),
                u_indices[cand_loc],
                dropped_d,
                d_tris,
                d_plane,
                u_tris,
                u_plane,
                threshold,
            )


def _direct_test_u_against_d(
    d_indices: np.ndarray,
    u_indices: np.ndarray,
    dropped_d: np.ndarray,
    d_tris: np.ndarray,
    d_min: np.ndarray,
    d_max: np.ndarray,
    d_plane: np.ndarray,
    u_tris: np.ndarray,
    u_min: np.ndarray,
    u_max: np.ndarray,
    u_plane: np.ndarray,
    threshold: float,
) -> None:
    d_indices = d_indices[~dropped_d[d_indices]]
    if len(d_indices) == 0 or len(u_indices) == 0:
        return
    dd_min = d_min[d_indices]
    dd_max = d_max[d_indices]
    for ui in u_indices.tolist():
        cand_loc = np.flatnonzero(
            (~dropped_d[d_indices])
            & (dd_max[:, 0] >= u_min[ui, 0])
            & (dd_min[:, 0] <= u_max[ui, 0])
            & (dd_max[:, 1] >= u_min[ui, 1])
            & (dd_min[:, 1] <= u_max[ui, 1])
            & (dd_max[:, 2] > u_min[ui, 2] - threshold)
            & (dd_min[:, 2] < u_max[ui, 2] + threshold)
        )
        if len(cand_loc):
            _process_candidate_pairs(
                d_indices[cand_loc],
                np.full(len(cand_loc), ui, dtype=np.int64),
                dropped_d,
                d_tris,
                d_plane,
                u_tris,
                u_plane,
                threshold,
            )


def _query_grid_pair(
    d_indices: np.ndarray,
    u_indices: np.ndarray,
    cell_size: float,
    dropped_d: np.ndarray,
    d_tris: np.ndarray,
    d_min: np.ndarray,
    d_max: np.ndarray,
    d_plane: np.ndarray,
    u_tris: np.ndarray,
    u_min: np.ndarray,
    u_max: np.ndarray,
    u_plane: np.ndarray,
    threshold: float,
) -> None:
    """Test all (d, u) in d_indices x u_indices that fit within _MAX_GRID_CELLS at cell_size."""
    d_indices = d_indices[~dropped_d[d_indices]]
    if len(d_indices) == 0 or len(u_indices) == 0:
        return

    inv_cell = 1.0 / cell_size
    d_cmin = np.floor(d_min[d_indices, :2] * inv_cell).astype(np.int64)
    d_cmax = np.floor(d_max[d_indices, :2] * inv_cell).astype(np.int64)
    d_span = d_cmax - d_cmin + 1
    d_ncells = d_span[:, 0] * d_span[:, 1]

    ox_c = int(d_cmin[:, 0].min())
    oy_c = int(d_cmin[:, 1].min())
    max_x_c = int(d_cmax[:, 0].max())
    max_y_c = int(d_cmax[:, 1].max())
    ny = max_y_c - oy_c + 1
    if (max_x_c - ox_c + 1) * ny >= 2**62:
        _direct_test_d_against_u(
            d_indices,
            u_indices,
            dropped_d,
            d_tris,
            d_min,
            d_max,
            d_plane,
            u_tris,
            u_min,
            u_max,
            u_plane,
            threshold,
        )
        return

    d_rep = np.repeat(d_indices, d_ncells)
    starts = np.cumsum(d_ncells) - d_ncells
    local = np.arange(len(d_rep), dtype=np.int64) - np.repeat(starts, d_ncells)
    sy = np.repeat(d_span[:, 1], d_ncells)
    dx, dy = np.divmod(local, sy)
    cx = np.repeat(d_cmin[:, 0], d_ncells) + dx
    cy = np.repeat(d_cmin[:, 1], d_ncells) + dy
    d_keys = (cx - ox_c) * ny + (cy - oy_c)

    order = np.argsort(d_keys)
    d_keys_sorted = d_keys[order]
    d_ids_sorted = d_rep[order]
    unique_keys, first_pos, key_counts = np.unique(
        d_keys_sorted,
        return_index=True,
        return_counts=True,
    )

    u_cmin = np.maximum(
        np.floor(u_min[u_indices, :2] * inv_cell).astype(np.int64),
        (ox_c, oy_c),
    )
    u_cmax = np.minimum(
        np.floor(u_max[u_indices, :2] * inv_cell).astype(np.int64),
        (max_x_c, max_y_c),
    )
    u_span = np.maximum(u_cmax - u_cmin + 1, 0)
    u_ncells = u_span[:, 0] * u_span[:, 1]
    active_pos = np.flatnonzero(u_ncells > 0)

    n_uk = len(unique_keys)
    for start in range(0, len(active_pos), _QUERY_CHUNK_SIZE):
        sub = active_pos[start : start + _QUERY_CHUNK_SIZE]
        su = u_indices[sub]
        usc = u_ncells[sub]
        u_rep = np.repeat(su, usc)
        ustarts = np.cumsum(usc) - usc
        ulocal = np.arange(len(u_rep), dtype=np.int64) - np.repeat(ustarts, usc)
        usy = np.repeat(u_span[sub, 1], usc)
        udx, udy = np.divmod(ulocal, usy)
        ucx = np.repeat(u_cmin[sub, 0], usc) + udx
        ucy = np.repeat(u_cmin[sub, 1], usc) + udy
        u_keys = (ucx - ox_c) * ny + (ucy - oy_c)

        pos = np.searchsorted(unique_keys, u_keys)
        hit = (pos < n_uk) & (unique_keys[np.minimum(pos, n_uk - 1)] == u_keys)
        if not np.any(hit):
            continue
        hit_u = u_rep[hit]
        hit_pos = pos[hit]
        hit_counts = key_counts[hit_pos]
        hit_first = first_pos[hit_pos]

        pair_u = np.repeat(hit_u, hit_counts)
        pstarts = np.cumsum(hit_counts) - hit_counts
        plocal = np.arange(len(pair_u), dtype=np.int64) - np.repeat(
            pstarts,
            hit_counts,
        )
        pair_d = d_ids_sorted[np.repeat(hit_first, hit_counts) + plocal]

        aabb_ok = (
            (~dropped_d[pair_d])
            & (u_max[pair_u, 0] >= d_min[pair_d, 0])
            & (u_min[pair_u, 0] <= d_max[pair_d, 0])
            & (u_max[pair_u, 1] >= d_min[pair_d, 1])
            & (u_min[pair_u, 1] <= d_max[pair_d, 1])
            & (u_max[pair_u, 2] > d_min[pair_d, 2] - threshold)
            & (u_min[pair_u, 2] < d_max[pair_d, 2] + threshold)
        )
        if np.any(aabb_ok):
            _process_candidate_pairs(
                pair_d[aabb_ok],
                pair_u[aabb_ok],
                dropped_d,
                d_tris,
                d_plane,
                u_tris,
                u_plane,
                threshold,
            )


def _assign_grid_levels(
    xy_min: np.ndarray,
    xy_max: np.ndarray,
) -> np.ndarray:
    """Return the first grid level in _CELL_SIZES fitting each AABB (or len(_CELL_SIZES))."""
    levels = np.full(len(xy_min), len(_CELL_SIZES), dtype=np.int8)
    for level, cell_size in enumerate(_CELL_SIZES):
        unassigned = levels == len(_CELL_SIZES)
        if not np.any(unassigned):
            break
        inv = 1.0 / cell_size
        span = (
            np.floor(xy_max[unassigned] * inv).astype(np.int64)
            - np.floor(xy_min[unassigned] * inv).astype(np.int64)
            + 1
        )
        fits = (span[:, 0] * span[:, 1]) <= _MAX_GRID_CELLS
        idx = np.flatnonzero(unassigned)
        levels[idx[fits]] = level
    return levels


def repaired_closed_manifold_winding_mask(
    vertices: np.ndarray,
    raw_faces: np.ndarray,
) -> np.ndarray:
    """Return a boolean mask of faces to flip to orient closed mixed-winding shells outward.

    ``raw_faces`` uses raw COL winding ``(a, b, c)``, which becomes ``(a, c, b)``
    on BeamNG export. Only closed, orientable 2-manifold components that have
    at least one orientation-mismatch edge and non-zero signed volume are
    repaired so every face points outward in BeamNG winding.
    """
    face_count = len(raw_faces)
    flip_mask = np.zeros(face_count, dtype=bool)
    if face_count < 4:
        return flip_mask

    faces = np.asarray(raw_faces, dtype=np.int64)[:, (0, 2, 1)]
    u = faces[:, (0, 1, 2)].ravel()
    v = faces[:, (1, 2, 0)].ravel()
    owner = np.repeat(np.arange(face_count, dtype=np.int64), 3)
    non_degenerate = u != v
    if not np.all(non_degenerate):
        u = u[non_degenerate]
        v = v[non_degenerate]
        owner = owner[non_degenerate]
    if len(u) == 0:
        return flip_mask

    forward = u < v
    lo = np.where(forward, u, v).astype(np.uint64)
    hi = np.where(forward, v, u).astype(np.uint64)
    keys = (lo << np.uint64(32)) | hi
    order = np.argsort(keys, kind="mergesort")
    keys = keys[order]
    owner = owner[order]
    forward = forward[order]

    change = np.empty(len(keys) + 1, dtype=bool)
    change[0] = True
    change[-1] = True
    change[1:-1] = keys[1:] != keys[:-1]
    starts = np.flatnonzero(change[:-1])
    counts = np.diff(np.flatnonzero(change))

    manifold = counts == 2
    man_starts = starts[manifold]
    if len(man_starts) == 0:
        return flip_mask

    f1 = owner[man_starts]
    f2 = owner[man_starts + 1]
    mismatch = forward[man_starts] == forward[man_starts + 1]
    if not np.any(mismatch):
        return flip_mask

    disqualified = np.zeros(face_count, dtype=bool)
    if np.any(~non_degenerate):
        disqualified[np.flatnonzero(~non_degenerate.reshape((-1, 3)).all(axis=1))] = True
    for bad_start, bad_count in zip(starts[~manifold], counts[~manifold]):
        disqualified[owner[bad_start : bad_start + bad_count]] = True

    adjacency: dict[int, list[tuple[int, bool]]] = {}
    for left, right, is_mismatch in zip(f1.tolist(), f2.tolist(), mismatch.tolist()):
        adjacency.setdefault(left, []).append((right, is_mismatch))
        adjacency.setdefault(right, []).append((left, is_mismatch))

    verts64 = np.asarray(vertices, dtype=np.float64)
    visited = np.zeros(face_count, dtype=bool)
    seed_faces = np.unique(np.concatenate((f1[mismatch], f2[mismatch])))

    for seed in seed_faces.tolist():
        if visited[seed]:
            continue
        color: dict[int, int] = {seed: 0}
        queue = [seed]
        visited[seed] = True
        valid_shell = not disqualified[seed]
        head = 0
        while head < len(queue):
            current = queue[head]
            head += 1
            if disqualified[current]:
                valid_shell = False
            current_color = color[current]
            for neighbor, edge_mismatch in adjacency.get(current, ()):
                expected = current_color ^ int(edge_mismatch)
                existing = color.get(neighbor)
                if existing is None:
                    color[neighbor] = expected
                    visited[neighbor] = True
                    queue.append(neighbor)
                elif existing != expected:
                    valid_shell = False
        if not valid_shell or len(queue) < 4:
            continue
        comp_indices = np.asarray(queue, dtype=np.int64)
        comp_flips = np.fromiter(
            (color[face_index] == 1 for face_index in queue),
            dtype=bool,
            count=len(queue),
        )
        oriented = faces[comp_indices].copy()
        oriented[comp_flips] = oriented[comp_flips][:, (0, 2, 1)]
        origin = verts64[oriented[0, 0]]
        v0 = verts64[oriented[:, 0]] - origin
        v1 = verts64[oriented[:, 1]] - origin
        v2 = verts64[oriented[:, 2]] - origin
        signed_volume = float(
            np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0
        )
        if abs(signed_volume) <= 1e-4:
            continue
        if signed_volume < 0.0:
            comp_flips = ~comp_flips
        flip_mask[comp_indices[comp_flips]] = True

    return flip_mask


def dropped_downward_col_triangles(
    subtree_meshes: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    vertical_threshold: float = DOWNWARD_COLLISION_VERTICAL_THRESHOLD_M,
    swap_winding: bool = True,
) -> tuple[np.ndarray, ...]:
    """Return a per-subtree boolean mask of downward-facing COL triangles to drop.

    When ``swap_winding`` is True (default), ``subtree_meshes`` holds
    ``(vertices, raw_col_faces)`` pairs in raw COL winding ``(a, b, c)``,
    which becomes ``(a, c, b)`` on BeamNG export. When False, faces are
    already in BeamNG winding.
    """
    counts = [len(faces) for _vertices, faces in subtree_meshes]
    if vertical_threshold <= 0.0 or not any(counts):
        return tuple(np.zeros(count, dtype=bool) for count in counts)

    tris_list = [
        np.asarray(vertices, dtype=np.float32)[
            faces[:, (0, 2, 1)] if swap_winding else faces
        ]
        for vertices, faces in subtree_meshes
        if len(faces)
    ]
    all_tris32 = np.concatenate(tris_list, axis=0)
    total = len(all_tris32)

    v0 = all_tris32[:, 0].astype(np.float64)
    e1 = all_tris32[:, 1].astype(np.float64) - v0
    e2 = all_tris32[:, 2].astype(np.float64) - v0
    cross = np.cross(e1, e2)
    del v0, e1, e2
    norm_sq = np.einsum("ij,ij->i", cross, cross)
    valid = norm_sq > _MIN_CROSS_LEN_SQ
    nz = np.zeros(total, dtype=np.float64)
    nz[valid] = cross[valid, 2] / np.sqrt(norm_sq[valid])

    down_idx = np.flatnonzero(valid & (nz < _DOWNWARD_NORMAL_Z))
    up_idx = np.flatnonzero(valid & (nz > _UPWARD_NORMAL_Z))
    if len(down_idx) == 0 or len(up_idx) == 0:
        return tuple(np.zeros(count, dtype=bool) for count in counts)

    d_tris = all_tris32[down_idx].astype(np.float64)
    d_min = d_tris.min(axis=1)
    d_max = d_tris.max(axis=1)
    d_cent = d_tris.mean(axis=1)
    de0 = np.hypot(d_tris[:, 1, 0] - d_tris[:, 0, 0], d_tris[:, 1, 1] - d_tris[:, 0, 1])
    de1 = np.hypot(d_tris[:, 2, 0] - d_tris[:, 1, 0], d_tris[:, 2, 1] - d_tris[:, 1, 1])
    de2 = np.hypot(d_tris[:, 0, 0] - d_tris[:, 2, 0], d_tris[:, 0, 1] - d_tris[:, 2, 1])
    d_inradius_ok = np.abs(cross[down_idx, 2]) >= (
        3.0 * _FAST_DISK_RADIUS * np.maximum(np.maximum(de0, de1), de2)
    )

    g_min = d_min.min(axis=0).astype(np.float32)
    g_max = d_max.max(axis=0).astype(np.float32)
    g_min[2] = np.float32(float(d_min[:, 2].min()) - vertical_threshold - 1e-2)
    g_max[2] = np.float32(float(d_max[:, 2].max()) + vertical_threshold + 1e-2)

    u_tris32 = all_tris32[up_idx]
    u_min32 = u_tris32.min(axis=1)
    u_max32 = u_tris32.max(axis=1)
    in_global = (
        (u_max32[:, 0] >= g_min[0])
        & (u_min32[:, 0] <= g_max[0])
        & (u_max32[:, 1] >= g_min[1])
        & (u_min32[:, 1] <= g_max[1])
        & (u_max32[:, 2] > g_min[2])
        & (u_min32[:, 2] < g_max[2])
    )
    up_idx = up_idx[in_global]
    if len(up_idx) == 0:
        return tuple(np.zeros(count, dtype=bool) for count in counts)

    u_tris = u_tris32[in_global].astype(np.float64)
    u_min = u_min32[in_global].astype(np.float64)
    u_max = u_max32[in_global].astype(np.float64)
    del u_tris32, u_min32, u_max32, all_tris32

    u_edge_len = np.empty((len(up_idx), 3), dtype=np.float64)
    u_edge_len[:, 0] = np.hypot(
        u_tris[:, 1, 0] - u_tris[:, 0, 0],
        u_tris[:, 1, 1] - u_tris[:, 0, 1],
    )
    u_edge_len[:, 1] = np.hypot(
        u_tris[:, 2, 0] - u_tris[:, 1, 0],
        u_tris[:, 2, 1] - u_tris[:, 1, 1],
    )
    u_edge_len[:, 2] = np.hypot(
        u_tris[:, 0, 0] - u_tris[:, 2, 0],
        u_tris[:, 0, 1] - u_tris[:, 2, 1],
    )

    d_cross = cross[down_idx]
    d_plane = np.empty((len(down_idx), 3), dtype=np.float64)
    d_plane[:, 0] = -d_cross[:, 0] / d_cross[:, 2]
    d_plane[:, 1] = -d_cross[:, 1] / d_cross[:, 2]
    d_plane[:, 2] = (
        d_tris[:, 0, 2]
        - d_plane[:, 0] * d_tris[:, 0, 0]
        - d_plane[:, 1] * d_tris[:, 0, 1]
    )

    u_cross = cross[up_idx]
    u_plane = np.empty((len(up_idx), 3), dtype=np.float64)
    u_plane[:, 0] = -u_cross[:, 0] / u_cross[:, 2]
    u_plane[:, 1] = -u_cross[:, 1] / u_cross[:, 2]
    u_plane[:, 2] = (
        u_tris[:, 0, 2]
        - u_plane[:, 0] * u_tris[:, 0, 0]
        - u_plane[:, 1] * u_tris[:, 0, 1]
    )

    dropped_d = np.zeros(len(down_idx), dtype=bool)
    all_d = np.arange(len(down_idx), dtype=np.int64)
    all_u = np.arange(len(up_idx), dtype=np.int64)

    _fast_centroid_pass(
        all_d,
        all_u,
        _CELL_SIZES[0],
        dropped_d,
        d_cent,
        d_inradius_ok,
        u_tris,
        u_min,
        u_max,
        u_plane,
        u_edge_len,
        vertical_threshold,
    )

    # Disjoint multi-level partition: every (d, u) pair is tested at
    # max(level(d), level(u)), or directly if either overflows the coarsest grid.
    d_levels = _assign_grid_levels(d_min[:, :2], d_max[:, :2])
    u_levels = _assign_grid_levels(u_min[:, :2], u_max[:, :2])
    huge_level = len(_CELL_SIZES)

    for level, cell_size in enumerate(_CELL_SIZES):
        u_at = np.flatnonzero(u_levels == level)
        if len(u_at):
            d_le = np.flatnonzero((d_levels <= level) & (~dropped_d))
            _query_grid_pair(
                d_le,
                u_at,
                cell_size,
                dropped_d,
                d_tris,
                d_min,
                d_max,
                d_plane,
                u_tris,
                u_min,
                u_max,
                u_plane,
                vertical_threshold,
            )
        if level > 0:
            d_at = np.flatnonzero((d_levels == level) & (~dropped_d))
            if len(d_at):
                u_lt = np.flatnonzero(u_levels < level)
                _query_grid_pair(
                    d_at,
                    u_lt,
                    cell_size,
                    dropped_d,
                    d_tris,
                    d_min,
                    d_max,
                    d_plane,
                    u_tris,
                    u_min,
                    u_max,
                    u_plane,
                    vertical_threshold,
                )

    huge_d = np.flatnonzero((d_levels == huge_level) & (~dropped_d))
    if len(huge_d):
        _direct_test_d_against_u(
            huge_d,
            all_u,
            dropped_d,
            d_tris,
            d_min,
            d_max,
            d_plane,
            u_tris,
            u_min,
            u_max,
            u_plane,
            vertical_threshold,
        )

    huge_u = np.flatnonzero(u_levels == huge_level)
    if len(huge_u):
        rem_d = np.flatnonzero(~dropped_d)
        _direct_test_u_against_d(
            rem_d,
            huge_u,
            dropped_d,
            d_tris,
            d_min,
            d_max,
            d_plane,
            u_tris,
            u_min,
            u_max,
            u_plane,
            vertical_threshold,
        )

    dropped_flat = np.zeros(total, dtype=bool)
    dropped_flat[down_idx[dropped_d]] = True
    masks: list[np.ndarray] = []
    offset = 0
    for count in counts:
        masks.append(dropped_flat[offset : offset + count])
        offset += count
    return tuple(masks)
