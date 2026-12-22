"""Raw-mesh, exactly decomposable topology costs for Stage-2 TopoFT.

This module is deliberately separate from the historical mesh-manifold reward.
No mesh postprocessing or differentiable mesh operation is performed here.
"""

from __future__ import annotations

import concurrent.futures
import ctypes
import math
import os
from pathlib import Path
from typing import Any, Iterable

import numpy as np


TOPOFT_WEIGHTS = (0.3, 0.2, 0.5, 0.1)
_OPEN3D_EXECUTOR: concurrent.futures.ThreadPoolExecutor | None = None
_NATIVE_TOPOLOGY_FUNCTION = None
_NATIVE_TOPOLOGY_ATTEMPTED = False


def _validated_topoft_weights(
    weights: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    values = tuple(float(value) for value in weights)
    if len(values) != 4 or any(not math.isfinite(value) or value < 0.0 for value in values):
        raise ValueError("TopoFT requires four finite non-negative weights")
    return values


def compute_topoft_scalar_cost(
    *,
    nonmanifold_edge_count: int | float,
    nonmanifold_vertex_count: int | float,
    boundary_edge_count: int | float,
    edge_total_count: int | float,
    vertex_total_count: int | float,
    reference_edge_total_count: int | float,
    reference_vertex_total_count: int | float | None = None,
    weights: tuple[float, float, float, float] = TOPOFT_WEIGHTS,
    empty_faces: bool = False,
) -> dict[str, float | int]:
    """Compute the sample-level TopoFT cost from raw mesh counts only."""
    w1, w2, w3, w4 = _validated_topoft_weights(weights)
    values = {
        "nonmanifold_edge_count": float(nonmanifold_edge_count),
        "nonmanifold_vertex_count": float(nonmanifold_vertex_count),
        "boundary_edge_count": float(boundary_edge_count),
        "edge_total_count": float(edge_total_count),
        "vertex_total_count": float(vertex_total_count),
        "reference_edge_total_count": float(reference_edge_total_count),
    }
    if any(not math.isfinite(value) or value < 0.0 for value in values.values()):
        raise ValueError("TopoFT counts must be finite and non-negative")
    nme = values["nonmanifold_edge_count"]
    nmv = values["nonmanifold_vertex_count"]
    bnd = values["boundary_edge_count"]
    edge_total = values["edge_total_count"]
    vertex_total = values["vertex_total_count"]
    edge_ref = values["reference_edge_total_count"]
    if edge_ref <= 0.0:
        raise ValueError("TopoFT requires a positive reference edge total")
    if nme > edge_total or bnd > edge_total or nmv > vertex_total:
        raise ValueError("TopoFT defect counts cannot exceed their mesh totals")

    edge_ratio = edge_total / edge_ref
    edge_relative_deviation = abs(1.0 - edge_ratio)
    edge_penalty = w4 * edge_relative_deviation
    edge_deviation_sign = 1.0 if edge_total < edge_ref else (-1.0 if edge_total > edge_ref else 0.0)
    if edge_total == 0.0:
        if not bool(empty_faces):
            raise ValueError("zero-edge TopoFT mesh must be marked empty_faces")
        topology_cost = w1 + w2 + w3
    else:
        if vertex_total <= 0.0:
            raise ValueError("positive-edge TopoFT mesh requires vertices")
        topology_cost = w1 * nme / edge_total + w2 * nmv / vertex_total + w3 * bnd / edge_total
    total_cost = topology_cost + edge_penalty
    if not math.isfinite(total_cost):
        raise ValueError("TopoFT scalar cost is not finite")
    return {
        "r": float(total_cost),
        "topology_cost": float(topology_cost),
        "edge_complexity_penalty": float(edge_penalty),
        "edge_total_ratio": float(edge_ratio),
        "edge_relative_deviation": float(edge_relative_deviation),
        "edge_deviation_sign": float(edge_deviation_sign),
    }


def _spatial_coords(value: Any, *, allow_batch: bool) -> np.ndarray:
    coords = np.asarray(value)
    if coords.ndim != 2 or coords.shape[1] not in ({3, 4} if allow_batch else {4}):
        raise ValueError("invalid voxel coordinate shape")
    coords = coords[:, -3:]
    if not np.isfinite(coords).all() or not np.equal(coords, np.floor(coords)).all():
        raise ValueError("non-integral voxel coordinates")
    return coords.astype(np.int64, copy=False)


def _nonmanifold_vertex_ids(faces: np.ndarray, unique_edges: np.ndarray,
                            inverse: np.ndarray, edge_counts: np.ndarray) -> np.ndarray:
    """Count disconnected incident-face fans, including NME endpoints.

    Corners of a face are disjoint-set nodes. Faces sharing an edge incident to
    a vertex connect their corresponding corners at that vertex.
    """
    num_corners = int(faces.size)
    parent = np.arange(num_corners, dtype=np.int64)
    size = np.ones(num_corners, dtype=np.int32)

    def root(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = int(parent[node])
        return node

    def union(first: int, second: int) -> None:
        first, second = root(first), root(second)
        if first == second:
            return
        if size[first] < size[second]:
            first, second = second, first
        parent[second] = first
        size[first] += size[second]

    face_edges = np.stack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]), axis=1).reshape(-1, 2)
    order = np.argsort(inverse, kind="stable")
    starts = np.concatenate(([0], np.cumsum(edge_counts)))
    for edge_id in np.flatnonzero(edge_counts >= 2):
        positions = order[starts[edge_id]:starts[edge_id + 1]]
        face_ids = positions // 3
        first_corners = face_ids * 3 + positions % 3
        second_corners = face_ids * 3 + (positions % 3 + 1) % 3
        at_first_endpoint = face_edges[positions, 0] == unique_edges[edge_id, 0]
        first_endpoint_corners = np.where(at_first_endpoint, first_corners, second_corners)
        second_endpoint_corners = np.where(at_first_endpoint, second_corners, first_corners)
        for corners in (first_endpoint_corners, second_endpoint_corners):
            anchor = int(corners[0])
            for corner in corners[1:]:
                union(anchor, int(corner))
    roots = np.fromiter((root(index) for index in range(num_corners)), dtype=np.int64, count=num_corners)
    # A vertex is non-manifold by the paper definition iff its corners have
    # more than one connected component. No edge-defect de-duplication.
    pairs = faces.reshape(-1).astype(np.int64) * num_corners + roots
    component_vertices = np.unique(pairs) // num_corners
    components_per_vertex = np.bincount(component_vertices, minlength=int(faces.max()) + 1)
    return np.flatnonzero(components_per_vertex > 1)


def _open3d_nonmanifold_vertex_ids(vertices: np.ndarray,
                                   faces: np.ndarray) -> np.ndarray | None:
    """Run only Open3D's read-only fan query, returning None when unavailable."""
    try:
        import open3d as o3d
    except ImportError:
        return None
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(np.asarray(vertices[:, :3], dtype=np.float64))
    mesh.triangles = o3d.utility.Vector3iVector(np.asarray(faces, dtype=np.int32))
    return np.asarray(mesh.get_non_manifold_vertices(), dtype=np.int64)


def _open3d_executor() -> concurrent.futures.ThreadPoolExecutor:
    """One auxiliary thread per topology process overlaps Open3D with edge sorting."""
    global _OPEN3D_EXECUTOR
    if _OPEN3D_EXECUTOR is None:
        _OPEN3D_EXECUTOR = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="topoft-open3d"
        )
    return _OPEN3D_EXECUTOR


def _native_topology_function():
    """Load the packaged C/OpenMP fan-connectivity kernel when supported."""
    global _NATIVE_TOPOLOGY_FUNCTION, _NATIVE_TOPOLOGY_ATTEMPTED
    if _NATIVE_TOPOLOGY_ATTEMPTED:
        return _NATIVE_TOPOLOGY_FUNCTION
    _NATIVE_TOPOLOGY_ATTEMPTED = True
    library = Path(__file__).with_name("_topoft_native.so")
    if not library.is_file():
        return None
    try:
        function = ctypes.CDLL(str(library)).topoft_nonmanifold_vertex_flags
        pointer = ctypes.POINTER
        function.argtypes = [
            pointer(ctypes.c_int64), pointer(ctypes.c_int64), pointer(ctypes.c_int64),
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            pointer(ctypes.c_uint8), ctypes.c_int,
        ]
        function.restype = ctypes.c_int
        _NATIVE_TOPOLOGY_FUNCTION = function
    except (AttributeError, OSError):
        _NATIVE_TOPOLOGY_FUNCTION = None
    return _NATIVE_TOPOLOGY_FUNCTION


def _native_nonmanifold_vertex_ids(faces: np.ndarray, inverse: np.ndarray,
                                   edge_counts: np.ndarray,
                                   vertex_count: int) -> np.ndarray | None:
    function = _native_topology_function()
    if function is None:
        return None
    face_array = np.ascontiguousarray(faces, dtype=np.int64)
    inverse_array = np.ascontiguousarray(inverse, dtype=np.int64)
    count_array = np.ascontiguousarray(edge_counts, dtype=np.int64)
    max_edge_incidence = int(count_array.max(initial=0))
    native_incidence_limit = max(
        2, int(os.environ.get("TOPOFT_NATIVE_MAX_EDGE_INCIDENCE", "64"))
    )
    if max_edge_incidence > native_incidence_limit:
        # Highly collapsed meshes can put millions of faces on one edge. A
        # single DSU edge group then cannot be parallelized and Open3D's fan
        # query is the safer bounded-latency implementation.
        return None
    output = np.zeros(int(vertex_count), dtype=np.uint8)
    pointer = ctypes.POINTER
    threads = max(1, int(os.environ.get("TOPOFT_NATIVE_THREADS", "1")))
    status = function(
        face_array.ctypes.data_as(pointer(ctypes.c_int64)),
        inverse_array.ctypes.data_as(pointer(ctypes.c_int64)),
        count_array.ctypes.data_as(pointer(ctypes.c_int64)),
        len(face_array), len(count_array), int(vertex_count),
        output.ctypes.data_as(pointer(ctypes.c_uint8)), threads,
    )
    return np.flatnonzero(output) if status == 0 else None


def _encoded_unique_edges(raw_edges: np.ndarray, vertex_count: int
                          ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the exact np.unique(axis=0) result using a faster scalar edge key."""
    vertex_count = int(vertex_count)
    if vertex_count <= 0 or vertex_count > np.iinfo(np.int64).max // vertex_count:
        raise ValueError("raw mesh has too many vertices for integer edge encoding")
    endpoint_edges = np.asarray(raw_edges).reshape(-1, 2)
    first = np.minimum(endpoint_edges[:, 0], endpoint_edges[:, 1])
    second = np.maximum(endpoint_edges[:, 0], endpoint_edges[:, 1])
    edge_codes, inverse, edge_counts = np.unique(
        first * vertex_count + second, return_inverse=True, return_counts=True,
    )
    unique_edges = np.column_stack((edge_codes // vertex_count, edge_codes % vertex_count))
    return unique_edges, inverse, edge_counts


def compute_topoft_mesh_token_counts(
    vertices: Any, faces: Any, shape_slat_coords: Any, geometry_token_coords: Any,
    *, grid_resolution: int = 32, geometry_grid_resolution: int = 512,
    reference_only: bool = False,
) -> dict[str, Any]:
    """Assign raw mesh elements to SLat tokens; reference needs only E and V."""
    shape = np.asarray(shape_slat_coords)
    shape_spatial = _spatial_coords(shape, allow_batch=False)
    geometry = _spatial_coords(geometry_token_coords, allow_batch=True)
    vertex_array = np.asarray(vertices)
    face_array = np.asarray(faces)
    if vertex_array.ndim != 2 or vertex_array.shape[1] < 3:
        raise ValueError("invalid raw mesh vertices")
    empty_faces = face_array.size == 0 and (
        (face_array.ndim == 1) or (face_array.ndim == 2 and face_array.shape[1] == 3)
    )
    if len(vertex_array) == 0:
        if reference_only:
            raise ValueError("reference raw mesh requires vertices")
        if not empty_faces or len(geometry) != 0:
            raise ValueError("invalid empty raw mesh")
        if grid_resolution <= 0 or geometry_grid_resolution <= 0:
            raise ValueError("invalid grid resolution")
        if np.any((shape_spatial < 0) | (shape_spatial >= grid_resolution)):
            raise ValueError("shape-SLat coordinate out of bounds")
        shape_codes = np.ravel_multi_index(shape_spatial.T, (grid_resolution,) * 3)
        if len(np.unique(shape_codes)) != len(shape_spatial):
            raise ValueError("duplicate shape-SLat active coordinate")
        num_tokens = len(shape_spatial)
        zeros = np.zeros(num_tokens, dtype=np.float64)
        return {
            "coords": np.asarray(shape[:, :4], dtype=np.int32),
            "c_edge": zeros.copy(),
            "c_vertex": zeros.copy(),
            "c_nme": zeros.copy(),
            "c_nmv": zeros.copy(),
            "c_bnd": zeros.copy(),
            "edge_total_count": 0,
            "vertex_total_count": 0,
            "nonmanifold_edge_count": 0,
            "nonmanifold_vertex_count": 0,
            "boundary_edge_count": 0,
            "empty_faces": True,
        }
    if not np.isfinite(vertex_array[:, :3]).all() or len(geometry) != len(vertex_array):
        raise ValueError("invalid or unaligned geometry-token provenance")
    if not empty_faces and (face_array.ndim != 2 or face_array.shape[1] != 3):
        raise ValueError("raw mesh requires triangular faces")
    if empty_faces and reference_only:
        raise ValueError("reference raw mesh requires triangular faces")
    if not np.isfinite(face_array).all() or not np.equal(face_array, np.floor(face_array)).all():
        raise ValueError("non-integral raw mesh faces")
    face_array = face_array.astype(np.int64, copy=False)
    if empty_faces:
        face_array = face_array.reshape(0, 3)
    if np.any((face_array < 0) | (face_array >= len(vertex_array))):
        raise ValueError("invalid raw mesh face index")
    if np.any((face_array[:, 0] == face_array[:, 1]) |
              (face_array[:, 1] == face_array[:, 2]) |
              (face_array[:, 2] == face_array[:, 0])):
        raise ValueError("repeated vertex index in raw face")
    if grid_resolution <= 0 or geometry_grid_resolution <= 0:
        raise ValueError("invalid grid resolution")
    if np.any((geometry < 0) | (geometry >= geometry_grid_resolution)):
        raise ValueError("O-Voxel coordinate out of bounds")
    if np.any((shape_spatial < 0) | (shape_spatial >= grid_resolution)):
        raise ValueError("shape-SLat coordinate out of bounds")
    shape_codes = np.ravel_multi_index(shape_spatial.T, (grid_resolution,) * 3)
    if len(np.unique(shape_codes)) != len(shape_spatial):
        raise ValueError("duplicate shape-SLat active coordinate")
    parent_coords = (geometry * int(grid_resolution)) // int(geometry_grid_resolution)
    parent_codes = np.ravel_multi_index(parent_coords.T, (grid_resolution,) * 3)
    order = np.argsort(shape_codes)
    sorted_codes = shape_codes[order]
    positions = np.searchsorted(sorted_codes, parent_codes)
    valid = positions < len(sorted_codes)
    valid_positions = np.flatnonzero(valid)
    valid[valid_positions] = sorted_codes[positions[valid_positions]] == parent_codes[valid_positions]
    if not np.all(valid):
        missing = parent_coords[np.flatnonzero(~valid)[0]].tolist()
        raise ValueError(f"O-Voxel parent lacks active shape-SLat token: {missing}")
    token_ids = order[positions]

    if empty_faces:
        # The decoder can emit vertices without any triangles. Preserve its
        # vertex provenance and make the collapse explicit in the token cost.
        num_tokens = len(shape_spatial)
        return {
            "coords": np.asarray(shape[:, :4], dtype=np.int32),
            "c_edge": np.zeros(num_tokens, dtype=np.float64),
            "c_vertex": np.bincount(token_ids, minlength=num_tokens).astype(np.float64),
            "c_nme": np.zeros(num_tokens, dtype=np.float64),
            "c_nmv": np.zeros(num_tokens, dtype=np.float64),
            "c_bnd": np.zeros(num_tokens, dtype=np.float64),
            "edge_total_count": 0,
            "vertex_total_count": int(len(vertex_array)),
            "nonmanifold_edge_count": 0,
            "nonmanifold_vertex_count": 0,
            "boundary_edge_count": 0,
            "empty_faces": True,
        }

    raw_edges = np.stack((face_array[:, [0, 1]], face_array[:, [1, 2]], face_array[:, [2, 0]]), axis=1)
    nonmanifold_future = None
    if not reference_only and _native_topology_function() is None:
        # This query depends only on vertices/faces, while edge identity and
        # counts depend only on faces. Both native kernels release the GIL, so
        # execute them concurrently inside each candidate process.
        nonmanifold_future = _open3d_executor().submit(
            _open3d_nonmanifold_vertex_ids, vertex_array, face_array
        )
    if reference_only:
        # A one-dimensional key preserves exact undirected edge identity and
        # avoids the expensive structured-row sort in np.unique(axis=0).
        endpoint_edges = raw_edges.reshape(-1, 2)
        vertex_count = int(len(vertex_array))
        if vertex_count > np.iinfo(np.int64).max // vertex_count:
            raise ValueError("raw mesh has too many vertices for integer edge encoding")
        first = np.minimum(endpoint_edges[:, 0], endpoint_edges[:, 1])
        second = np.maximum(endpoint_edges[:, 0], endpoint_edges[:, 1])
        edge_codes = np.unique(first * vertex_count + second)
        unique_edges = np.column_stack((edge_codes // vertex_count, edge_codes % vertex_count))
    else:
        unique_edges, inverse, edge_counts = _encoded_unique_edges(raw_edges, len(vertex_array))
    num_tokens = len(shape_spatial)

    def edge_mass(edges: np.ndarray) -> np.ndarray:
        return np.bincount(
            token_ids[edges.reshape(-1)],
            weights=np.full(edges.size, 0.5, dtype=np.float64),
            minlength=num_tokens,
        ).astype(np.float64)

    counts = {
        "coords": np.asarray(shape[:, :4], dtype=np.int32),
        "c_edge": edge_mass(unique_edges),
        "c_vertex": np.bincount(token_ids, minlength=num_tokens).astype(np.float64),
        "edge_total_count": int(len(unique_edges)),
        "vertex_total_count": int(len(vertex_array)),
    }
    if not reference_only:
        nonmanifold_edges = unique_edges[edge_counts > 2]
        boundary_edges = unique_edges[edge_counts == 1]
        nonmanifold_vertices = _native_nonmanifold_vertex_ids(
            face_array, inverse, edge_counts, len(vertex_array)
        )
        if nonmanifold_vertices is None:
            open3d_vertices = (
                nonmanifold_future.result() if nonmanifold_future is not None
                else _open3d_nonmanifold_vertex_ids(vertex_array, face_array)
            )
            nonmanifold_vertices = (
                _nonmanifold_vertex_ids(face_array, unique_edges, inverse, edge_counts)
                if open3d_vertices is None else open3d_vertices
            )
        counts.update({
            "c_nme": edge_mass(nonmanifold_edges),
            "c_nmv": np.bincount(token_ids[nonmanifold_vertices], minlength=num_tokens).astype(np.float64),
            "c_bnd": edge_mass(boundary_edges),
            "nonmanifold_edge_count": int(len(nonmanifold_edges)),
            "nonmanifold_vertex_count": int(len(nonmanifold_vertices)),
            "boundary_edge_count": int(len(boundary_edges)),
        })
    return counts


def average_topoft_reference_counts(samples: Iterable[tuple[str, dict[str, Any] | None]],
                                    *, coords: Any) -> dict[str, Any]:
    """Average local and total counts over one identical valid-sample set."""
    expected = np.asarray(coords, dtype=np.int32)
    valid: list[tuple[str, dict[str, Any]]] = []
    excluded: dict[str, str] = {}
    for sample_id, counts in samples:
        try:
            if counts is None:
                raise ValueError("decode_or_mapping_failed")
            if counts.get("error"):
                raise ValueError(str(counts["error"]))
            if not np.array_equal(np.asarray(counts["coords"], dtype=np.int32), expected):
                raise ValueError("reference token coordinate mismatch")
            for local, total in (("c_edge", "edge_total_count"), ("c_vertex", "vertex_total_count")):
                array = np.asarray(counts[local], dtype=np.float64)
                number = float(counts[total])
                if array.shape != (len(expected),) or not np.isfinite(array).all() or not np.isfinite(number) or number <= 0:
                    raise ValueError(f"invalid reference {local}")
            valid.append((sample_id, counts))
        except (ValueError, KeyError, TypeError) as exc:
            excluded[sample_id] = str(exc)
    if not valid:
        raise ValueError(f"condition has zero valid reference samples: {excluded}")
    edge_local = np.mean([np.asarray(item["c_edge"], dtype=np.float64) for _, item in valid], axis=0)
    vertex_local = np.mean([np.asarray(item["c_vertex"], dtype=np.float64) for _, item in valid], axis=0)
    edge_total = float(np.mean([item["edge_total_count"] for _, item in valid]))
    vertex_total = float(np.mean([item["vertex_total_count"] for _, item in valid]))
    return {
        "coords": expected,
        "c_ref_edge": edge_local,
        "c_ref_vertex": vertex_local,
        "reference_edge_total_count": edge_total,
        "reference_vertex_total_count": vertex_total,
        "valid_reference_sample_ids": [sample_id for sample_id, _ in valid],
        "valid_reference_sample_count": len(valid),
        "excluded_reference_samples": excluded,
    }


def compute_topoft_token_cost(generated: dict[str, Any], reference: dict[str, Any],
                              *, weights: tuple[float, float, float, float] = TOPOFT_WEIGHTS,
                              debug_invariants: bool | None = None) -> dict[str, Any]:
    """Two-sided edge-complexity cost with an exactly additive token attribution."""
    if not np.array_equal(np.asarray(generated["coords"]), np.asarray(reference["coords"])):
        raise ValueError("reference and generated token coordinates differ")
    w1, w2, w3, w4 = _validated_topoft_weights(weights)
    edge_total = float(generated["edge_total_count"])
    vertex_total = float(generated["vertex_total_count"])
    edge_ref = float(reference.get("E_ref", reference.get("reference_edge_total_count", 0)))
    c_ref_edge = np.asarray(
        reference.get("E_ref_per_token", reference.get("c_ref_edge")), dtype=np.float64
    )
    c_edge = np.asarray(generated["c_edge"], dtype=np.float64)
    if c_ref_edge.shape != c_edge.shape:
        raise ValueError("reference edge attribution shape differs from generated tokens")
    if debug_invariants is None:
        debug_invariants = os.environ.get("TOPOFT_DEBUG_COST_INVARIANTS", "0").strip().lower() in {
            "1", "true", "yes", "on",
        }
    scalar = compute_topoft_scalar_cost(
        nonmanifold_edge_count=generated["nonmanifold_edge_count"],
        nonmanifold_vertex_count=generated["nonmanifold_vertex_count"],
        boundary_edge_count=generated["boundary_edge_count"],
        edge_total_count=edge_total,
        vertex_total_count=vertex_total,
        reference_edge_total_count=edge_ref,
        weights=(w1, w2, w3, w4),
        empty_faces=bool(generated.get("empty_faces", False)),
    )
    if edge_total == 0:
        # The ordinary defect ratios are undefined at |E|=0. Assign their
        # maximum possible cost to this collapsed mesh, distributed over the
        # reference edge support, plus the ordinary complexity penalties.
        edge_penalty = float(scalar["edge_complexity_penalty"])
        reference_edge_mass = c_ref_edge / edge_ref
        q_edge_complexity = w4 * reference_edge_mass
        q = (w1 + w2 + w3) * reference_edge_mass + q_edge_complexity
        r = float(scalar["r"])
        if not np.isfinite(q).all() or not np.isfinite(r):
            raise ValueError("TopoFT empty-mesh token costs must be finite")
        if debug_invariants:
            if not np.isclose(float(q_edge_complexity.sum()), edge_penalty, atol=1e-5, rtol=1e-5):
                raise AssertionError("TopoFT complexity-token sum differs from the global penalty")
            if not np.isclose(float(q.sum()), r, atol=1e-5, rtol=1e-5):
                raise AssertionError("TopoFT token-cost sum differs from the global cost")
        return {
            "q": q, "r": r,
            "q_edge_complexity": q_edge_complexity,
            "edge_complexity_penalty": edge_penalty,
            **scalar,
        }
    edge_deviation_sign = float(scalar["edge_deviation_sign"])
    edge_penalty = float(scalar["edge_complexity_penalty"])
    q_edge_complexity = w4 * edge_deviation_sign * (c_ref_edge - c_edge) / edge_ref
    q = (w1 * np.asarray(generated["c_nme"], dtype=np.float64) / edge_total
         + w2 * np.asarray(generated["c_nmv"], dtype=np.float64) / vertex_total
         + w3 * np.asarray(generated["c_bnd"], dtype=np.float64) / edge_total
         + q_edge_complexity)
    r = float(scalar["r"])
    if not np.isfinite(q).all() or not np.isfinite(r):
        raise ValueError("TopoFT token costs must be finite")
    if debug_invariants:
        if not np.isclose(float(q_edge_complexity.sum()), edge_penalty, atol=1e-5, rtol=1e-5):
            raise AssertionError("TopoFT complexity-token sum differs from the global penalty")
        if not np.isclose(float(q.sum()), r, atol=1e-5, rtol=1e-5):
            raise AssertionError("TopoFT token-cost sum differs from the global cost")
    return {
        "q": q, "r": r,
        "q_edge_complexity": q_edge_complexity,
        "edge_complexity_penalty": edge_penalty,
        **scalar,
    }
