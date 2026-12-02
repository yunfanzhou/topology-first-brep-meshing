"""Scenes of the tutorials' viewers (docs/gallery/tutorials.yaml): what a model's stages do not show.

Each function returns a list of views, the dicts of docs/developer/viewer.md. The gallery builder puts the
repository root on sys.path, so the pipeline's modules import as they do in main.py.

- one_face: one face of data/simple/revolution.hdf5 meshed in its parameter domain, the same mesh on the
  surface, and the patch the local step cuts out of it (tutorials/forward-stage.md).
- forward_steps: the faces of data/simple/Cylinder_Hole.hdf5 after the local step, each on its own and moved
  apart, and the fused mesh (tutorials/forward-stage.md).
- error_rel_compare, len_rel_compare: data/simple/Cylinder_Hole_Fillet.hdf5 at three values of --error_rel
  (the forward mesh) and of --len_rel (the remeshed mesh) (tutorials/error-and-edge-length.md).

The last three run main.py and remeshing/remesh.py as a reader does, in a temporary folder that the scenes of
one build share.
"""
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
_RUNS = None  # the temporary folder of this process's runs


def _runs():
    global _RUNS
    if _RUNS is None:
        _RUNS = Path(tempfile.mkdtemp(prefix="brep-docs-scenes-"))
    return _RUNS


def _forward(model, error_rel=None):
    """The output folder of main.py on data/simple/<model>.hdf5 (run once per build)."""
    out = _runs() / f"{model}_e{error_rel}"
    if not (out / "fused.pkl").exists():
        cmd = [sys.executable, "main.py", f"data/simple/{model}.hdf5", str(out)]
        if error_rel is not None:
            cmd += ["--error_rel", str(error_rel)]
        subprocess.run(cmd, cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    return out


def _remeshed(model, error_rel=None, len_rel=None):
    """The output folder of remesh.py on the forward stage's output, a copy of it per --len_rel."""
    forward = _forward(model, error_rel)
    out = _runs() / f"{model}_e{error_rel}_l{len_rel}"
    if not (out / "remeshed.vtu").exists():
        out.mkdir(exist_ok=True)
        shutil.copy(forward / "fused.pkl", out / "fused.pkl")
        cmd = [sys.executable, "remeshing/remesh.py", str(out)]
        if len_rel is not None:
            cmd += ["--len_rel", str(len_rel)]
        subprocess.run(cmd, cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    return out


def _chains_as_lines(chains):
    """Lines and their B-rep edge ids from {edge id: chain of vertex ids}; one-vertex chains add nothing."""
    lines, ids = [], []
    for eid, chain in sorted(chains.items()):
        for a, b in zip(chain[:-1], chain[1:]):
            lines.append((int(a), int(b)))
            ids.append(int(eid))
    return np.array(lines, dtype=np.int64).reshape(-1, 2), np.array(ids, dtype=np.int64)


def _corners_as_points(corners):
    ids = sorted(corners)
    return (np.array([int(corners[c]) for c in ids], dtype=np.int64),
            np.array([int(c) for c in ids], dtype=np.int64))


def _fused_view(label, folder):
    """The view of a fused.pkl: its triangles by B-rep face, its chains and its corners."""
    with open(Path(folder) / "fused.pkl", "rb") as f:
        V, F, patch_to_fids, chains, corners = pickle.load(f)[:5]
    F = np.asarray(F, dtype=np.int64)
    face = np.full(len(F), -1, dtype=np.int64)
    for p, fids in patch_to_fids.items():
        face[np.asarray(fids, dtype=np.int64)] = int(p)
    lines, line_id = _chains_as_lines(chains)
    points, point_id = _corners_as_points(corners)
    return dict(label=label, V=np.asarray(V, dtype=np.float64), F=F, face=face,
                lines=lines, line_id=line_id, points=points, point_id=point_id)


def _remeshed_view(label, folder):
    """The view of a remeshed.vtu and its remeshed_edges.vtu."""
    import meshio

    tri = meshio.read(Path(folder) / "remeshed.vtu")
    edges = meshio.read(Path(folder) / "remeshed_edges.vtu")
    vertex_id = np.asarray(tri.point_data["vertex_id"]).ravel()
    points = np.flatnonzero(vertex_id >= 0).astype(np.int64)
    return dict(label=label, V=np.asarray(tri.points, dtype=np.float64),
                F=np.asarray(tri.cells_dict["triangle"], dtype=np.int64),
                face=np.asarray(tri.cell_data_dict["patch_id"]["triangle"], dtype=np.int64).ravel(),
                lines=np.asarray(edges.cells_dict["line"], dtype=np.int64),
                line_id=np.asarray(edges.cell_data_dict["edge_id"]["line"], dtype=np.int64).ravel(),
                points=points, point_id=vertex_id[points].astype(np.int64))


def _count(view):
    return f"{len(view['F']):,} triangles"


def one_face(model="data/simple/revolution.hdf5", face_id=1, error_rel=1e-3):
    """One face through the forward stage's local step, in three views:

    - the mesh of the face's parameter domain, the bounding rectangle of its trimming curves, into which the
      B-rep edges are inserted (the face's trimming curves are drawn over it);
    - the same mesh mapped to the surface, with the polylines of the face's B-rep edges;
    - the patch: the part of it inside the traced boundary, its chains snapped onto the edges.

    The parameter domain is scaled to the size of the face, and every view is centred at the origin, so that
    the views compare under one camera.
    """
    from abs import read_parts

    import main
    from initial_meshing import (build_corner_data_from_abs_part, build_patch_input_data_from_abs_face,
                                 build_singularity_data_from_face, create_feature_edge_geometry_data,
                                 run_initial_meshing_for_face)
    from run_one_patch import local_step_one_patch

    part = read_parts(str(ROOT / model))[0]
    bbox = np.asarray(part._geometry_data.bbox[0], dtype=np.float64)
    diag = float(np.linalg.norm(bbox[1] - bbox[0]))
    corners = build_corner_data_from_abs_part(part)
    polylines, _ = create_feature_edge_geometry_data(part, corners, target_error=error_rel * diag)
    face = next(f for f in part.Solid.faces if f.id == face_id)

    # main.mesh_one_face's first attempt, keeping the parameter-domain mesh. Mmg runs as the executable
    # (main.py --mmg binary): the same meshes, without a helper process in the builder.
    V3, F3, u_seam, v_seam, sing, merged, V_uv, F_uv, _ = run_initial_meshing_for_face(
        face, polylines, target_error=error_rel * diag, mmg2d_path=main.default_mmg2d_path(),
        attempt=0, model_diag=diag)
    V_uv, F_uv = np.asarray(V_uv, dtype=np.float64), np.asarray(F_uv, dtype=np.int64)
    if len(V_uv) != len(V3) or u_seam or v_seam:
        raise RuntimeError(f"face {face_id} of {model}: the parameter-domain mesh is not the surface mesh's")
    patch = build_patch_input_data_from_abs_face(face, polylines, V3, F3, u_seam, v_seam,
                                                 surface_merged_edges=merged)
    V, connectivity, tracing = local_step_one_patch(
        face_id, patch, build_singularity_data_from_face(face, sing), corners,
        summary=main.form_per_patch_summary(), attempt=0, ignore_trace_geometry=True)
    V, F = np.asarray(V, dtype=np.float64), np.asarray(connectivity.F, dtype=np.int64)

    edge_ids = sorted({he.edge.id for loop in face.loops for he in loop.halfedges})
    corner_ids = sorted({c for e in part.Solid.edges if e.id in edge_ids for c in (e.start_vertex, e.end_vertex)})
    corner_xyz = np.array([corners.corner_id_to_position[c] for c in corner_ids], dtype=np.float64)

    # the surface view: the parameter-domain mesh on the surface, then the edges' polylines and the corners
    V3 = np.asarray(V3, dtype=np.float64)
    lines, line_id, extra, n = [], [], [V3], len(V3)
    for eid in edge_ids:
        P = np.asarray(polylines[eid], dtype=np.float64)
        if len(P) < 2:
            continue
        lines += [(n + i, n + i + 1) for i in range(len(P) - 1)]
        line_id += [eid] * (len(P) - 1)
        extra.append(P)
        n += len(P)
    extra.append(corner_xyz)
    surface = dict(label="On the surface", V=np.vstack(extra), F=np.asarray(F3, dtype=np.int64), face=None,
                   lines=np.array(lines, dtype=np.int64), line_id=np.array(line_id, dtype=np.int64),
                   points=np.arange(n, n + len(corner_ids), dtype=np.int64),
                   point_id=np.array(corner_ids, dtype=np.int64))

    # the parameter domain: the trimming curves (each halfedge's 2D curve), and their ends as the corners
    lines, line_id, extra, n = [], [], [V_uv], len(V_uv)
    ends, end_xyz = [], []
    for loop in face.loops:
        for he in loop.halfedges:
            lo, hi = np.asarray(he.curve2d.interval, dtype=np.float64).ravel()[:2]
            P = np.asarray(he.curve2d.sample(np.linspace(lo, hi, 64)[:, None]), dtype=np.float64)
            lines += [(n + i, n + i + 1) for i in range(len(P) - 1)]
            line_id += [he.edge.id] * (len(P) - 1)
            extra.append(P)
            ends += [n, n + len(P) - 1]
            end_xyz += [P[0], P[-1]]
            n += len(P)
    V_dom = np.vstack(extra)
    lifted = np.asarray(face.surface.sample(np.asarray(end_xyz, dtype=np.float64)), dtype=np.float64)
    nearest = np.argmin(np.linalg.norm(lifted[:, None, :] - corner_xyz[None, :, :], axis=2), axis=1)
    domain = dict(label="Parameter domain", V=V_dom, F=F_uv, face=None,
                  lines=np.array(lines, dtype=np.int64), line_id=np.array(line_id, dtype=np.int64),
                  points=np.array(ends, dtype=np.int64), point_id=np.array(corner_ids, dtype=np.int64)[nearest])

    lines, line_id = _chains_as_lines(tracing.feature_id_to_traced_vids)
    points, point_id = _corners_as_points(tracing.corner_id_to_vid)
    traced = dict(label="Traced patch", V=V, F=F, face=None, lines=lines, line_id=line_id,
                  points=points, point_id=point_id)

    # centre the views; the parameter domain at the size of the face, in the plane z = 0
    size = float(np.linalg.norm(V.max(axis=0) - V.min(axis=0)))
    for view in (surface, traced):
        view["V"] = view["V"] - (view["V"].min(axis=0) + view["V"].max(axis=0)) / 2
    uv = domain["V"] - (domain["V"].min(axis=0) + domain["V"].max(axis=0)) / 2
    uv *= size / float(np.linalg.norm(uv.max(axis=0) - uv.min(axis=0)))
    domain["V"] = np.column_stack([uv, np.zeros(len(uv))])
    domain["label"] += f", {_count(domain)}"
    surface["label"] += f", {_count(surface)}"
    traced["label"] += f", {_count(traced)}"
    return [domain, surface, traced]


def forward_steps(model="Cylinder_Hole", gap=0.15):
    """The faces after the local step, each meshed on its own (from main.py's checkpoints) and moved away
    from the model's centre by gap times its bounding box diagonal, with the chains each face traced; and
    the fused mesh, where neighbouring faces share their chains' vertices."""
    out = _forward(model)
    local = sorted((out / "checkpoints" / "local").glob("patch_*.pkl"),
                   key=lambda p: int(p.stem.split("_")[1]))
    patches = []
    for path in local:
        with open(path, "rb") as f:
            data = pickle.load(f)  # needs the pipeline's modules: the checkpoints hold its classes
        patches.append((int(path.stem.split("_")[1]), np.asarray(data["V"], dtype=np.float64),
                        np.asarray(data["connectivity"].F, dtype=np.int64), data["tracing"]))
    allV = np.vstack([V for _, V, _, _ in patches])
    centre = (allV.min(axis=0) + allV.max(axis=0)) / 2
    diag = float(np.linalg.norm(allV.max(axis=0) - allV.min(axis=0)))

    Vs, Fs, face, lines, line_id, points, point_id, n = [], [], [], [], [], [], [], 0
    for pid, V, F, tracing in patches:
        d = V.mean(axis=0) - centre
        if np.linalg.norm(d) > 1e-3 * diag:
            V = V + gap * diag * d / np.linalg.norm(d)
        Vs.append(V)
        Fs.append(F + n)
        face.append(np.full(len(F), pid, dtype=np.int64))
        L, Lid = _chains_as_lines(tracing.feature_id_to_traced_vids)
        lines.append(L + n)
        line_id.append(Lid)
        P, Pid = _corners_as_points(tracing.corner_id_to_vid)
        points.append(P + n)
        point_id.append(Pid)
        n += len(V)
    apart = dict(label=f"Faces meshed apart, {sum(len(F) for F in Fs):,} triangles",
                 V=np.vstack(Vs), F=np.vstack(Fs), face=np.concatenate(face),
                 lines=np.vstack(lines), line_id=np.concatenate(line_id),
                 points=np.concatenate(points), point_id=np.concatenate(point_id))
    fused = _fused_view("Aligned and fused", out)
    fused["label"] += f", {_count(fused)}"
    return [apart, fused]


def error_rel_compare(model="Cylinder_Hole_Fillet", values=(0.01, 0.001, 0.0001)):
    """The forward stage's mesh at three values of --error_rel."""
    views = []
    for e in values:
        view = _fused_view(f"--error_rel {e}", _forward(model, e))
        view["label"] += f", {_count(view)}"
        views.append(view)
    return views


def len_rel_compare(model="Cylinder_Hole_Fillet", values=(0.1, 0.05, 0.02)):
    """The remeshed mesh at three values of --len_rel, from the forward stage's mesh at its default
    --error_rel."""
    views = []
    for length in values:
        view = _remeshed_view(f"--len_rel {length}", _remeshed(model, None, length))
        view["label"] += f", {_count(view)}"
        views.append(view)
    return views
