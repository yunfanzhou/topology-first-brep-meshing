"""Build the gallery's assets: run each example of docs/gallery/*.yaml and write the meshes it
shows for the viewer, <brep-viewer> (docs/viewer).

    python docs/tools/build_gallery.py                 # every example
    python docs/tools/build_gallery.py box home        # some
    python docs/tools/build_gallery.py --posters       # and a poster image of each
    python docs/tools/build_gallery.py --posters-only home
    python docs/tools/build_gallery.py --reuse         # keep the pipeline's outputs of an earlier run
    python docs/tools/build_gallery.py --check         # the lists and the pages agree
    python docs/tools/build_gallery.py --cache-key     # the key CI caches the assets by

An example runs a model through the pipeline (`model`: main.py, then remeshing/remesh.py, with this
Python, in out/gallery/<id>/, which git ignores) or calls a scene (`scene: module:function`, a
function of docs/gallery/<module>.py, with the repository root as the working directory and on
sys.path). docs/developer/viewer.md describes the lists and the scenes' views.

Writes docs/gallery/assets/<id>/ (not committed; CI builds it): a <view>.brv.gz per view,
viewer.json (what <brep-viewer example="<id>"> shows), report.json (the runs' times and the
views' sizes) and, with --posters, poster.png, a still of the example in the viewer taken with
Playwright in headless Chromium (`pip install playwright && playwright install chromium`, or set
BREP_GALLERY_BROWSER=chrome to use an installed Chrome).

The views of a model:

    cad       the triangles the ABS HDF5 file holds for each face (parts/<part>/mesh/<face>), the
              B-rep edges sampled from their 3D curves, and the B-rep vertices
    forward   the forward stage's fused.pkl, with its chains and corners
    remeshed  the remeshing stage's remeshed.vtu, with remeshed_edges.vtu

The B-rep faces are colored with PALETTE_SIZE colors, by a greedy coloring of their adjacency
(the B-rep's for a model, the meshes' for a scene), so that faces that share an edge differ; the
colors are the same in every view of an example.

The .brv format: "BRV1", a little-endian uint32 header length, a JSON header, zero padding to a
multiple of 4 bytes, then the arrays the header lists (offset from the end of the padding, type,
count), all gzipped:

    positions   uint16, 3 per vertex, quantized over the header's bbox
    triangles   uint16 or uint32, 3 per triangle
    face        uint16 or uint32, per triangle: its B-rep face
    face_color  uint8, per B-rep face id (0 to the largest): its color, 0 to PALETTE_SIZE - 1, 255
                for none
    angle       uint16, per triangle: its smallest angle in hundredths of a degree
    lines       uint16 or uint32, 2 per segment: the B-rep edges
    line_id     int32, per segment: its B-rep edge, -1 for none
    points      uint16 or uint32, per point: a vertex drawn as a point, the B-rep vertices
    point_id    int32, per point: its B-rep vertex, -1 for none

Every array but positions is optional. The header also holds the view's label, dim (2 for a view
in a plane, from a scene's 2-column V; 3 otherwise), bbox and counts.
"""

import argparse
import functools
import gzip
import hashlib
import importlib
import inspect
import json
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
GALLERY = DOCS / "gallery"
ASSETS = GALLERY / "assets"
WORK = ROOT / "out" / "gallery"

MODEL_VIEWS = ("cad", "forward", "remeshed")
DEFAULT_LABELS = {"cad": "CAD", "forward": "Forward", "remeshed": "Remeshed"}
COLORS = ("face", "angle", "plain")
# The face palette's size: the viewer has as many colors (docs/viewer/src/brep-viewer.js, FACES).
PALETTE_SIZE = 8
MAX_CELLS = 300000
# The CAD view's B-rep edges: sampled until the polyline is this close to the curve, relative to
# the bounding box diagonal.
EDGE_TOLERANCE = 5e-4
# The keys of an example, and of a scene's view (docs/developer/viewer.md).
EXAMPLE_KEYS = {"id", "title", "group", "tutorial", "description", "model", "part", "error_rel", "len_rel",
                "scene", "views", "labels", "color", "camera", "zoom", "max_cells"}
VIEW_KEYS = {"label", "name", "V", "F", "face", "lines", "line_id", "points", "point_id"}


# ---------------------------------------------------------------------------------------------
# The lists


def list_files():
    return sorted(GALLERY.glob("*.yaml"))


def load_examples():
    """Every example of docs/gallery/*.yaml, with the list it is in (`_list`)."""
    examples = []
    for path in list_files():
        data = yaml.safe_load(path.read_text()) or {}
        for e in data.get("examples") or []:
            examples.append(dict(e, _list=path.name))
    return examples


def views_of(example):
    """A model example's views, in order on screen."""
    views = example.get("views", ["cad", "remeshed"])
    return [views] if isinstance(views, str) else list(views)


def labels_of(example, names):
    labels = example.get("labels")
    labels = labels.split("|") if isinstance(labels, str) else list(labels or [])
    return [labels[i] if i < len(labels) else DEFAULT_LABELS.get(n, n) for i, n in enumerate(names)]


# ---------------------------------------------------------------------------------------------
# Geometry


def smallest_angles(V, F):
    """Each triangle's smallest angle, in degrees (0 for a degenerate one)."""
    if len(F) == 0:
        return np.zeros(0)
    P = V[F]
    angles = []
    for k in range(3):
        u = P[:, (k + 1) % 3] - P[:, k]
        v = P[:, (k + 2) % 3] - P[:, k]
        nu, nv = np.linalg.norm(u, axis=1), np.linalg.norm(v, axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            c = np.einsum("ij,ij->i", u, v) / (nu * nv)
        a = np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))
        angles.append(np.where((nu > 0) & (nv > 0), a, 0.0))
    return np.min(angles, axis=0)


def color_faces(faces, edge_adjacent, vertex_adjacent=None):
    """A color, 0 to PALETTE_SIZE - 1, for each face: faces that share an edge get different ones
    when the palette allows, faces that share only a vertex preferably too, and the colors are
    used about evenly. Greedy, in DSatur order (the face whose edge neighbours have the most
    distinct colors first)."""
    vertex_adjacent = vertex_adjacent or {}
    faces = sorted(set(faces))
    color, usage = {}, [0] * PALETTE_SIZE
    uncolored = set(faces)
    while uncolored:
        def saturation(f):
            return (len({color[g] for g in edge_adjacent.get(f, ()) if g in color}),
                    len(edge_adjacent.get(f, ())), -f)
        f = max(uncolored, key=saturation)
        # A neighbour across an edge costs more than every neighbour at a vertex, and those more
        # than the usage, which breaks ties.
        cost = [usage[c] / (len(faces) + 1) for c in range(PALETTE_SIZE)]
        for g in edge_adjacent.get(f, ()):
            if g in color:
                cost[color[g]] += len(faces) + 1
        for g in vertex_adjacent.get(f, ()):
            if g in color:
                cost[color[g]] += 1
        c = int(np.argmin(cost))
        color[f] = c
        usage[c] += 1
        uncolored.remove(f)
    return color


def mesh_adjacency(F, face):
    """The faces that share a mesh edge, and those that share a mesh vertex, in a view."""
    edge_adjacent, vertex_adjacent = defaultdict(set), defaultdict(set)
    if F is None or face is None or len(F) == 0:
        return edge_adjacent, vertex_adjacent
    E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    n = int(F.max()) + 1
    for keys, ids, target in ((E[:, 0] * n + E[:, 1], np.tile(face, 3), edge_adjacent),
                              (F.ravel(), np.repeat(face, 3), vertex_adjacent)):
        # (mesh edge or vertex, face) once each, then the edges and vertices of several faces
        pairs = np.unique(np.column_stack([keys, ids]), axis=0)
        shared, counts = np.unique(pairs[:, 0], return_counts=True)
        pairs = pairs[np.isin(pairs[:, 0], shared[counts > 1])]
        for group in np.split(pairs[:, 1], np.flatnonzero(np.diff(pairs[:, 0])) + 1):
            group = set(group.tolist())
            for a in group:
                target[a] |= group - {a}
    return edge_adjacent, vertex_adjacent


def chain_segments(chains):
    """Segments (vertex pairs) and their B-rep edge ids from edge id -> chain of vertices."""
    lines, ids = [], []
    for eid, chain in sorted(chains.items()):
        chain = [int(v) for v in chain]
        for a, b in zip(chain[:-1], chain[1:]):
            lines.append((a, b))
            ids.append(int(eid))
    return np.array(lines, dtype=np.int64).reshape(-1, 2), np.array(ids, dtype=np.int64)


# ---------------------------------------------------------------------------------------------
# The views of a model


@functools.lru_cache(maxsize=4)
def brep_part(model, part):
    """The part's B-rep (abs-hdf5's 0.2 API, as the pipeline reads it)."""
    from abs import read_parts

    return read_parts(str(model))[part]


def brep_adjacency(brep):
    """The B-rep faces that share an edge, and those that share a vertex."""
    edge_faces, vertex_faces = defaultdict(set), defaultdict(set)
    for face in brep.Solid.faces:
        for loop in face.loops:
            for he in loop.halfedges:
                edge_faces[he.edge.id].add(face.id)
                vertex_faces[he.edge.start_vertex].add(face.id)
                vertex_faces[he.edge.end_vertex].add(face.id)
    edge_adjacent, vertex_adjacent = defaultdict(set), defaultdict(set)
    for groups, target in ((edge_faces, edge_adjacent), (vertex_faces, vertex_adjacent)):
        for fs in groups.values():
            for a in fs:
                target[a] |= fs - {a}
    return [f.id for f in brep.Solid.faces], edge_adjacent, vertex_adjacent


def sample_curve(curve, t0, t1, tolerance):
    """Points along a curve from t0 to t1, until each segment's midpoint is within the tolerance
    of the curve's."""
    def at(t):
        return np.asarray(curve.sample(np.asarray(t, dtype=np.float64).reshape(-1, 1)), dtype=np.float64).reshape(-1, 3)

    t = np.linspace(t0, t1, 2 if type(curve).__name__ == "Line" else 9)
    P = at(t)
    for _ in range(8):
        mid = 0.5 * (t[:-1] + t[1:])
        M = at(mid)
        far = np.linalg.norm(M - 0.5 * (P[:-1] + P[1:]), axis=1) > tolerance
        if not far.any() or len(t) > 1024:
            break
        t = np.sort(np.concatenate([t, mid[far]]))
        P = at(t)
    return P


def cad_view(model, part):
    """The ABS HDF5 file's own triangles for each face, its B-rep edges sampled from their 3D curves
    (snapped to their vertices) and its B-rep vertices.

    A face's triangles are moved by its surface's transform: in an assembly, the file holds the
    meshes in the frame of the instanced part, and the surfaces and curves, which the pipeline
    meshes, in the assembly's (the transform is the identity elsewhere)."""
    import h5py

    with h5py.File(model, "r") as f:
        group = list(f["parts"].values())[part]
        faces_by_id = {int(k): v for k, v in group["topology"]["faces"].items()}
        surfaces = {int(k): v for k, v in group["geometry"]["surfaces"].items()}
        Vs, Fs, faces, offset = [], [], [], 0
        for key in sorted(group["mesh"].keys(), key=int):
            V = np.asarray(group["mesh"][key]["points"], dtype=np.float64).reshape(-1, 3)
            F = np.asarray(group["mesh"][key]["triangle"], dtype=np.int64).reshape(-1, 3)
            surface = surfaces[int(faces_by_id[int(key)]["surface"][()])]
            if "transform" in surface:
                T = np.asarray(surface["transform"], dtype=np.float64)
                V = V @ T[:3, :3].T + T[:3, 3]
            Vs.append(V)
            Fs.append(F + offset)
            faces.append(np.full(len(F), int(key)))
            offset += len(V)
        corners = np.asarray(group["geometry"]["vertices"], dtype=np.float64).reshape(-1, 3)
    V = np.vstack(Vs) if Vs else np.zeros((0, 3))
    F = np.vstack(Fs) if Fs else np.zeros((0, 3), dtype=np.int64)
    face = np.concatenate(faces) if faces else np.zeros(0, dtype=np.int64)

    brep = brep_part(model, part)
    lo = np.vstack([V, corners]).min(axis=0)
    hi = np.vstack([V, corners]).max(axis=0)
    tolerance = EDGE_TOLERANCE * float(np.linalg.norm(hi - lo))
    points, lines, line_id, used = [], [], [], set()
    n = len(V)
    for edge in brep.Solid.edges:
        used.update((edge.start_vertex, edge.end_vertex))
        curve = edge.curve3d
        if type(curve).__name__ == "Other":  # no geometry: a degenerate edge, its vertex alone
            continue
        t0, t1 = (float(x) for x in np.asarray(curve.interval).ravel()[:2])
        P = sample_curve(curve, t0, t1, tolerance)
        start, end = corners[edge.start_vertex], corners[edge.end_vertex]
        if np.linalg.norm(P[0] - start) > np.linalg.norm(P[0] - end):  # the curve runs the other way
            P = P[::-1]
        P[0], P[-1] = start, end
        if len(P) < 2 or np.ptp(P, axis=0).max() <= 0:
            continue
        points.append(P)
        k = np.arange(n, n + len(P) - 1)
        lines.append(np.column_stack([k, k + 1]))
        line_id.append(np.full(len(P) - 1, int(edge.id)))
        n += len(P)
    ids = np.array(sorted(used), dtype=np.int64)
    V = np.vstack([V, *points, corners[ids]])
    return dict(V=V, F=F, face=face,
                lines=np.vstack(lines) if lines else None,
                line_id=np.concatenate(line_id) if line_id else None,
                points=np.arange(n, n + len(ids)), point_id=ids)


def forward_view(work):
    """fused.pkl: its triangles, their B-rep faces, the chains and the corners."""
    import pickle

    with open(work / "fused.pkl", "rb") as f:
        V, F, patch_to_fids, chains, corners = pickle.load(f)[:5]
    V, F = np.asarray(V, dtype=np.float64), np.asarray(F, dtype=np.int64)
    face = np.full(len(F), -1, dtype=np.int64)
    for p, fids in patch_to_fids.items():
        face[np.asarray(list(fids), dtype=np.int64)] = int(p)
    lines, line_id = chain_segments(chains)
    corners = sorted((int(c), int(v)) for c, v in corners.items())
    return dict(V=V, F=F, face=face, lines=lines, line_id=line_id,
                points=np.array([v for _, v in corners], dtype=np.int64),
                point_id=np.array([c for c, _ in corners], dtype=np.int64))


def remeshed_view(work):
    """remeshed.vtu and remeshed_edges.vtu."""
    import meshio

    tri = meshio.read(work / "remeshed.vtu")
    V = np.asarray(tri.points, dtype=np.float64)
    F = np.asarray(tri.cells_dict["triangle"], dtype=np.int64)
    face = np.asarray(tri.cell_data_dict["patch_id"]["triangle"]).ravel().astype(np.int64)
    corner = np.asarray(tri.point_data["vertex_id"]).ravel().astype(np.int64)
    edges = meshio.read(work / "remeshed_edges.vtu")
    blocks = [c.data for c in edges.cells if c.type == "line"]
    lines = np.vstack(blocks).astype(np.int64) if blocks else np.zeros((0, 2), dtype=np.int64)
    line_id = (np.concatenate([np.asarray(a).ravel() for a in edges.cell_data_dict["edge_id"].values()])
               .astype(np.int64) if blocks else np.zeros(0, dtype=np.int64))
    points = np.flatnonzero(corner >= 0)
    return dict(V=V, F=F, face=face, lines=lines, line_id=line_id, points=points, point_id=corner[points])


def run(command, log):
    """Run a command of the pipeline at the repository root; its time in seconds."""
    start = time.time()
    with open(log, "w") as f:
        result = subprocess.run(command, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    if result.returncode:
        tail = "".join(open(log).readlines()[-20:])
        raise SystemExit(f"{' '.join(command)} failed ({result.returncode}), see {log}:\n{tail}")
    return round(time.time() - start, 1)


def run_model(example, reuse):
    """Run the pipeline as far as the views need; the views, the face coloring and the times."""
    eid, names = example["id"], views_of(example)
    model = ROOT / example["model"]
    part = int(example.get("part", 0))
    work = WORK / eid
    work.mkdir(parents=True, exist_ok=True)
    rel = lambda p: os.path.relpath(p, ROOT)
    forward = [sys.executable, "main.py", rel(model), rel(work), "--part", str(part)]
    if "error_rel" in example:
        forward += ["--error_rel", str(example["error_rel"])]
    remesh = [sys.executable, os.path.join("remeshing", "remesh.py"), rel(work)]
    if "len_rel" in example:
        remesh += ["--len_rel", str(example["len_rel"])]
    commands = []
    if "forward" in names or "remeshed" in names:
        commands.append(("forward", forward, work / "fused.pkl"))
    if "remeshed" in names:
        commands.append(("remeshed", remesh, work / "remeshed.vtu"))
    done = work / "commands.json"
    previous = json.loads(done.read_text()) if reuse and done.is_file() else {}
    times, ran = {}, False
    for stage, command, output in commands:
        key = " ".join(command[1:])
        # A stage after one that ran, runs.
        if reuse and not ran and previous.get(stage, {}).get("command") == key and output.is_file():
            times[stage] = previous[stage]["seconds"]
            continue
        ran = True
        print(f"{eid}: {' '.join(['python'] + command[1:])}", flush=True)
        times[stage] = run(command, work / f"{stage}.log")
        previous[stage] = {"command": key, "seconds": times[stage]}
        done.write_text(json.dumps(previous, indent=2) + "\n")
    load = {"cad": lambda: cad_view(model, part), "forward": lambda: forward_view(work),
            "remeshed": lambda: remeshed_view(work)}
    views = []
    for name, label in zip(names, labels_of(example, names)):
        views.append(dict(load[name](), name=name, label=label))
    brep = brep_part(model, part)
    faces, edge_adjacent, vertex_adjacent = brep_adjacency(brep)
    counts = {"faces": len(brep.Solid.faces), "edges": len(brep.Solid.edges),
              "vertices": len({v for e in brep.Solid.edges for v in (e.start_vertex, e.end_vertex)})}
    return views, color_faces(faces, edge_adjacent, vertex_adjacent), times, counts


# ---------------------------------------------------------------------------------------------
# The views of a scene


def scene_function(spec):
    module, _, function = spec.partition(":")
    for path in (str(ROOT), str(GALLERY)):
        if path not in sys.path:
            sys.path.insert(0, path)
    # No __pycache__ in docs/gallery/, which MkDocs would copy into the site.
    sys.dont_write_bytecode = True
    return getattr(importlib.import_module(module), function)


def run_scene(example):
    """Call the scene, at the repository root; its views, checked, and the face coloring."""
    function = scene_function(example["scene"])
    kwargs = {}
    if "work_dir" in inspect.signature(function).parameters:
        kwargs["work_dir"] = WORK / example["id"]
        kwargs["work_dir"].mkdir(parents=True, exist_ok=True)
    cwd = os.getcwd()
    os.chdir(ROOT)
    start = time.time()
    try:
        shown = function(**kwargs)
    finally:
        os.chdir(cwd)
    seconds = round(time.time() - start, 1)
    if isinstance(shown, dict):
        shown = [shown]
    labels = example.get("labels")
    labels = labels.split("|") if isinstance(labels, str) else list(labels or [])
    views = []
    edge_adjacent, vertex_adjacent, faces = defaultdict(set), defaultdict(set), set()
    for i, view in enumerate(shown):
        unknown = set(view) - VIEW_KEYS
        if unknown:
            raise SystemExit(f"{example['id']}: view {i} has unknown keys {sorted(unknown)}")
        v = {k: (None if view.get(k) is None else np.asarray(view[k]))
             for k in ("V", "F", "face", "lines", "line_id", "points", "point_id")}
        v["V"] = v["V"].astype(np.float64)
        if v["V"].ndim != 2 or v["V"].shape[1] not in (2, 3):
            raise SystemExit(f"{example['id']}: view {i}: V is {v['V'].shape}, not (n, 2) or (n, 3)")
        label = labels[i] if i < len(labels) else view.get("label", "")
        name = view.get("name") or re.sub(r"[^a-z0-9]+", "-", str(label).lower()).strip("-") or f"view{i}"
        v.update(name=name, label=label)
        views.append(v)
        if v["face"] is not None and v["F"] is not None:
            faces |= set(v["face"].astype(np.int64).tolist())
            e, n = mesh_adjacency(v["F"].astype(np.int64), v["face"].astype(np.int64))
            for target, source in ((edge_adjacent, e), (vertex_adjacent, n)):
                for f, gs in source.items():
                    target[f] |= gs
    return views, color_faces(faces, edge_adjacent, vertex_adjacent), {"scene": seconds}, None


# ---------------------------------------------------------------------------------------------
# Writing


def index_type(n):
    return np.uint16 if n <= 65535 else np.uint32


def write_brv(path, view, colors, title):
    """A view as a .brv.gz file; its counts and size."""
    V = np.asarray(view["V"], dtype=np.float64)
    dim = V.shape[1]
    if dim == 2:
        V = np.column_stack([V, np.zeros(len(V))])
    lo, hi = V.min(axis=0), V.max(axis=0)
    extent = np.where(hi > lo, hi - lo, 1.0)
    index = index_type(len(V))
    arrays = {"positions": np.round((V - lo) / extent * 65535).astype(np.uint16).ravel()}
    header = {"title": title, "label": view["label"], "name": view["name"], "dim": dim,
              "bbox": [lo.tolist(), hi.tolist()], "vertices": len(V)}
    stats = {}
    F = view.get("F")
    if F is not None and len(F):
        F = np.asarray(F, dtype=np.int64).reshape(-1, 3)
        arrays["triangles"] = F.astype(index).ravel()
        angles = smallest_angles(V, F)
        arrays["angle"] = np.round(angles * 100).astype(np.uint16)
        header["triangles"] = stats["triangles"] = len(F)
        stats["smallest_angle"] = {"min": round(float(angles.min()), 2), "mean": round(float(angles.mean()), 2),
                                   "under_10": int((angles < 10).sum())}
        face = view.get("face")
        if face is not None:
            face = np.asarray(face, dtype=np.int64).ravel()
            if len(face) != len(F):
                raise SystemExit(f"{path}: {len(face)} face ids for {len(F)} triangles")
            valid = face[face >= 0]
            top = int(valid.max()) if len(valid) else 0
            arrays["face"] = np.where(face >= 0, face, top + 1).astype(np.uint16 if top + 1 < 65535 else np.uint32)
            table = np.full(top + 2, 255, dtype=np.uint8)
            for f, c in colors.items():
                if 0 <= f <= top:
                    table[f] = c
            arrays["face_color"] = table
            header["faces"] = stats["faces"] = len(np.unique(valid))
    lines = view.get("lines")
    if lines is not None and len(lines):
        lines = np.asarray(lines, dtype=np.int64).reshape(-1, 2)
        arrays["lines"] = lines.astype(index).ravel()
        header["segments"] = stats["segments"] = len(lines)
        if view.get("line_id") is not None:
            arrays["line_id"] = np.asarray(view["line_id"], dtype=np.int32).ravel()
            stats["edges"] = len(np.unique(arrays["line_id"][arrays["line_id"] >= 0]))
    points = view.get("points")
    if points is not None and len(points):
        arrays["points"] = np.asarray(points, dtype=np.int64).astype(index).ravel()
        if view.get("point_id") is not None:
            arrays["point_id"] = np.asarray(view["point_id"], dtype=np.int32).ravel()
        stats["vertices"] = len(arrays["points"])
    if "triangles" not in arrays and "lines" not in arrays:
        raise SystemExit(f"{path}: nothing to show")

    blobs, offset, header["arrays"] = [], 0, {}
    for name, a in arrays.items():
        a = np.ascontiguousarray(a)
        header["arrays"][name] = {"type": a.dtype.name, "offset": offset, "count": int(a.size)}
        blob = a.astype(a.dtype.newbyteorder("<")).tobytes()
        blob += b"\0" * (-len(blob) % 4)
        blobs.append(blob)
        offset += len(blob)
    head = json.dumps(header, separators=(",", ":")).encode()
    data = b"BRV1" + len(head).to_bytes(4, "little") + head
    data += b"\0" * (-len(data) % 4) + b"".join(blobs)
    path.parent.mkdir(parents=True, exist_ok=True)
    # mtime 0: the same mesh gives the same file.
    with open(path, "wb") as f:
        f.write(gzip.compress(data, compresslevel=9, mtime=0))
    stats["bytes"] = path.stat().st_size
    return stats


def build(example, reuse=False):
    eid = example["id"]
    start = time.time()
    if "model" in example:
        views, colors, times, counts = run_model(example, reuse)
    else:
        views, colors, times, counts = run_scene(example)
    out = ASSETS / eid
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.brv.gz"):
        old.unlink()
    manifest = {"id": eid, "title": example["title"], "color": example.get("color", "face"), "views": []}
    for key in ("camera", "zoom"):
        if key in example:
            manifest[key] = example[key]
    if counts:
        manifest["brep"] = counts
    report = {"times": times, "brep": counts, "views": {}}
    budget = int(example.get("max_cells", MAX_CELLS))
    for view in views:
        file = f"{view['name']}.brv.gz"
        stats = write_brv(out / file, view, colors, f"{example['title']}: {view['label']}")
        if stats.get("triangles", 0) > budget:
            raise SystemExit(f"{eid}/{view['name']}: {stats['triangles']} triangles, over max_cells {budget}")
        dim = 2 if np.asarray(view["V"]).shape[1] == 2 else 3
        manifest["views"].append({"name": view["name"], "label": view["label"], "file": file, "dim": dim})
        report["views"][view["name"]] = stats
        print(f"{eid}/{view['name']}: {stats.get('triangles', 0)} triangles, {stats['bytes'] / 1024:.0f} KiB", flush=True)
    report["seconds"] = round(time.time() - start, 1)
    (out / "viewer.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


def posters(examples):
    """A still of each example in the viewer, without its controls and on a transparent
    background, shown while the viewer loads."""
    import http.server
    import threading

    from playwright.sync_api import sync_playwright

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    handler = functools.partial(Quiet, directory=str(DOCS))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}/gallery/"
    try:
        with sync_playwright() as p:
            channel = os.environ.get("BREP_GALLERY_BROWSER") or None
            browser = p.chromium.launch(channel=channel, args=["--use-angle=swiftshader",
                                                               "--enable-unsafe-swiftshader"])
            page = browser.new_page(viewport={"width": 1000, "height": 700})
            for example in examples:
                html = ('<script type="module" src="../assets/viewer/brep-viewer.min.js"></script>'
                        f'<brep-viewer capture style="width: 960px; height: 600px" example="{example["id"]}">'
                        "</brep-viewer>")
                page.goto(base)
                page.set_content(html)
                page.wait_for_function("document.querySelector('brep-viewer')?.hasAttribute('rendered')",
                                       timeout=120000)
                page.wait_for_timeout(300)
                out = ASSETS / example["id"] / "poster.png"
                page.locator("brep-viewer").screenshot(path=str(out), omit_background=True)
                print(f"{example['id']}: {out.relative_to(ROOT)}", flush=True)
            browser.close()
    finally:
        server.shutdown()


# ---------------------------------------------------------------------------------------------
# Checks and the cache key


def check(examples):
    """The lists are well formed, and every example a page shows is in one of them."""
    errors, ids = [], {}
    for e in examples:
        where = f"docs/gallery/{e['_list']}: {e.get('id', '?')}"
        if "id" not in e or "title" not in e:
            errors.append(f"{where}: an example needs an id and a title")
            continue
        if e["id"] in ids:
            errors.append(f"{where}: the id is also in {ids[e['id']]}")
        ids[e["id"]] = e["_list"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", str(e["id"])):
            errors.append(f"{where}: an id is letters, digits, - and _")
        unknown = set(e) - EXAMPLE_KEYS - {"_list"}
        if unknown:
            errors.append(f"{where}: unknown keys {sorted(unknown)}")
        if ("model" in e) == ("scene" in e):
            errors.append(f"{where}: an example has a model or a scene, not both or neither")
        if "model" in e:
            if not (ROOT / e["model"]).is_file():
                errors.append(f"{where}: {e['model']} does not exist")
            bad = [v for v in views_of(e) if v not in MODEL_VIEWS]
            if bad or not views_of(e) or len(views_of(e)) > 3:
                errors.append(f"{where}: views are one to three of {', '.join(MODEL_VIEWS)}, not {views_of(e)}")
        if "scene" in e:
            module, _, function = str(e["scene"]).partition(":")
            source = GALLERY / f"{module}.py"
            if not function:
                errors.append(f"{where}: a scene is module:function")
            elif not source.is_file():
                errors.append(f"{where}: docs/gallery/{module}.py does not exist")
            elif not re.search(rf"^def {re.escape(function)}\(", source.read_text(), re.M):
                errors.append(f"{where}: docs/gallery/{module}.py has no function {function}")
        if e.get("color", "face") not in COLORS:
            errors.append(f"{where}: color is one of {', '.join(COLORS)}")
        if "tutorial" in e and not (DOCS / str(e["tutorial"]).split("#")[0]).is_file():
            errors.append(f"{where}: docs/{e['tutorial']} does not exist")
    for page in sorted(DOCS.rglob("*.md")):
        if ASSETS in page.parents:
            continue
        for used in re.findall(r'<brep-viewer\b[^>]*\bexample="([^"]+)"', page.read_text()):
            if used.startswith("<") and used.endswith(">"):  # a placeholder: example="<id>"
                continue
            if used not in ids:
                errors.append(f"{page.relative_to(ROOT)}: example {used} is not in docs/gallery/*.yaml")
    return errors


def git_files(*paths):
    out = subprocess.run(["git", "ls-files", "-z", "--", *paths], cwd=ROOT, capture_output=True, check=True).stdout
    return sorted(p for p in out.decode().split("\0") if p)


def cache_key(examples):
    """What the assets depend on: the lists, the scenes, this script, the viewer (the posters are
    taken in it), the pipeline's code and the models the lists and the scenes name."""
    files = [p.relative_to(ROOT).as_posix() for p in list_files() + sorted(GALLERY.glob("*.py"))]
    files += ["docs/tools/build_gallery.py"]
    files += git_files("docs/viewer/src", "docs/viewer/package.json", "docs/viewer/package-lock.json",
                       "docs/assets/viewer")
    files += [p for p in git_files("*.py", "requirements.txt", "third_party")
              if not p.startswith(("docs/", "tests/"))]
    models = {e["model"] for e in examples if "model" in e}
    for scene in GALLERY.glob("*.py"):
        models |= set(re.findall(r"data/[A-Za-z0-9_./-]+?\.hdf5", scene.read_text()))
    files += sorted(m for m in models if (ROOT / m).is_file())
    h = hashlib.sha256()
    for f in dict.fromkeys(files):
        path = ROOT / f
        if path.is_file():
            h.update(f.encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()[:20]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("ids", nargs="*", help="examples to build (default: all)")
    p.add_argument("--cache-key", action="store_true", help="print the cache key and exit")
    p.add_argument("--check", action="store_true", help="check the lists and the pages, and exit")
    p.add_argument("--posters", action="store_true", help="also take a poster of each example")
    p.add_argument("--posters-only", action="store_true", help="only take the posters")
    p.add_argument("--reuse", action="store_true",
                   help="keep the pipeline's outputs in out/gallery/<id> when their command has not changed")
    args = p.parse_args()
    examples = load_examples()
    if args.cache_key:
        print(cache_key(examples))
        return 0
    if args.check:
        errors = check(examples)
        for e in errors:
            print(e, file=sys.stderr)
        print(f"{len(examples)} examples, {len(errors)} problems")
        return 1 if errors else 0
    unknown = set(args.ids) - {e.get("id") for e in examples}
    if unknown:
        p.error(f"no example {', '.join(sorted(unknown))} in docs/gallery/*.yaml")
    examples = [e for e in examples if not args.ids or e["id"] in args.ids]
    if not args.posters_only:
        for example in examples:
            build(example, reuse=args.reuse)
    if args.posters or args.posters_only:
        posters(examples)
    return 0


if __name__ == "__main__":
    sys.exit(main())
