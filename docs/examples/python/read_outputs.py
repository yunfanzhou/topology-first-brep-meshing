# tutorials/using-the-outputs.md: reading fused.pkl and the remeshed .vtu files of the Box, mapping triangles to
# B-rep faces, chains to B-rep edges and corners to B-rep vertices, and exporting.
# docs-example: needs shell/first_run.sh
import os
import pickle
from collections import defaultdict

import meshio
import numpy as np

# --8<-- [start:fused]
with open("out/Box/fused.pkl", "rb") as f:
    V, F, patch_to_fids, chains, corners = pickle.load(f)
V = np.asarray(V, dtype=np.float64)  # (n, 3) vertices
F = np.asarray(F, dtype=np.int64)    # (m, 3) triangles

face = np.empty(len(F), dtype=np.int64)  # the B-rep face of each triangle
for face_id, triangles in patch_to_fids.items():
    face[triangles] = face_id

print(f"forward: {len(V)} vertices, {len(F)} triangles, {len(patch_to_fids)} faces, "
      f"{len(chains)} edges, {len(corners)} vertices of the B-rep")
print("triangles of face 0:", np.count_nonzero(face == 0))
print("edge 0:", len(chains[0]), "mesh vertices, from", chains[0][0], "to", chains[0][-1])
print("B-rep vertex 0 is mesh vertex", corners[0], "at", V[corners[0]])
# --8<-- [end:fused]

# --8<-- [start:remeshed]
mesh = meshio.read("out/Box/remeshed.vtu")
edges = meshio.read("out/Box/remeshed_edges.vtu")  # the same vertices, and the chains' segments
V, F = mesh.points, mesh.cells_dict["triangle"]
face = mesh.cell_data_dict["patch_id"]["triangle"].ravel()   # the B-rep face of each triangle
vertex = mesh.point_data["vertex_id"].ravel()                  # the B-rep vertex of each vertex, or -1
segments = edges.cells_dict["line"]
edge = edges.cell_data_dict["edge_id"]["line"].ravel()        # the B-rep edge of each segment

corners = {int(vertex[v]): int(v) for v in np.flatnonzero(vertex >= 0)}


def chain(edge_id):
    """The vertices of a B-rep edge's chain, in order from one of its corners."""
    neighbours = defaultdict(list)
    for a, b in segments[edge == edge_id]:
        neighbours[a].append(b)
        neighbours[b].append(a)
    ends = [v for v, n in neighbours.items() if len(n) == 1]
    start = ends[0] if ends else next(v for v in neighbours if vertex[v] >= 0)  # a closed edge
    path, previous = [start], None
    while True:
        following = [n for n in neighbours[path[-1]] if n != previous]
        if not following or (len(path) > 1 and path[-1] == start):
            return path
        previous = path[-1]
        path.append(following[0])


print(f"remeshed: {len(V)} vertices, {len(F)} triangles")
print("triangles of face 0:", np.count_nonzero(face == 0))
c = chain(0)
print("edge 0:", len(c), "mesh vertices, from B-rep vertex", vertex[c[0]], "to", vertex[c[-1]])
print("B-rep vertex 0 is mesh vertex", corners[0], "at", V[corners[0]])
# --8<-- [end:remeshed]

# --8<-- [start:export]
os.makedirs("out/Box/faces", exist_ok=True)
for face_id in np.unique(face):
    T = F[face == face_id]
    used, T = np.unique(T, return_inverse=True)  # the face's own vertices, renumbered
    meshio.write(f"out/Box/faces/face_{face_id}.obj", meshio.Mesh(V[used], [("triangle", T.reshape(-1, 3))]))

# Gmsh, with the B-rep face of each triangle as its physical group (numbered from 1)
meshio.write("out/Box/remeshed.msh",
             meshio.Mesh(V, [("triangle", F)],
                         cell_data={"gmsh:physical": [face + 1], "gmsh:geometrical": [face + 1]}),
             file_format="gmsh22", binary=False)
print("wrote", len(np.unique(face)), "faces to out/Box/faces and out/Box/remeshed.msh")
# --8<-- [end:export]
