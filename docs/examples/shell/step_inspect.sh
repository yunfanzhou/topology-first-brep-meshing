# Prints what an ABS HDF5 file holds, read with abs-hdf5 (the package the pipeline reads it with),
# as docs/getting-started/step-files.md shows.

# --8<-- [start:inspect]
python - data/step/00004286.hdf5 <<'PY'
import sys
from collections import Counter
from abs import read_parts, read_meshes

def count(names):
    return ", ".join(f"{name} {n}" for name, n in Counter(names).most_common())

parts = read_parts(sys.argv[1])
meshes = read_meshes(sys.argv[1])
print(len(parts), "part(s)")
for i, part in enumerate(parts):
    s = part.Solid
    print(f"part {i}: {len(s.solids)} solid(s), {len(s.shells)} shell(s),",
          f"{len(s.faces)} faces, {len(s.loops)} loops, {len(s.halfedges)} half-edges,",
          f"{len(s.edges)} edges, {len(part.vertices[0])} vertices")
    print("  surfaces:", count(face.surface.shape_name for face in s.faces))
    print("  curves:", count(edge.curve3d.shape_name for edge in s.edges))
    print("  meshes:", sum(len(m["triangle"]) for m in meshes[i]), "triangles")
PY
# --8<-- [end:inspect]
