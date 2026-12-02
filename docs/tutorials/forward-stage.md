# The forward stage

`main.py` turns a B-rep model into one triangle mesh whose topology is the model's: each B-rep face a
patch of triangles, each B-rep edge a chain of mesh edges, each B-rep vertex a mesh vertex. It works face
by face: it meshes each face in its parameter domain, traces the face's boundary edges into that mesh and
cuts the face out, then makes the faces agree along the edges they share and fuses them. This page
follows those steps in the code, shows how to run one face alone, and what the stage records. Read it
when a face fails, when a run is slow, or to know what `fused.pkl` holds.

## A run

`data/simple/Cylinder_Hole.hdf5` is a cylinder with a hole through it: 4 faces (the outer and the inner
cylinder, the top and the bottom ring), 6 edges and 4 vertices.

```bash
--8<-- "docs/examples/shell/forward_stage.sh:run"
```

It takes 1.3 seconds and prints `Data saved at: out/Cylinder_Hole_all/fused.pkl`: 2,020 vertices and
4,040 triangles.

<div>
<brep-viewer example="forward_steps"></brep-viewer>
</div>

On the left, the four faces as the local step leaves them, each a mesh of its own, moved apart, with the
chains it traced along its edges; on the right, the fused mesh, where the faces share their chains'
vertices.

## The steps

### The edges, as polylines

First the B-rep edges are sampled, once for the whole model (`create_feature_edge_geometry_data` in
`initial_meshing.py`): each edge's 3D curve starts as 2 to 4 segments, and a segment whose mean distance
from the curve is over the target error is split at its farthest point, until none is. Then the
polyline's ends are moved onto the B-rep vertices, the displacement spread along the polyline. An edge of
zero length (at a cone's apex, say) has no polyline: it is only its vertex.

The target error is [`--error_rel`](../reference/main.md#error_rel) times the bounding box diagonal.
Every face uses the same polyline for an edge, which is what lets the two faces along an edge agree later.
On Cylinder_Hole at the default `--error_rel` (0.001), the outer circles have 61 points.

### A face in its parameter domain

Each face is meshed on its own (`run_initial_meshing_for_face`). The mesh starts as an 8 x 8 grid over
the rectangle of the face's parameters (the surface's trim domain, one period at most on a periodic
surface), and Mmg remeshes it with an
anisotropic metric from the surface's first fundamental form, so that its triangles have about the same
size on the surface. The metric is scaled until the triangles' mean distance from the surface, averaged
over the face, is under the target error; on a curved surface the target is also at most 0.2 times its
smallest radius of curvature. Then the face's edges are inserted: each polyline is traced over the mesh
as a geodesic, brought back to the parameter domain, inserted with a constrained Delaunay triangulation
(Triangle),
and Mmg remeshes once more without moving them.

The mesh is then lifted to the surface. A periodic surface (a cylinder, a torus) has its two seam sides
stitched, and a side of the domain that collapses to a point (a cone's apex, a sphere's pole) becomes a
fan around that point.

<div>
<brep-viewer example="one_face"></brep-viewer>
</div>

Face 1 of `data/simple/revolution.hdf5`, a B-spline plate with two holes: the mesh of its parameter
domain, the unit square, with the face's trimming curves; the same mesh on the surface, with the
polylines of its 12 edges; and the patch the next step cuts out of it. The circles of the holes are
ellipses in the parameter domain, and the triangles that are stretched there have even sides on the
surface.

### Tracing the boundary

The local step (`local_step_one_patch` in `run_one_patch.py`) traces the face's loops into its mesh,
the outer loop first: for each B-rep edge of a loop, it takes a mesh vertex at each point of the edge's
polyline (one close to it, or a new one that splits the triangle or the edge under it), and joins
consecutive ones by the shortest path of mesh edges that crosses no vertex traced before. The traced edges cut the mesh apart; the part that
the loops enclose is the face, and the rest of the rectangle is dropped. Two loops of a face that share
a B-rep vertex are pinched together there.

Then the traced vertices are moved onto the polylines, spread by arc length between the polyline's
points, and the face's other vertices follow with a harmonic displacement (a solve with the uniform
Laplacian, the traced vertices fixed). The result is a patch whose boundary is the face's edges.

A step of a face that fails with a `ValueError` (no path between two points, a non-manifold mesh)
is retried, up to 3 attempts in all: the next attempts skip Mmg and subdivide the first attempt's
parameter-domain mesh, once and then twice, before tracing again. Any other exception ends the run.

### Aligning the shared edges

Each face traced the edge on its own, so the two sides of an edge have different vertices between the
polyline's points. `align_adjacent_patches` (`operations/align.py`) goes through each piece of the edge
between two consecutive polyline points: vertices of the different sides that are within a tenth of the
piece's length of each other (by arc length) move to their mean position, and every other vertex is
inserted into the other sides by splitting the mesh edge it falls on. On Cylinder_Hole, the outer cylinder
traced the top circle as a chain of 86 vertices and the top ring as one of 62; after the alignment both
have 87.

### Fusing

`fuse_meshing` (`fuse.py`) puts the patches into one mesh, the vertices of each chain and each corner
taken once, and writes `fused.pkl`: the vertices and triangles, the triangles of each B-rep face, the
chain of each B-rep edge and the vertex of each B-rep vertex.

## Key settings

### One face: `--patch`

[`--patch`](../reference/main.md#patch) runs the steps of one face, up to the snapping, and nothing
else:

```bash
--8<-- "docs/examples/shell/forward_stage.sh:patch"
```

It prints `Local step of face 1 done; checkpoint in out/Cylinder_Hole/checkpoints/local`, and writes
the patch to `checkpoints/local/patch_1.pkl` and a `result.json` for the one face; no `fused.pkl`, since
alignment and fusion need every face. A face id that is not in the model ends the run with
`ValueError: No face with id 7 in part 0`. To mesh the rest of the model afterwards, keeping that face,
resume:

```bash
--8<-- "docs/examples/shell/forward_stage.sh:resume"
```

### Checkpoints: `--resume`

The stage saves each face's patch as soon as it is done, then the aligned patches, then the fused mesh.
With [`--resume`](../reference/main.md#resume), a run in the same output folder starts from them: it
meshes only the faces without a checkpoint, and skips the alignment and the fusion if their results are
there. Without it, a run starts over (and deletes the old `result.json`), but leaves the old checkpoints
in place to be overwritten.

### The error target: `--error_rel`

[`--error_rel`](../reference/main.md#error_rel) (default 0.001) sets the target error of the polylines
and of the faces' meshes, relative to the bounding box diagonal. It is a mean distance: a triangle's
error is its mean distance from the surface, and the target bounds the average over a face. Flat faces
and straight edges have no error to reduce. [Error and edge length](error-and-edge-length.md) measures
what it changes.

### Processes: `--workers`

[`--workers`](../reference/main.md#workers) is the number of processes that mesh faces at the same time
(default: the CPUs the process may use; 1 runs serially). A part with fewer than 16 faces to mesh runs
serially anyway ([`parallel_min_faces`](../reference/config.md#parallel_min_faces)), since starting the
workers takes about a second. The output does not depend on it.
[Larger models](larger-models.md) measures it.

### Mmg: `--mmg`

[`--mmg`](../reference/main.md#mmg) `memory` (the default) runs Mmg through the mmgpy package, in a
helper process per worker; `binary` runs the `mmg2d_O3` executable on files
([`--mmg2d_path`](../reference/main.md#mmg2d_path) names another build). Both give the same meshes, bit
for bit. A Mmg run longer than an hour is stopped with an error
([`mmg_timeout_seconds`](../reference/config.md#mmg_timeout_seconds)).

### Messages: `--verbose`

[`--verbose 1`](../reference/main.md#verbose) prints every step with the time, face by face: the start
and end of each face's local step, the error of each Mmg iteration, the tracing of each loop, the
alignment of each edge.

## Outputs

The output folder holds `fused.pkl` (see [output files](../reference/outputs.md)), `result.json`, and
`checkpoints/`:

```bash
--8<-- "docs/examples/shell/forward_stage.sh:files"
```

```text
out/Cylinder_Hole_all/checkpoints/edge_geometry.pkl
out/Cylinder_Hole_all/checkpoints/global_alignment.pkl
out/Cylinder_Hole_all/checkpoints/local/patch_0.pkl
out/Cylinder_Hole_all/checkpoints/local/patch_1.pkl
out/Cylinder_Hole_all/checkpoints/local/patch_2.pkl
out/Cylinder_Hole_all/checkpoints/local/patch_3.pkl
out/Cylinder_Hole_all/fused.pkl
out/Cylinder_Hole_all/result.json
```

`edge_geometry.pkl` holds the edges' polylines, `local/patch_<id>.pkl` each face's patch after the
local step, and `global_alignment.pkl` the patches after the alignment
([checkpoints](../reference/outputs.md#checkpoints)). They are pickles of the pipeline's own classes,
for `--resume`; `fused.pkl` is the output to read ([`fused.pkl`](../reference/outputs.md#fused-pkl)).

`result.json` is written as the run goes, so it also shows how far a running or killed run got:

```python
--8<-- "docs/examples/python/forward_result.py:read"
```

```text
status: success
faces: 4
run: 2026-12-02 10:49:07.077614 -> 2026-12-02 10:49:08.249413 (1.172 s)
face 0: success, 0.575 s, 1 attempt(s)
face 1: success, 0.071 s, 1 attempt(s)
face 2: success, 0.071 s, 1 attempt(s)
face 3: success, 0.092 s, 1 attempt(s)
failures: []
warnings: []
peak memory: 133.7 MB
```

[Output files](../reference/outputs.md#result-json) describes each field: on failure, `fail_stage` names
the stage, and a failed face has its `fail_reason` and `fail_detail`.

A face whose mesh reaches 1,000,000 vertices
([`oversized_vertex_threshold`](../reference/config.md#oversized_vertex_threshold)) is saved to
[`oversized_patch_dumps/`](../reference/outputs.md#oversized-patch-dumps) in the output folder, so that a
run that runs out of memory leaves something to look at; the run goes on.

## Recipes and pitfalls

- **A face fails.** `result.json` names it, with the message of its last attempt. Run it alone with
  `--patch <id> --verbose 1` to see where it stops; the failed run's checkpoints of the other faces
  stay, and `--resume` meshes only what is missing.
- **A killed run.** Start it again with `--resume`: the faces done are kept.
- **`--patch` and the old output.** `--patch` writes into the output folder like a full run, and a
  later run without `--resume` deletes its `result.json`. Use a folder of its own to keep a full run's
  log.
- **A collapsed iso-line inside a face.** A face whose surface collapses to a point along a line inside
  its parameter domain (rather than along a side) ends the run with `CollapsedInteriorIsoLineError`; it
  is not retried.
- **Several parts.** `main.py` meshes one part of the file, the first by default; see
  [larger models](larger-models.md#several-parts-part).

## See also

- [Reference: `main.py`](../reference/main.md), [output files](../reference/outputs.md)
- [The remeshing stage](remeshing-stage.md), which takes `fused.pkl` from here
- [Concepts](../concepts/index.md): why the topology comes first
- Zhou et al., [Topology-First B-Rep Meshing](https://cims.nyu.edu/gcl/papers/2026-brep-meshing.pdf),
  ACM Transactions on Graphics (SIGGRAPH Asia), 2026
