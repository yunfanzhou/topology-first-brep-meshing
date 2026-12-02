# The remeshing stage

The forward stage's mesh has the B-rep's topology, but its triangles follow the faces' parameter domains
and the traced edges: they are fine near the edges, coarse inside large faces, and many are thin.
`remeshing/remesh.py` remeshes it to a target edge length with wildmeshing-toolkit's isotropic
remeshing, in memory, and keeps what makes it a mesh of the B-rep: every face a patch, every edge a
chain, every vertex a mesh vertex. This page says what the remeshing keeps and how, and what its
settings change and cost.

## A run

`data/simple/Cylinder_Hole_Fillet.hdf5` (7 faces, 12 edges) through the forward stage, then the
remeshing at its defaults:

```bash
--8<-- "docs/examples/shell/remeshing_stage.sh:run"
```

The forward mesh has 7,878 triangles; the remeshing prints wildmeshing-toolkit's log, the three passes
of splits, collapses, swaps and smoothing, and ends with
`remeshed mesh written to .../out/remesh/default/remeshed.vtu: 1332 triangles`.

<div>
<brep-viewer example="remeshing_stage"></brep-viewer>
</div>

The forward stage's mesh and the remeshed one, a color per B-rep face.

## What the remeshing keeps

`remesh.py` reads `fused.pkl` and hands wildmeshing-toolkit three things besides the triangles:

- **The faces**, as a triangle field, `patch_id`, named in `feature_fields`. Every remeshed triangle has
  the `patch_id` of the triangle it comes from, and the boundaries between patches become curves.
- **The chains**, as feature edges with their B-rep edge id (`edge_id`). A feature edge is never swapped;
  a split leaves two edges with its id; a vertex on a chain moves and collapses only along it.
- **The corners**, as fixed vertices with their B-rep vertex id (`vertex_id`): they never move and are
  never collapsed. The ends of a chain, and the vertices where three chains meet or where the edge id
  changes, stay where they are too.

The surface is held by an envelope, half the forward mesh's average edge length thick: no operation
may move the surface farther than that from the forward mesh (sampled, `use_sample_envelope`). A tube of
the same thickness holds the chains. The other settings are fixed in `remesh.py`
([settings](../reference/config.md#the-remeshing-stage)): three iterations, operations that would fold
the surface refused, swaps by quality, and no collapse that leaves an edge longer than 4/3 of the target.

So the remeshed mesh has the forward mesh's faces, edges and vertices with the same ids, and
[`check_topology.py`](checking-and-measuring.md) checks it as it checks `fused.pkl`:

```bash
--8<-- "docs/examples/shell/remeshing_stage.sh:check"
```

```text
forward: topology OK
remeshed: topology OK
```

## Key settings

The reports of the three runs on this page, and the smallest angles of their triangles:

```python
--8<-- "docs/examples/python/remeshing_report.py:report"
```

```text
default: 1332 triangles, target length 6.481, edges 1.972 to 9.439 (average 5.932), smallest angle 16.0, under 30 degrees 5.5%, 0.43 s
average: 9806 triangles, target length 2.149, edges 0.004 to 3.069 (average 2.178), smallest angle 0.0, under 30 degrees 0.5%, 0.98 s
cleanup: 1350 triangles, target length 6.481, edges 1.929 to 9.173 (average 5.880), smallest angle 26.2, under 30 degrees 0.7%, 0.73 s
```

### The target length: `--len_rel`

[`--len_rel`](../reference/remesh.md#len_rel) (default 0.05) is the target edge length, times the
bounding box diagonal of the fused mesh: 6.48 here. Edges between 4/5 and 4/3 of it are left alone, and
the chains, the narrow faces and the envelope keep some edges shorter: here they average 5.93.
[Error and edge length](error-and-edge-length.md#the-remeshings-edge-length-len_rel) measures four
values.

With `--len_rel 0` the remeshing has no target, and takes the forward mesh's average edge length:

```bash
--8<-- "docs/examples/shell/remeshing_stage.sh:average"
```

The forward mesh is fine near the edges and coarse elsewhere, so its average edge is short (2.15 here, a
third of the default target), and the remeshing refines: 9,806 triangles from the forward stage's 7,878.
On the assembly `data/models/20451_557fe5cd` (55,848 forward triangles), it gives 83,686 triangles where
the default gives 4,182, and takes 8.8 seconds instead of 3.6; the larger the model, the longer it takes.

### Repairing thin triangles: `--cleanup_angle`

[`--cleanup_angle A`](../reference/remesh.md#cleanup_angle) repairs, after each iteration, the triangles
whose smallest angle is under A degrees, by a collapse, a swap or a vertex move. It is off by default (0).

```bash
--8<-- "docs/examples/shell/remeshing_stage.sh:cleanup"
```

At 30 degrees, the smallest angle goes from 16.0 to 26.2 degrees, and the triangles under 30 degrees
from 5.5% to 0.7%, for 18 more triangles and 1.7 times the remeshing's time. The repair costs more where
it has more to do (Apple M3 Max):

| Forward mesh | `--cleanup_angle` | triangles | smallest angle | under 30 degrees | remeshing time |
|---|---|---|---|---|---|
| Cylinder_Hole_Fillet, `--error_rel 0.0001` | 0 | 1,596 | 0.0 | 10.2% | 1.04 s |
| | 10 | 1,590 | 10.2 | 10.4% | 1.06 s |
| | 30 | 1,612 | 14.8 | 6.0% | 4.59 s |
| extrusion (`data/simple`), default | 0 | 652 | 2.8 | 37.7% | 0.57 s |
| | 10 | 652 | 3.0 | 35.3% | 2.03 s |
| | 30 | 656 | 3.6 | 33.5% | 9.98 s |
| 20451_557fe5cd (`data/models`), default | 0 | 4,182 | 0.1 | 14.7% | 3.6 s |
| | 10 | 4,198 | 7.5 | 14.8% | 4.2 s |
| | 30 | 4,240 | 8.0 | 7.3% | 17.6 s |

(The times are `time_sec` of the report.) On the first, 12 triangles under 1 degree are left by the
remeshing, next to the chains; `--cleanup_angle 10` removes them all at almost no cost. On extrusion, the
thin triangles are in faces narrower than the target length, between two chains that the repair may not
move: it cannot remove them, and it visits them in every iteration, at 17 times the remeshing's time for
30 degrees. The repair runs serially, and its cost grows with the number of thin triangles: on the
assembly, 30 degrees takes 4.9 times as long.

### Threads: `--threads`

[`--threads`](../reference/remesh.md#threads) is the number of threads of the remeshing. The default, 0,
runs serially, and the result is the same on every run; with more threads, it can differ slightly from
run to run. On the assembly `data/models/22832_731d3b9f` (289,778 forward triangles), the remeshing takes
25.6 seconds serially, for 18,026 triangles in each of two runs, and 9.1 seconds with `--threads 4`,
for 17,962 and 17,942 triangles in two runs.

## Outputs

`remesh.py` writes three files next to `fused.pkl` ([output files](../reference/outputs.md)):

- [`remeshed.vtu`](../reference/outputs.md#remeshed-vtu): the triangles, with `patch_id` per triangle
  and `vertex_id` per vertex (the B-rep vertex, -1 for the others);
- [`remeshed_edges.vtu`](../reference/outputs.md#remeshed-edges-vtu): the chains' segments on the same
  vertices, with `edge_id` per segment. A B-rep edge of zero length has no segment: it is its corner's
  vertex;
- [`remeshed_report.json`](../reference/outputs.md#remeshed-report-json): the counts, the edge lengths
  (`avg_length`, `min_length`, `max_length`, `target_length`), the valences, the non-manifold edges and
  vertices, `refused_inversions` (operations refused because they would fold the surface) and
  `time_sec`.

It leaves `fused.pkl` as it is, and overwrites its own files of an earlier run in the folder.

## Recipes and pitfalls

- **Several remeshings of one forward mesh**: copy `fused.pkl` into a folder per run, as above; the
  forward stage need not run again.
- **A few needle triangles**: `--cleanup_angle 10` costs little where there are few to repair.
- **Thin triangles everywhere in narrow faces**: the target is longer than the faces are wide. Lower
  `--len_rel` rather than raising `--cleanup_angle`.
- **`--len_rel 0` on a large model**: it refines to the forward mesh's average edge, the size of its
  finest parts: 20 times the triangles of the default on the assembly above. Give a target.
- **The surface moves less than the target asks**: the envelope is half the forward mesh's average edge
  length, so a collapse that would flatten a curved face is refused, and coarse targets are not reached
  on curved faces. A coarser `--error_rel` gives a thicker envelope
  ([error and edge length](error-and-edge-length.md)).

## See also

- [Reference: `remesh.py`](../reference/remesh.md), [settings](../reference/config.md#the-remeshing-stage)
- [Error and edge length](error-and-edge-length.md), [checking and measuring](checking-and-measuring.md)
- wildmeshing-toolkit's [isotropic remeshing](https://github.com/wildmeshing/wildmeshing-toolkit) tutorial
  (`docs/tutorials/isotropic_remeshing.md` in its repository), which documents the features, the envelope
  and `cleanup_angle`
