# Checking and measuring

Three scripts look at the outputs: `check_topology.py` checks that a mesh has the B-rep's topology,
`get_distance.py` measures how far the remeshed mesh is from the CAD model, and `get_metrics.py` the shape
of its triangles. The first runs on one model; the other two on a folder of outputs, one subfolder per
model, as `run_models.py` writes it. This page runs them on four models, makes the check fail on
purpose, and says what each number means.

## A run

Four models of `data/simple` through both stages, each checked:

```bash
--8<-- "docs/examples/shell/checking_and_measuring.sh:run"
```

The check prints two lines for each model, `forward: topology OK` and `remeshed: topology OK`. Then the
distance and the triangles' angles of the four remeshed meshes:

```bash
--8<-- "docs/examples/shell/checking_and_measuring.sh:distance"
```

```bash
--8<-- "docs/examples/shell/checking_and_measuring.sh:metrics"
```

Both find the model folders in `out/simple` and write CSV files: `out/simple_distance.csv`, a line per
model, and `out/simple_metrics.csv`, a line per triangle (4,640 here), with
`out/simple_metrics_counts.csv`, a line per model. A line per model from the three:

```python
--8<-- "docs/examples/python/checking_and_measuring.py:summary"
```

```text
Box: 1516 triangles, Hausdorff 0.00000, smallest angle 25.3, median 51.1, under 30 degrees 0.1%
Cylinder_Hole: 1138 triangles, Hausdorff 0.00513, smallest angle 29.7, median 51.3, under 30 degrees 0.1%
Cylinder_Hole_Fillet_Chamfer: 1334 triangles, Hausdorff 0.00383, smallest angle 11.1, median 46.7, under 30 degrees 7.6%
extrusion: 652 triangles, Hausdorff 0.00252, smallest angle 2.8, median 35.2, under 30 degrees 37.7%
```

<div>
<brep-viewer example="angle_quality"></brep-viewer>
</div>

`extrusion`'s forward mesh and its remeshed mesh, colored by each triangle's smallest angle. The model is
a plate 130 by 130 and 5 thick, and the target edge length is 9.2 (0.05 of the diagonal): its side
walls, 5 high, and four small cylinders, 1 across and 3 high, are narrower than an edge, and hold 145 of the remeshed
mesh's 246 triangles under 30 degrees. The thinnest, of 2.8 and 3.4 degrees, are on the plate's two
large faces, which have five holes each.

## The topology check

[`check_topology.py`](../reference/check_topology.md) takes the model file and the output folder, as in
the run above. It reads the B-rep of the model's first part and checks `fused.pkl`, and `remeshed.vtu`
with `remeshed_edges.vtu` when the folder has them:

- every B-rep vertex is one mesh vertex, a different one for each, and the chain of every edge at that
  vertex ends there;
- every B-rep edge is a chain of mesh edges from the vertex of one of its corners to that of the other;
- every B-rep face is a patch, every segment of a chain lies between triangles of exactly the faces
  that share the B-rep edge, and no triangle touches the chain of an edge that is not one of its face's.

It prints a line per mesh and exits with status 1 if one fails. [What the topology check
guarantees](../concepts/topology.md) says exactly what this does and does not establish.

### A failing check

A copy of the Box's `fused.pkl` in which one triangle along a B-rep edge belongs to the face on the other
side of it (from [the first run](../getting-started/first-run.md)):

```python
--8<-- "docs/examples/python/break_topology.py:break"
```

It prints `triangle 69 moved from face 0 to face 5, across edge 0`. The check finds it:

```bash
--8<-- "docs/examples/shell/broken_topology.sh:check"
```

```text
forward: topology FAILED: Edge 0: segment (81, 93) borders patches {5}, the B-rep edge borders faces {0, 5}.
exit status 1
```

The message names the first mismatch: the B-rep edge, the mesh edge (its two vertices) and the faces on
either side of it. The check stops at the first mismatch of a mesh, so a mesh can have more.

## Key settings

### The distance: `get_distance.py`

[`get_distance.py`](../reference/get_distance.md) samples points at random on the faces of the model's
first part, inside their trimming curves, and measures the distance from each to the triangles of
`remeshed.vtu`; it writes the largest, divided by the bounding box diagonal of the B-rep. That is the
one-sided Hausdorff distance, from the CAD model to the mesh: a mesh that covers the model but also goes
elsewhere would not show. [`--cad-root`](../reference/get_distance.md#cad_root) is the folder of the
models (`<model>.hdf5`, as in `data/simple`) or one model file for every folder.

It is a largest value over random points, so it depends on them. On the four models, with
[`--num-samples`](../reference/get_distance.md#num_samples) 8,000 (the default; each face gets about 5
times that, times its share of the area) and three values of [`--seed`](../reference/get_distance.md#seed),
extrusion's distance is 0.00252, 0.00226 and 0.00255; with 32,000, 0.00253, 0.00271 and 0.00274, in 2.0
instead of 1.2 seconds for the four. More samples find a larger distance; compare models and settings at
the same samples and seed.

The Box's distance is 0 (8.9e-17): its faces are flat and its edges straight, and the mesh lies on
them.

### A floor: the trimming polygons

A sample is kept when it falls inside its face's trimming polygons, which abs-hdf5 builds from the face's
2D trimming curves: each curve gets one point per 0.02 of the model's bounding box diagonal of its length
in the parameter domain, at least 4 and at most 100. A curve whose parameter domain is small next to the
model (a B-spline surface's parameters often run from 0 to 1) gets 4 points, and when it is curved in the
parameter domain, its polygon is far from it: samples land off the face, and their distance to any mesh
of the face is a floor that no setting lowers.

`data/simple/revolution.hdf5` (diagonal 38.3) has 4 points on every trimming curve. Its remeshed mesh at
the defaults, and at `--error_rel 0.0001` and `--len_rel 0.01`:

```bash
--8<-- "docs/examples/shell/distance_floor.sh:run"
```

```text
mesh_id,hausdorff
default,0.015766626962169655
fine,0.01653562983000466
```

The finer mesh is no closer by this measure. The same samples, face by face:

```python
--8<-- "docs/examples/python/distance_by_face.py:faces"
```

```text
face | surface | points per trimming curve | default | fine
0 | Revolution | [4] | 0.0035 | 0.0017
1 | BSpline | [4] | 0.0082 | 0.0082
2 | Revolution | [4] | 0.0033 | 0.0016
3 | BSpline | [4] | 0.0081 | 0.0090
4 | Revolution | [4] | 0.0039 | 0.0015
5 | BSpline | [4] | 0.0000 | 0.0000
6 | Revolution | [4] | 0.0033 | 0.0015
7 | BSpline | [4] | 0.0000 | 0.0000
8 | Revolution | [4] | 0.0036 | 0.0014
9 | BSpline | [4] | 0.0000 | 0.0000
10 | Revolution | [4] | 0.0038 | 0.0015
11 | BSpline | [4] | 0.0000 | 0.0000
12 | Revolution | [4] | 0.0035 | 0.0018
13 | BSpline | [4] | 0.0158 | 0.0165
14 | BSpline | [4] | 0.0076 | 0.0087
15 | Revolution | [4] | 0.0038 | 0.0016
```

On the surfaces of revolution the distance halves with the finer settings; on four B-spline faces, 1, 3,
13 and 14, it stays between 0.008 and 0.017. Kept inside polygons of 200 points per curve instead, the
samples give the meshes' own distance, which halves too:

```python
--8<-- "docs/examples/python/distance_by_face.py:dense"
```

```text
default, 200-point polygons: 0.0039
fine, 200-point polygons: 0.0019
```

Before comparing settings by the distance, check that it moves with them. On the other models of these
tutorials (Box, Cylinder_Hole, Cylinder_Hole_Fillet, Cylinder_Hole_Fillet_Chamfer, extrusion), the
distances on these pages are the same, to five decimals, with 200-point polygons.

### The triangles: `get_metrics.py`

[`get_metrics.py`](../reference/get_metrics.md) writes, for every triangle of every `remeshed.vtu`, its
smallest angle in degrees and its radius ratio (twice the inradius over the circumradius: 1 for an
equilateral triangle, 0 for a degenerate one). With more model folders than
[`--sample`](../reference/get_metrics.md#sample) (500), it measures a random sample of that many.

The smallest angle of a whole mesh is a single triangle; the median and the share under 30 degrees say
more about the mesh. Here extrusion has a median of 35.2 degrees and 37.7% of its triangles under 30,
the others a median of 46.7 to 51.3 and at most 7.6% under 30.

Both scripts run models in parallel with [`-j`](../reference/get_distance.md#j).

## Outputs

- [The distance CSV](../reference/outputs.md#distance-csv): `mesh_id,hausdorff`.
- [The quality CSVs](../reference/outputs.md#metrics-csv): `mesh_id,min_angle,radius_ratio`, a line per
  triangle, and `<stem>_counts.csv`, `mesh_id,num_vertices,num_faces`, a line per model.
- `check_topology.py` writes nothing; its [output](../reference/outputs.md#check-topology) is the lines
  it prints and its exit status.

## Recipes and pitfalls

- **A distance that does not move.** On models with B-spline faces, the trimming polygons can set a
  floor under the distance, the same for every setting ([above](#a-floor-the-trimming-polygons)). Look at
  the distance face by face, or with denser polygons.
- **A stale distance.** `get_distance.py` skips the models already in its CSV file, so that a run that
  stopped can go on. After remeshing again, delete the file (or write another): a second run into the
  same file prints `To process: 0/4` and changes nothing.
- **Part 0 only.** `check_topology.py` and `get_distance.py` read the first part of the model file. The
  output of `main.py --part 3` fails the check because it is compared with part 0
  ([several parts](larger-models.md#several-parts-part)).
- **Only the remeshed mesh is measured.** Both evaluation scripts read `remeshed.vtu`; the forward
  stage's mesh has no measure of its own here.
- **What the check does not see.** The topology check reads the faces, the chains and the corners, not
  the positions of the vertices: the distance measures those. [What the topology check
  guarantees](../concepts/topology.md) lists the rest.

## See also

- Reference: [`check_topology.py`](../reference/check_topology.md),
  [`get_distance.py`](../reference/get_distance.md), [`get_metrics.py`](../reference/get_metrics.md),
  [output files](../reference/outputs.md)
- [What the topology check guarantees](../concepts/topology.md)
- [Error and edge length](error-and-edge-length.md): the two settings, measured with these scripts
