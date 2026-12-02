# Error and edge length

Two settings decide the result: [`--error_rel`](../reference/main.md#error_rel), the forward stage's
target error, and [`--len_rel`](../reference/remesh.md#len_rel), the remeshing stage's target edge
length, both relative to the model's bounding box diagonal. They are different quantities, set
independently: the forward stage has no edge length to match, and the remeshing no error to meet. This
page measures both on one model, with the Hausdorff distance to the CAD model
([`get_distance.py`](../reference/get_distance.md)) and the triangles' angles
([`get_metrics.py`](../reference/get_metrics.md)), and says what to change for a closer or a lighter
mesh.

## A run

`data/simple/Cylinder_Hole_Fillet.hdf5` is a cylinder with a hole, its outer rims rounded: 7 faces
(cylinders, rings and tori), 12 edges, a bounding box diagonal of 129.6. The forward stage at three
values of `--error_rel`, each remeshed at the default `--len_rel` (0.05):

```bash
--8<-- "docs/examples/shell/error_and_edge_length.sh:error_rel"
```

Then the forward mesh of the default `--error_rel` (0.001), remeshed at four values of `--len_rel`. The
remeshing writes into the folder of its `fused.pkl`, so each value gets a copy:

```bash
--8<-- "docs/examples/shell/error_and_edge_length.sh:len_rel"
```

Then the distance and the angles of the remeshed meshes of each folder:

```bash
--8<-- "docs/examples/shell/error_and_edge_length.sh:measure"
```

`get_distance.py` samples points on the CAD model's faces and writes, for each mesh, the largest
distance from a sample to the remeshed mesh, divided by the bounding box diagonal (`out/error_rel_distance.csv`).
`get_metrics.py` writes the smallest angle of every triangle (`out/error_rel_metrics.csv`). A table of
the runs, from those files and the meshes:

```python
--8<-- "docs/examples/python/error_and_edge_length.py:table"
```

The tables below are its output (on Apple M3 Max; the meshes are the same on any machine with the same
packages). On this model the distance is the meshes' own: it moves with both settings, and it is the
same, to five decimals, when the samples are kept inside denser trimming polygons than abs-hdf5's
([a floor of the distance](checking-and-measuring.md#a-floor-the-trimming-polygons)). On models with
B-spline faces, check that before comparing settings by the distance.

## Key settings

### The forward stage's error: `--error_rel`

[`--error_rel`](../reference/main.md#error_rel) (default 0.001) is the target error of the forward stage,
times the bounding box diagonal. It sets two things ([the forward stage](forward-stage.md)):

- the edges' polylines: each segment's mean distance from the curve stays under the target;
- the faces' meshes: Mmg's metric is scaled until the triangles' mean distance from the surface,
  averaged over the face, is under the target. On a curved surface the target is also at most 0.2 times
  the surface's smallest radius of curvature.

It is a mean, not a maximum: single triangles and the result after the remeshing can be farther.

| `--error_rel` | forward triangles | remeshed triangles | Hausdorff | smallest angle | under 30 degrees |
|---|---|---|---|---|---|
| 0.01 | 4,728 | 1,208 | 0.0092 | 18.6 | 2.2% |
| 0.001 | 7,878 | 1,332 | 0.0043 | 16.0 | 5.5% |
| 0.0001 | 21,584 | 1,596 | 0.0021 | 0.0 | 10.2% |

<div>
<brep-viewer example="error_rel_compare"></brep-viewer>
</div>

The forward meshes at the three values. A tenth of the error makes the forward mesh 1.7 and then 2.7
times larger, and the forward stage slower (1.4, 1.8 and 6.0 seconds here). The two planar rings grow
as well (725, 976 and 2,241 triangles together): a plane has no error to reduce, but their edges are
circles, sampled finer at a lower error.

The remeshed meshes are much smaller, since their size is set by `--len_rel`, but they keep the forward
stage's accuracy: the remeshing may not move the surface by more than half the forward mesh's average
edge length (its envelope: 0.012, 0.008 and 0.005 of the diagonal here), and each Hausdorff distance is
within it. So `--error_rel` decides how close the final mesh is. The cost is in the triangles' shape:
the closer forward mesh leaves a thinner envelope, more of the remeshing's collapses are refused, and at
0.0001 a few triangles are left with an angle near 0 (12 under 1 degree here, see
[the remeshing stage](remeshing-stage.md#repairing-thin-triangles-cleanup_angle)).

On a model of flat faces and straight edges, such as the Box of [the first run](../getting-started/first-run.md),
`--error_rel` changes nothing: there is no error to reduce, and the forward mesh has 1,524 triangles at
0.05 as at 0.001.

### The remeshing's edge length: `--len_rel`

[`--len_rel`](../reference/remesh.md#len_rel) (default 0.05) is the remeshing's target edge length,
times the bounding box diagonal: 6.48 on this model. The isotropic remeshing splits the edges longer
than 4/3 of the target, collapses those shorter than 4/5 of it (and no collapse may leave an edge over
4/3), swaps edges and smooths, three times.

| `--len_rel` | target | average edge | remeshed triangles | Hausdorff | smallest angle | under 30 degrees |
|---|---|---|---|---|---|---|
| 0.1 | 12.96 | 7.79 | 732 | 0.0041 | 9.0 | 19.5% |
| 0.05 | 6.48 | 5.93 | 1,332 | 0.0043 | 16.0 | 5.5% |
| 0.02 | 2.59 | 2.62 | 6,768 | 0.0038 | 0.0 | 0.5% |
| 0.01 | 1.30 | 1.32 | 26,792 | 0.0024 | 22.7 | 0.2% |

(The target and the average edge are in `remeshed_report.json`, `target_length` and `avg_length`.)

<div>
<brep-viewer example="len_rel_compare"></brep-viewer>
</div>

The remeshed meshes at 0.1, 0.05 and 0.02. At 0.02 and finer the edges reach the target, and the
triangle count goes with the inverse square of the length (6,768 to 26,792 for half the length). At 0.05
and 0.1 they stay shorter than the target: the B-rep edges are kept as chains, the fillets are narrower
than the target, and the envelope refuses the collapses that would flatten the curved faces. There the
triangles are worse: a fifth of them have an angle under 30 degrees at 0.1.

The distance changes little with `--len_rel` until the edges are much shorter than the forward stage's
envelope: it is the forward stage's, 0.0043 at the default `--error_rel`. A remeshing finer than the
forward mesh gives no closer mesh; it gives more, better shaped triangles.

`--len_rel 0` gives no target: the remeshing takes the forward mesh's average edge length
([the remeshing stage](remeshing-stage.md#the-target-length-len_rel)).

## Outputs

- `out/error_rel/<value>/` and `out/len_rel/<value>/`: each a forward stage's `fused.pkl` (copied, for
  `--len_rel`), and the remeshing's `remeshed.vtu`, `remeshed_edges.vtu` and `remeshed_report.json`
  ([output files](../reference/outputs.md)).
- `out/<d>_distance.csv`: `mesh_id,hausdorff`, a line per folder of `out/<d>`.
- `out/<d>_metrics.csv`: `mesh_id,min_angle,radius_ratio`, a line per triangle;
  `out/<d>_metrics_counts.csv`: `mesh_id,num_vertices,num_faces`, a line per mesh.

[Checking and measuring](checking-and-measuring.md) describes the two scripts.

## Recipes and pitfalls

- **A closer mesh**: lower `--error_rel`. Lowering `--len_rel` alone gives more triangles, not a closer
  surface, until the edges are far shorter than the forward mesh's.
- **A lighter mesh**: raise `--len_rel`. Past the size of the model's smallest faces (fillets, chamfers,
  short edges), the edges stop following the target and the triangles get thin; there, a smaller
  `--len_rel` gives better triangles for few more of them.
- **Comparing values of `--len_rel`**: remesh copies of `fused.pkl` in folders of their own, as above. A
  second `remesh.py` in the same folder overwrites the first's outputs.
- **A slow forward stage**: a tenth of `--error_rel` makes the forward mesh 1.7 to 2.7 times larger here,
  and on [larger models](larger-models.md) the forward stage's time and memory grow with it.
- **A distance that does not change with either setting**: on models with B-spline faces, the samples
  of `get_distance.py` can land off the faces, and the distance has a floor
  ([checking and measuring](checking-and-measuring.md#a-floor-the-trimming-polygons)).
- **The distance is of the remeshed mesh**: `get_distance.py` reads `remeshed.vtu`, relative to the
  diagonal of the model's first part. To measure the forward stage alone, it has no option.

## See also

- [Reference: `main.py`](../reference/main.md), [`remesh.py`](../reference/remesh.md)
- [The forward stage](forward-stage.md), [the remeshing stage](remeshing-stage.md)
- [Checking and measuring](checking-and-measuring.md)
