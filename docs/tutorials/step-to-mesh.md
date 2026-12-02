# From a STEP file to a mesh

This tutorial takes one STEP file of the [ABC dataset](https://deep-geometry.github.io/abc-dataset/) through
the whole pipeline: conversion to ABS HDF5 with [cadmesh](https://github.com/better-step/cadmesh), the
forward stage, the remeshing stage, the topology check and the two measurements. It is the path for any
model that a CAD system exports as STEP. The model is ABC 00004286, a throttle body: one solid with 75
faces (30 cylinders, 20 planes, 8 cones, 8 B-spline surfaces, 7 tori and 2 extrusions), 219 edges and 144
vertices, holes in 7 of its faces, and a 0.6 MB STEP file. `data/step/` holds the STEP file and its
conversion (sources and terms in `data/step/README.md`).

## A run

### Converting the STEP file

The conversion needs cadmesh, which is not in `requirements.txt`; install it in an environment of its own
first, as [STEP files and the ABS HDF5 format](../getting-started/step-files.md#installing-the-converter)
shows. List the STEP files in a text file, one per line, and convert them:

```bash
--8<-- "docs/examples/shell/step_convert.sh:list"
--8<-- "docs/examples/shell/step_convert.sh:convert"
```

It takes 2.4 seconds and writes `out/step/hdf5/data/step/00004286.hdf5` (the output path keeps the names
of the two directories that hold the STEP file), and the lists of converted and failed files:

```bash
--8<-- "docs/examples/shell/step_convert.sh:result"
```

```text
00004286.hdf5
```

`out/step/input.txtfailed.txt` is empty: nothing failed. The file is the one in `data/step/`, byte for
byte, on the machine that converted it; on another machine a few of its 2D curves differ, which the
pipeline does not read (see [Converting](../getting-started/step-files.md#converting)). The commands below
start from `data/step/00004286.hdf5`, so they run without cadmesh; to mesh your own conversion, give its
path instead.

### Meshing

The forward stage, with a target error of 1/1000 of the bounding-box diagonal (the diagonal is 77.8 here):

```bash
--8<-- "docs/examples/shell/step_mesh.sh:forward"
```

It takes 3.8 seconds on a laptop with 16 CPUs (Apple M3 Max) and writes `out/00004286/fused.pkl`, a mesh of
36,648 triangles and 18,310 vertices. The remeshing stage, with a target edge length of 5% of the diagonal:

```bash
--8<-- "docs/examples/shell/step_mesh.sh:remesh"
```

It takes 2.4 seconds and writes `out/00004286/remeshed.vtu`, 3,556 triangles and 1,764 vertices.

<div>
<brep-viewer example="step_to_mesh"></brep-viewer>
</div>

### Checking and measuring

The topology check compares both meshes with the B-rep of the HDF5 file:

```bash
--8<-- "docs/examples/shell/step_mesh.sh:check"
```

```text
forward: topology OK
remeshed: topology OK
```

Every one of the 144 B-rep vertices is a mesh vertex, every one of the 219 edges a chain of mesh edges
between its two vertices, and every one of the 75 faces a patch bounded by the chains of its own edges.

The distance from the CAD model to the remeshed mesh, and the quality of the remeshed triangles:

```bash
--8<-- "docs/examples/shell/step_mesh.sh:measure"
```

Both take 1.6 seconds together. They write CSV files, which the last lines of the example summarize:

```bash
--8<-- "docs/examples/shell/step_mesh.sh:summary"
```

```text
mesh_id,hausdorff
00004286,0.01862648789677859
mesh_id,num_vertices,num_faces
00004286,1764,3556
3556 triangles
smallest angle: min 0.01, mean 35.2 degrees
under 5 degrees: 50; under 20 degrees: 14.3%
radius ratio: min 0.0000, mean 0.732
```

The distance is relative to the bounding-box diagonal: 0.0186 is 1.45 units here. On this model it comes
from the sampling of the CAD faces, not from the mesh; the same section discusses the thin triangles (see
[Recipes and pitfalls](#recipes-and-pitfalls)).

## Key settings

- [`--error_rel`](../reference/main.md#error_rel) (`main.py`, default 0.001) is the forward stage's target
  geometric error, relative to the bounding-box diagonal. It sets how finely the forward mesh follows the
  surfaces and edges; the remeshing stage starts from that mesh. On this model, each with `--len_rel 0.05`
  (one run each; times vary by a few tenths of a second between runs):

    | `--error_rel` | Forward | Forward triangles | Remeshing | Remeshed triangles | Mean smallest angle |
    |---|---|---|---|---|---|
    | 0.01 | 3.7 s | 29,950 | 2.1 s | 3,384 | 36.1° |
    | 0.001 | 4.0 s | 36,648 | 3.0 s | 3,556 | 35.2° |
    | 0.0001 | 9.3 s | 85,900 | 6.4 s | 4,642 | 30.7° |

    A lower value costs time in both stages and, on this model, gives a remeshed mesh with more triangles
    and a lower mean smallest angle.

- [`--len_rel`](../reference/remesh.md#len_rel) (`remesh.py`, default 0.05) is the remeshing stage's target
  edge length, relative to the diagonal. It sets the size of the final mesh and most of its quality. From
  the forward mesh of `--error_rel 0.001`:

    | `--len_rel` | Remeshing | Triangles | Mean smallest angle | Under 20° | Mean radius ratio |
    |---|---|---|---|---|---|
    | 0.1 | 2.7 s | 2,876 | 29.4° | 24.3% | 0.627 |
    | 0.05 | 3.0 s | 3,556 | 35.2° | 14.3% | 0.732 |
    | 0.02 | 2.7 s | 10,466 | 47.9° | 1.9% | 0.919 |
    | 0.01 | 5.7 s | 37,854 | 50.9° | 0.5% | 0.954 |

    A short target leaves room for well-shaped triangles between the model's features: at 0.02, 1.9% of
    the triangles have an angle under 20°, against 14.3% at 0.05.

- [`--cleanup_angle`](../reference/remesh.md#cleanup_angle) (`remesh.py`, off by default) repairs, after
  each remeshing iteration, the triangles with an angle under the value. With `--cleanup_angle 10` the
  remeshing takes 4.5 seconds instead of 3.0, and the triangles under 5° go from 50 to 31, all with a
  vertex on a B-rep edge.

- [`--part`](../reference/main.md#part) (`main.py`, default 0) is the part of the file to mesh. This model
  has one; a STEP file with several bodies gives several parts (see
  [Models with several parts](../getting-started/step-files.md#models-with-several-parts)).

## Outputs

| File | What |
|---|---|
| `out/step/hdf5/data/step/00004286.hdf5` | the converted model (ABS HDF5, [layout 2.0](../getting-started/step-files.md#the-20-and-30-layouts)) |
| `out/step/input.txtsuccess.txt`, `out/step/input.txtfailed.txt` | the STEP files converted and failed |
| `out/00004286/fused.pkl` | the [forward stage's mesh](../reference/outputs.md#fused-pkl) |
| `out/00004286/result.json` | the [forward stage's report](../reference/outputs.md#result-json), per face |
| `out/00004286/remeshed.vtu` | the [remeshed triangles](../reference/outputs.md#remeshed-vtu), with `patch_id` (the B-rep face) per triangle and `vertex_id` (the B-rep vertex) per point |
| `out/00004286/remeshed_edges.vtu` | the [B-rep edges](../reference/outputs.md#remeshed-edges-vtu) as chains of segments, with `edge_id` |
| `out/00004286/remeshed_report.json` | the [remeshing's statistics](../reference/outputs.md#remeshed-report-json) |
| `out/00004286/distance.csv` | the [distance](../reference/outputs.md#distance-csv) from the CAD model to the remeshed mesh |
| `out/00004286/metrics.csv`, `metrics_counts.csv` | the [quality](../reference/outputs.md#metrics-csv) of each triangle, and the mesh's size |

## Recipes and pitfalls

- **A few thin triangles remain.** 50 of the 3,556 remeshed triangles have an angle under 5°, and 47 of
  them have a vertex on a B-rep edge, whose chain the remeshing keeps. The remeshing also refuses the
  operations that would fold the surface (2,229 here, `refused_inversions` in `remeshed_report.json`),
  which leaves a few short edges: the shortest, 0.00034 long (`min_length`), is inside face 72, next to
  B-rep vertex 84. `--cleanup_angle 10` brings the triangles under 5° to 31, and `--len_rel 0.02` to 42.
- **The distance has a floor on B-spline faces.** `get_distance.py` samples points on each face with
  abs-hdf5 and keeps those inside the face's trimming polygons, which abs-hdf5 builds from the 2D curves
  with at least 4 points per curve. On face 64, a B-spline face whose parameter domain is 0.06 by 1, every
  curve gets 4 points, and some sampled points lie outside the face: they are as far from OpenCASCADE's own
  mesh of the model as from ours. The reported 0.0186 is the same for every `--error_rel` and `--len_rel`
  above; 99% of the sampled points are within 0.0023 of the diagonal from the remeshed mesh.
- **Several bodies, several parts.** A STEP file of several bodies converts to several parts, and part 0
  is not always the solid: see
  [Models with several parts](../getting-started/step-files.md#models-with-several-parts).
- **Failed conversions are silent.** `steptohdf5` exits with status 0 when files fail; read
  `input.txtfailed.txt`.
- **Layout 3.0.** cadmesh's `scripts/convert_new_format.py` writes files that the pipeline cannot read:
  keep the files cadmesh writes (layout 2.0).

## See also

- [STEP files and the ABS HDF5 format](../getting-started/step-files.md): the format, the converter, parts.
- Reference: [`main.py`](../reference/main.md), [`remesh.py`](../reference/remesh.md),
  [`check_topology.py`](../reference/check_topology.md), [`get_distance.py`](../reference/get_distance.md),
  [`get_metrics.py`](../reference/get_metrics.md), [output files](../reference/outputs.md).
- Tutorials: [The forward stage](forward-stage.md), [The remeshing stage](remeshing-stage.md),
  [Error and edge length](error-and-edge-length.md), [Checking and measuring](checking-and-measuring.md),
  [Larger models](larger-models.md).
- [Citing](../about/citing.md): the paper.
