# Output files

Every file the scripts write, and what each field holds. Both stages write into the output folder
given to `main.py`, one folder per model:

```text
out/Box/
├── fused.pkl                the fused mesh (main.py)
├── result.json              the forward stage's log
├── checkpoints/             what main.py --resume reuses
├── oversized_patch_dumps/   only when a face's mesh grows too large
├── remeshed.vtu             the remeshed triangles (remeshing/remesh.py)
├── remeshed_edges.vtu       the B-rep edges on them
└── remeshed_report.json     the remeshing's statistics
```

The ids in the files are the B-rep's own: a *face id* is the id of a face of the B-rep (`face.id`
in abs-hdf5), an *edge id* that of an edge, and a *vertex id* (also called a corner) that of a
vertex. Coordinates are in the model's units. [Using the outputs](../tutorials/using-the-outputs.md)
reads them in Python.

## The forward stage

### `fused.pkl` { #fused-pkl }

The fused mesh: a pickled tuple of five entries,
`(V, F, patch_to_fids, feature_edge_id_to_vids, corner_id_to_vids)`, written at the end of the
stage (to a temporary file, then renamed, so that it is never partial).

| Entry | Type | What it holds |
|---|---|---|
| `V` | `list` of NumPy `float64` arrays of shape `(3,)` | The vertex positions. `numpy.asarray(V)` is the `(n, 3)` array. |
| `F` | `list` of `[i, j, k]` lists of `int` | The triangles, as indices into `V`. |
| `patch_to_fids` | `dict`: `int` → `list` of `int` | Face id → the indices into `F` of the face's triangles. Every triangle belongs to exactly one face. |
| `feature_edge_id_to_vids` | `dict`: `int` → `list` of `int` | Edge id → the edge's chain of vertex indices, from the vertex of one of its corners to that of the other. A closed edge (a circle) starts and ends at the same vertex. A zero-length edge is a chain of one vertex, its corner's. |
| `corner_id_to_vids` | `dict`: `int` → `int` | Vertex id → the index of its mesh vertex. |

The chains run along mesh edges: two consecutive vertices of a chain are the ends of an edge of
`F`, and the triangles on either side of it belong to the faces that share the B-rep edge.
[`check_topology.py`](check_topology.md) checks this.

### `result.json` { #result-json }

The log of the run, a JSON object. It is rewritten after every face (to a temporary file, then
renamed), so it can be read while `main.py` runs; a run without `--resume` deletes the previous
one first.

| Field | Type | What it holds |
|---|---|---|
| `status` | string | `running`, `success` or `failed`. |
| `runs` | list of objects | One entry per run of `main.py` on this folder: `started_at`, `finished_at` (local times, `YYYY-MM-DD HH:MM:SS.ffffff`) and `duration_s` (seconds). A run with `--resume` adds an entry, unless the previous run succeeded, which leaves the file as it is. |
| `total_patches` | int | The number of faces to mesh: all the faces of the part, or 1 with `--patch`. |
| `patches` | object | Face id (a string) → that face's result: `status` (`success` or `failed`), `duration_s` (seconds) and `attempts` (1 to 3); a failed face also has `fail_reason` and `fail_detail`. |
| `failures` | list of objects | One entry per failed face: `patch_id`, `reason`, `detail` (the error message), `stage` (`local`) and `time_stamp`. A face that succeeds on a later `--resume` run is removed from it. |
| `warnings` | list of objects | Problems that did not stop the run: `stage`, `detail` and `patch_id`. The fusion adds one when a vertex shared by two faces is more than 1e-10 apart in them. |
| `peak_memory_mb` | number | The peak resident memory, in MB, of the largest of `main.py` and its finished child processes (the workers, the Mmg helpers). 0 on Windows, where it is not measured. |
| `fail_stage` | string | Only when `status` is `failed`: the stage that failed, `loading` (reading the model and sampling its edges), `local` (meshing the faces), `alignment` or `fusing`. |
| `fail_reason` | string | Only when `status` is `failed`: `zero_area`, `non_manifold`, `oom` (out of memory) or `other`, from the error. |
| `fail_detail` | string | Only when `status` is `failed`: the error message. |

The `reason` of a failed face is classified the same way, without `oom`. A face is tried up to
three times while its meshing raises a `ValueError`, and fails after the third; any other error
ends the run with its traceback (`status` `failed`).

On Box:

```json
{
  "status": "success",
  "runs": [
    {"started_at": "2026-12-02 10:25:14.857575", "finished_at": "2026-12-02 10:25:15.523702", "duration_s": 0.666}
  ],
  "total_patches": 6,
  "patches": {
    "0": {"status": "success", "duration_s": 0.219, "attempts": 1},
    "1": {"status": "success", "duration_s": 0.023, "attempts": 1},
    "2": {"status": "success", "duration_s": 0.016, "attempts": 1},
    "3": {"status": "success", "duration_s": 0.022, "attempts": 1},
    "4": {"status": "success", "duration_s": 0.02, "attempts": 1},
    "5": {"status": "success", "duration_s": 0.02, "attempts": 1}
  },
  "failures": [],
  "warnings": [],
  "peak_memory_mb": 130.3
}
```

### `checkpoints/` { #checkpoints }

What [`--resume`](main.md#resume) reuses, as pickles of the pipeline's own objects (not a format
to read outside the pipeline):

| File | Written after | What `--resume` skips when it is there |
|---|---|---|
| `checkpoints/edge_geometry.pkl` | sampling the B-rep edges | the sampling |
| `checkpoints/local/patch_<face id>.pkl` | meshing that face (written as each face finishes) | meshing that face |
| `checkpoints/global_alignment.pkl` | aligning the shared edges of adjacent faces | meshing every face, and the alignment |

With `fused.pkl` in the folder, `--resume` skips the meshing, the alignment and the fusion, and
reads it back. The checkpoints do not record the options of the run that wrote them: resume with
the same options.

### `oversized_patch_dumps/` { #oversized-patch-dumps }

Written only when a face's mesh reaches
[`oversized_vertex_threshold`](config.md#oversized_vertex_threshold) vertices (1,000,000) during
the forward stage: the mesh at that point, for investigation before the process runs out of
memory. The run goes on. Each file is
`patch_<face id>_<tag>_<vertex count>v_<YYYYmmdd_HHMMSS>.npz`, a compressed NumPy archive with
`V`, `F`, `patch_id`, `nv` (the vertex count) and `tag`, which names where it grew: `mmg_remesh`
(an Mmg pass), `regular_space_using_PRSD` or `regular_space_dumb` (a refinement of the face's
boundary). Each face and tag is dumped at most once per process.

## The remeshing stage

`remeshing/remesh.py` reads `fused.pkl` and writes three files next to it. The remeshed mesh has
its own vertex numbering, unrelated to that of `fused.pkl`; `remeshed.vtu` and
`remeshed_edges.vtu` share it. Both are VTK XML unstructured grids written by meshio, which
ParaView opens and `meshio.read` reads.

### `remeshed.vtu` { #remeshed-vtu }

| Data | Name | Type | What it holds |
|---|---|---|---|
| points | | `float64`, `(n, 3)` | The vertex positions. |
| cells | `triangle` | `int64`, `(m, 3)` | The triangles. |
| cell data | `patch_id` | `int64`, `(m,)` | The face id of each triangle. |
| point data | `vertex_id` | `int64`, `(n,)` | The vertex id (corner) of each vertex that is one, -1 for the others. |

### `remeshed_edges.vtu` { #remeshed-edges-vtu }

The B-rep edges, as the segments of their chains, on the points of `remeshed.vtu` (all of them,
in the same order).

| Data | Name | Type | What it holds |
|---|---|---|---|
| points | | `float64`, `(n, 3)` | The points of `remeshed.vtu`. |
| cells | `line` | `int64`, `(k, 2)` | One segment per mesh edge of an edge's chain. Every segment is an edge of a triangle of `remeshed.vtu`. |
| cell data | `edge_id` | `int64`, `(k,)` | The edge id of each segment. |
| point data | `vertex_id` | `int64`, `(n,)` | As in `remeshed.vtu`. |

The segments of an edge are not stored in chain order; `check_topology.py` orders them
(`ordered_chain`). A zero-length B-rep edge has no segment: it is only its corner's vertex.

### `remeshed_report.json` { #remeshed-report-json }

The report of wildmeshing-toolkit's isotropic remeshing, a JSON object. Lengths are in the model's
units, and are measured on the output mesh unless stated.

| Field | What it holds |
|---|---|
| `#v`, `#f` | The numbers of vertices and triangles. |
| `avg_length`, `min_length`, `max_length` | The average, shortest and longest edge length. |
| `avg_valence`, `min_valence`, `max_valence` | The average, smallest and largest number of edges at a vertex. |
| `target_length` | The target edge length: [`--len_rel`](remesh.md#len_rel) times the bounding box diagonal of the fused mesh, or with `--len_rel 0` the average edge length of the fused mesh. |
| `time_sec` | The time of the remeshing iterations, in seconds (without reading the input and setting up the features). |
| `nonmanifold_edges`, `nonmanifold_vertices` | The numbers of non-manifold edges and vertices. |
| `refused_inversions` | How many operations were refused because they would fold the surface. |
| `cleanup_angle` | The value of [`--cleanup_angle`](remesh.md#cleanup_angle). |
| `check_inversions`, `swap_quality`, `limit_collapse_length`, `use_link_condition` | The remeshing's settings, all `true`; see [Settings](config.md#the-remeshing-stage). |

On Box with `--len_rel 0.05`:

```json
{
    "#f": 1516,
    "#v": 760,
    "avg_length": 4.493253062560487,
    "avg_valence": 5.984210526315789,
    "check_inversions": true,
    "cleanup_angle": 0.0,
    "limit_collapse_length": true,
    "max_length": 6.02547230975518,
    "max_valence": 8.0,
    "min_length": 2.293186711511322,
    "min_valence": 4.0,
    "nonmanifold_edges": 0,
    "nonmanifold_vertices": 0,
    "refused_inversions": 12,
    "swap_quality": true,
    "target_length": 4.468771797404403,
    "time_sec": 0.11824633333333336,
    "use_link_condition": true
}
```

## What `check_topology.py` prints { #check-topology }

`check_topology.py` writes no file. It checks `fused.pkl` and, when the folder has one,
`remeshed.vtu` (with `remeshed_edges.vtu`), against part 0 of the model, and prints one line for
each:

```text
forward: topology OK
remeshed: topology OK
```

or, for a mesh that does not match, the first mismatch it finds, for example

```text
forward: topology FAILED: Corner 4: edge 4 chain ends (93, 219) do not include the corner vertex 231.
```

It exits with status 0 when every check passes and 1 otherwise; with neither
`fused.pkl` nor `remeshed.vtu` in the folder, it prints `No fused.pkl or remeshed.vtu in
<folder>.` to the standard error and exits with status 1.
[What the topology check guarantees](../concepts/topology.md) explains the checks.

## `run_models.py` { #run-models }

For each model `<name>.hdf5`, `run_models.py` runs the two stages and the check with the outputs
in `<output>/<name>/` (the files above), and writes the output of each step, standard output and
error together, next to them: `forward.log`, `remesh.log` and `topology.log`. A step runs only
when the one before it passed. It prints one line per model, then a summary; on `data/simple`:

```text
ok   Box: forward 1.0 s, remesh 0.3 s, topology 0.6 s
ok   Circle: forward 0.9 s, remesh 0.1 s, topology 0.5 s
...
ok   revolution: forward 2.9 s, remesh 0.5 s, topology 0.8 s
15 of 15 models pass
```

A model that fails has `FAIL` in place of `ok`, the times of the steps up to the one that
failed, and the path of that step's log; the summary names the failed models (`14 of 15 models
pass; failed: <name>`). It runs the models one after the other, and exits with status 1 when a
model fails.

## The evaluation scripts

### `get_distance.py`: the distance CSV { #distance-csv }

A CSV file ([`-o`](get_distance.md#o), default `distance.csv`) with one row per model:

| Column | What it holds |
|---|---|
| `mesh_id` | The name of the model's output folder. |
| `hausdorff` | The largest distance from points sampled on the B-rep's faces to the triangles of `remeshed.vtu`, divided by the bounding box diagonal of the B-rep. `nan` when `remeshed.vtu` has no triangles. |

The distance is one-sided, from the B-rep to the mesh. The points are sampled on part 0 of the
model: each face gets about 5 × [`--num-samples`](get_distance.md#num_samples) × (its share of the
area) points, uniformly at random in its parameter domain ([`--seed`](get_distance.md#seed)), of
which those inside its trimming loops are kept. Rows are appended as each model finishes; a
model already in the file is skipped, so a run that stopped resumes where it was. A model that
fails (no `remeshed.vtu`, no B-rep) is printed, `Failed on <mesh_id>: <error>`, and gets no row.
With [`--plot-save-dir`](get_distance.md#plot_save_dir), it also writes `<dir>/<mesh_id>.png`,
the sampled points colored by distance over the mesh.

### `get_metrics.py`: the quality CSVs { #metrics-csv }

A CSV file ([`-o`](get_metrics.md#o), default `metrics.csv`) with one row per triangle of every
model:

| Column | What it holds |
|---|---|
| `mesh_id` | The name of the model's output folder. |
| `min_angle` | The triangle's smallest angle, in degrees. |
| `radius_ratio` | Twice the inradius over the circumradius: 1 for an equilateral triangle, towards 0 for a degenerate one. |

A degenerate triangle (a zero-length edge or zero area) has `min_angle` and `radius_ratio` 0.
Next to it, `<stem>_counts.csv` (`metrics_counts.csv`) has one row per model: `mesh_id`,
`num_vertices` and `num_faces`. With more model folders than
[`--sample`](get_metrics.md#sample) (500), it measures a random sample of that many; folders
without `remeshed.vtu` are left out. With [`--before`](get_metrics.md#before) it reads `mesh.msh`
in each folder instead, a file this pipeline does not write.
