# Settings

The settings that are not command-line options. Those of the forward stage are in
[`utils/config.py`](https://github.com/yunfanzhou/topology-first-brep-meshing/blob/main/utils/config.py):
change one by editing the file, which the worker processes of `main.py` import too. A few more
are fixed in the code of `main.py` and `remeshing/remesh.py`; they are listed below.

## `utils/config.py`

### `verbose` { #verbose }

**int** · `0`

When non-zero, the forward stage prints its progress and diagnostics, each line with a
timestamp. [`main.py --verbose N`](main.md#verbose) sets it, in the worker processes too, when N
is non-zero.

### `oversized_vertex_threshold` { #oversized_vertex_threshold }

**int** · `1_000_000`

When the mesh of a face reaches this many vertices, in an Mmg pass or a refinement of its
boundary, the forward stage writes it to
[`oversized_patch_dumps/`](outputs.md#oversized-patch-dumps), so that a face whose refinement runs
away can be looked at before the process runs out of memory. It only monitors: the run goes on.

### `oversized_dump_dir` { #oversized_dump_dir }

**str** · `"oversized_patch_dumps"`

The folder of those dumps, relative to the working directory. `main.py` sets it to
`<output_folder>/oversized_patch_dumps`, in the worker processes too, so the value here applies
only to code that calls the pipeline's functions without `main.py`.

### `current_patch_id` { #current_patch_id }

**int or None** · `None`

Not a setting: the pipeline sets it to the id of the face it is meshing, which labels the dumps.

### `collapsed_iso_line_rel_tol` { #collapsed_iso_line_rel_tol }

**float** · `1e-7`

The length, relative to the bounding box diagonal of the model, under which an iso-line of a
face's parameter domain counts as collapsed to a point, as at the apex of a cone. After the first
Mmg pass of a face whose B-rep gives no singularity records, the stage measures the 3D length of
each side of the parameter domain:

- a side shorter than this gets a singularity record, and the face is meshed again, once, through
  the singularity path;
- an iso-line strictly inside the domain that collapses raises `CollapsedInteriorIsoLineError`,
  which ends the run: no fallback meshes such a face.

Apex lines are at the CAD kernel's tolerance, about 1e-9 of the model; real edges are 1e-4 of it
or longer.

### `manifold_refine_max` { #manifold_refine_max }

**int** · `4`

How many times the initial meshing of a face may run when its mesh, lifted to 3D and stitched
across the face's periodic seams, is not edge-manifold or not valid. Each run after the first
halves the target error. A wrong number of boundary loops stops the retries at once, since
refining cannot change it. After the last run, the face goes on to the next step; when
non-manifold edges remain, Python warns `face <id>: non-manifold edges remain after initial
remesh`.

### `mmg_timeout_seconds` { #mmg_timeout_seconds }

**int** · `3600`

The time, in seconds, one Mmg run may take. Past it the run is killed (its helper process, or
with [`--mmg binary`](main.md#mmg) the `mmg2d_O3` executable), and the call raises
`RuntimeError`.

## `main.py`

Two constants at the top of `main.py`:

### `ATTEMPT_MAX` { #attempt_max }

**int** · `3`

How many times a face is meshed while its meshing raises a `ValueError`. The first attempt runs
Mmg with the model's target error; a retry runs no Mmg: it refines the first attempt's mesh of the
parameter domain (or the initial grid, if there is none) with k levels of `igl.upsample` at
attempt k, and runs the local step again on it. After the last attempt the face fails, and the
run with it ([`result.json`](outputs.md#result-json) records it). Any other exception ends the run
at once, with its traceback.

### `PARALLEL_MIN_FACES` { #parallel_min_faces }

**int** · `16`

With fewer faces than this to mesh, `main.py` meshes them in its own process, whatever
[`--workers`](main.md#workers) says: starting a worker process takes about a second.

## The remeshing stage

`remeshing/remesh.py` calls wildmeshing-toolkit's isotropic remeshing
(`wildmeshing.isotropic_remeshing`) in memory with these options; the command-line options set
three of them. The toolkit's
[isotropic remeshing reference](https://wildmeshing.github.io/wildmeshing-toolkit/reference/isotropic_remeshing/)
describes each option in full.

| Option | Value | What it does |
|---|---|---|
| `length_rel` | [`--len_rel`](remesh.md#len_rel); -1 when that is 0 | The target edge length, relative to the bounding box diagonal of the fused mesh. -1 gives no target: the remeshing takes the average edge length of the fused mesh. Since the forward mesh is much finer near the features than on the large faces, that refines the mesh (2 to 4 times more triangles on assemblies) and can take an hour or more. |
| `eps_rel` | half the average edge length of the fused mesh, over its bounding box diagonal | The thickness of the envelope: the remeshed surface stays within this distance of the fused mesh. |
| `use_sample_envelope` | `true` | The envelope is checked on samples of the triangles, not exactly. |
| `max_iterations` | `3` | The number of passes of splits, collapses, swaps and smoothing. All three run. |
| `check_inversions` | `true` | Refuses a collapse, swap or smoothing that folds the surface; each region the feature curves bound is judged on its own. `refused_inversions` in [`remeshed_report.json`](outputs.md#remeshed-report-json) counts them. |
| `swap_quality` | `true` | Swaps an edge where that raises the worse shape quality of its two triangles, instead of where it evens out the valences. |
| `limit_collapse_length` | `true` | Refuses a collapse that leaves an edge longer than 4/3 of the target length. |
| `cleanup_angle` | [`--cleanup_angle`](remesh.md#cleanup_angle) | After every pass, repairs the triangles whose smallest angle is under this many degrees; 0 (the default) repairs none. The repair is serial and, while a fine forward mesh is coarsened, visits most of the mesh: it made the remeshing 20 to over 100 times slower on assemblies of 0.5 to 4 million forward triangles. |
| `freeze_boundary` | `false` | Does not freeze an open boundary: it is made of B-rep edges, which stay as curves. |
| `remove_duplicate_eps` | `-1` | Merges no vertices: `fused.pkl` is welded already. |
| `num_threads` | [`--threads`](remesh.md#threads) | 0 runs serially and gives the same mesh on every run. |
| `feature_fields` | `["patch_id"]` | Carries the face id of every triangle to the remeshed triangles; the boundaries between faces stay as curves. |
| `features` | the chains and corners of `fused.pkl` | Every segment of an edge's chain, with its edge id, is a curve that stays; every corner, with its vertex id, is a fixed vertex. |
| `use_link_condition` | `true` (the toolkit's default) | A collapse cannot change the topology. |
