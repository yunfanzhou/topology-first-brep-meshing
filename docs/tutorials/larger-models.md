# Larger models

`data/models` has 35 models larger than those of `data/simple`: 27 from the ABC dataset, 4 assemblies of
the Fusion 360 Gallery and 4 toy models (`data/models/README.md` lists them). This page runs a folder of
models with `run_models.py`, measures the time and memory they take, and covers the two options of
`main.py` that matter on larger inputs: the number of processes and the part of a file with several.

## A run

Both stages and the topology check on every model of `data/models`, with the default `--error_rel`
(0.001) and `--len_rel` (0.05):

```bash
--8<-- "docs/examples/shell/run_models_all.sh:all"
```

It writes each model's outputs to `out_models/<model>/`, and prints a line per model as it finishes:

```text
ok   00001105: forward 1.3 s, remesh 0.3 s, topology 0.8 s
ok   00001269: forward 141.9 s, remesh 202.0 s, topology 15.7 s
ok   00001630: forward 1.6 s, remesh 0.3 s, topology 0.6 s
...
ok   22832_731d3b9f: forward 14.1 s, remesh 25.3 s, topology 2.8 s
ok   Block_hole: forward 1.0 s, remesh 0.3 s, topology 0.6 s
...
35 of 35 models pass
```

All 35 pass, in 594 seconds (on Apple M3 Max, 16 cores, while other jobs ran on the machine). Six of the
ten minutes are one model, `00001269`. That run is too long for the documentation's tests; the same on
three of the models, in a folder of their own:

```bash
--8<-- "docs/examples/shell/larger_models.sh:folder"
```

`run_models.py` takes the folder of `.hdf5` files and the output folder (by default `data/models` and
`out_models`), and passes [`--error_rel`](../reference/run_models.md#error_rel) to `main.py` and
[`--len_rel`](../reference/run_models.md#len_rel) to `remesh.py`. The models run one after the other:
`main.py` already uses every CPU. It exits with status 1 if a model fails.

## Times and sizes

A line per model, from its `result.json`, `fused.pkl` and `remeshed_report.json`:

```python
--8<-- "docs/examples/python/models_table.py:table"
```

```bash
--8<-- "docs/examples/shell/run_models_all.sh:table"
```

The largest of the 35, by forward triangles:

| Model | Faces | Forward triangles | Forward stage | Peak memory | Remeshed triangles | Remeshing |
|---|---|---|---|---|---|---|
| 00001269 | 42 | 3,072,088 | 141.0 s | 7,514 MB | 1,722 | 179.1 s |
| 22832_731d3b9f | 372 | 289,778 | 13.8 s | 1,192 MB | 18,026 | 24.0 s |
| 00004095 | 68 | 104,240 | 6.0 s | 460 MB | 3,614 | 6.9 s |
| 20451_84d8b290 | 22 | 58,992 | 17.4 s | 451 MB | 4,280 | 3.7 s |
| 00006259 | 75 | 58,838 | 5.5 s | 326 MB | 2,734 | 2.8 s |
| 22162_439af02a | 147 | 55,956 | 7.1 s | 320 MB | 4,964 | 3.5 s |
| 20451_557fe5cd | 22 | 55,848 | 13.4 s | 391 MB | 4,182 | 3.6 s |
| 00007076 | 120 | 52,120 | 4.1 s | 323 MB | 4,850 | 3.0 s |

(The forward stage's time is `duration_s` of the run in `result.json`, without starting Python; the
remeshing's is `time_sec` of its report, without reading the input.) The other 27 models have fewer than
45,000 forward triangles, and take under 7 seconds in each stage.

The time and the memory go with the forward mesh's size, not with the number of faces: 22832_731d3b9f
has 372 faces and takes 14 seconds, 00001269 has 42 and takes 141. Of 00001269's 3,072,088 forward
triangles, 2,627,251 are in six of its faces, planar strips 1,600 long and 0.27 wide, in a model whose
bounding box diagonal is 9,344; the densest, face 13, has 535,400 triangles, and its neighbour of 4.9
million square units 61,174. Narrow faces like these are where the forward stage spends its time and
memory on this model.

The remeshed meshes are small at the default `--len_rel`: 0.05 of the diagonal is long next to the small
faces of these models, and the triangles there are thin. 44.3% of 22832_731d3b9f's remeshed triangles
and 52.8% of 00004095's have an angle under 30 degrees. On one model of `data/simple`,
[error and edge length](error-and-edge-length.md) measures how a lower `--len_rel` reduces them.

## Key settings

### Processes: `--workers`

`main.py` meshes the faces in parallel, in
[`--workers`](../reference/main.md#workers) processes (default: the CPUs it may use); `--workers 1` runs
serially. A part with fewer than 16 faces to mesh runs serially anyway. The output is the same:

```bash
--8<-- "docs/examples/shell/larger_models.sh:workers"
```

It prints `the same mesh`: the two `fused.pkl` files are identical, byte for byte. The forward stage's
time, on Apple M3 Max (16 cores), from the shell:

| Model | Faces | `--workers 1` | `--workers 4` | 16 (the default) |
|---|---|---|---|---|
| 00007076 | 120 | 8.8 s | 4.5 s | 4.5 s |
| 22162_439af02a | 147 | 10.6 s | 5.4 s | 5.3 s |
| 22832_731d3b9f | 372 | 57.2 s | | 13.3 s |

Reading the model, sampling its edges, the alignment and the fusion run in the main process, and a part
cannot finish before its slowest face; so more workers help most on models with many faces of similar
size. Each worker holds the model and the mesh of the face it works on. `peak_memory_mb` in
`result.json` is that of the largest single process (on 22832_731d3b9f, 1,229 MB with one worker and
1,169 MB with 16), not their sum: with N workers, up to N such processes run at once, so on a machine with
little memory, fewer workers use less.

### Several parts: `--part`

An ABS HDF5 file can hold several parts (solids), and `main.py` meshes one of them:
[`--part`](../reference/main.md#part) is its index, 0 by default. `data/simple/offset.hdf5` has eight;
part 3 has 6 faces and 20 edges:

```bash
--8<-- "docs/examples/shell/larger_models.sh:part"
```

Mesh each part into a folder of its own. `check_topology.py`, `get_distance.py` and `run_models.py` read
part 0 only: on part 3's output, `check_topology.py` compares the mesh with part 0's B-rep and reports a
mismatch. [Models with several parts](../getting-started/step-files.md#models-with-several-parts)
explains where parts come from and how to mesh all of them.

## Outputs

Each model's folder holds the outputs of both stages ([output files](../reference/outputs.md)), and the
output of each step, standard output and error together: `forward.log`, `remesh.log` and `topology.log`
([`run_models.py`](../reference/outputs.md#run-models)). A step runs only when the one before it passed;
a failed model's line names the log of the step that failed.

## Recipes and pitfalls

- **One slow model.** The line of each model shows which stage takes the time. For the forward stage,
  `result.json` has the time of each face: the slowest are usually long thin faces. A lower
  `--error_rel` makes every face finer, and the forward stage slower ([error and edge length](error-and-edge-length.md)).
- **Out of memory.** The peak memory is in `result.json` (`peak_memory_mb`). Use fewer `--workers`, or
  a larger `--error_rel`; a face whose mesh passes a million vertices is saved to
  [`oversized_patch_dumps/`](../reference/outputs.md#oversized-patch-dumps), so that it can be looked at.
- **A killed run.** `main.py --resume` keeps the faces already meshed
  ([the forward stage](forward-stage.md#checkpoints-resume)); `run_models.py` has no such option, and
  runs every model again.
- **The remeshing takes long.** It is serial by default: [`--threads`](../reference/remesh.md#threads)
  runs it in parallel. Avoid `--len_rel 0` and `--cleanup_angle` on large models
  ([the remeshing stage](remeshing-stage.md)).

## See also

- [Reference: `run_models.py`](../reference/run_models.md), [`main.py`](../reference/main.md)
- [Checking and measuring](checking-and-measuring.md): the evaluation scripts on a folder of outputs
- [The forward stage](forward-stage.md), [the remeshing stage](remeshing-stage.md)
