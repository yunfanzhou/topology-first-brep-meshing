# Tutorials

One tutorial per task: what it covers, a run, the settings that matter with what they change measured
on the models of `data`, the outputs, and the pitfalls. Every command and script on these pages is a
file in [`docs/examples`](https://github.com/yunfanzhou/topology-first-brep-meshing/tree/main/docs/examples)
that the documentation's tests run (`tests/test_docs_examples.py`).

| Tutorial | For |
|---|---|
| [From a STEP file to a mesh](step-to-mesh.md) | Meshing a CAD model of your own, from its STEP file |
| [The forward stage](forward-stage.md) | What `main.py` does, step by step; meshing one face; `result.json` |
| [Error and edge length](error-and-edge-length.md) | The forward stage's `--error_rel` and the remeshing's `--len_rel`, measured |
| [The remeshing stage](remeshing-stage.md) | What `remesh.py` keeps of the B-rep; `--len_rel 0`, `--cleanup_angle`, `--threads` |
| [Checking and measuring](checking-and-measuring.md) | The topology check, the distance to the CAD model and the triangles' angles |
| [Larger models](larger-models.md) | A folder of models with `run_models.py`; times and memory; `--workers` and `--part` |
| [Using the outputs](using-the-outputs.md) | Reading the meshes in Python, from triangles to B-rep faces, and exporting them |

Before the tutorials, [the first run](../getting-started/first-run.md) runs both stages on a box.
[Concepts](../concepts/index.md) explains the idea behind the two stages, and
[what the topology check guarantees](../concepts/topology.md). The options of every script are in the
[reference](../reference/index.md).

The times on these pages were measured on a laptop with an Apple M3 Max (16 cores, macOS); they vary
with the machine and with what else runs on it.
