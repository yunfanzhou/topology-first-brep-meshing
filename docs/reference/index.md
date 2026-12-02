# Reference

The pipeline runs as command-line scripts, from the root of the repository. Each script's page
lists every argument and option, with its type, default and help text; the pages are generated
from the scripts' argument parsers on every build of this site, so they match `--help`.

| Script | What it does | Reads | Writes |
|---|---|---|---|
| [`main.py`](main.md) | The forward stage: meshes every face of a B-rep in its parameter domain, traces the face's edges into the mesh, aligns the shared edges of adjacent faces, and fuses the faces into one mesh | a model, `.hdf5` | `fused.pkl`, `result.json` |
| [`remeshing/remesh.py`](remesh.md) | The remeshing stage: remeshes the fused mesh to a target edge length, keeping the faces, edges and vertices of the B-rep | `fused.pkl` | `remeshed.vtu`, `remeshed_edges.vtu`, `remeshed_report.json` |
| [`check_topology.py`](check_topology.md) | Checks that the meshes match the B-rep's topology; exits with status 1 if one does not | a model, `fused.pkl`, `remeshed.vtu` | nothing; prints the result |
| [`run_models.py`](run_models.md) | Runs both stages and the check on every model of a folder | a folder of models | the outputs of each model, and logs |
| [`get_distance.py`](get_distance.md) | The distance from the B-rep to the remeshed mesh | models, `remeshed.vtu` | a CSV file |
| [`get_metrics.py`](get_metrics.md) | The quality of the remeshed triangles: smallest angle and radius ratio | `remeshed.vtu` | two CSV files |

The other pages:

- [Output files](outputs.md): every file the scripts write, field by field.
- [Settings](config.md): the settings in `utils/config.py`, and those fixed in the code.

Each argument and option has an anchor named after it, without the dashes (its `dest`):
[`main.md#error_rel`](main.md#error_rel) is `main.py --error_rel`,
[`remesh.md#len_rel`](remesh.md#len_rel) is `remesh.py --len_rel`.
