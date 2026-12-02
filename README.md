# Topology-First B-Rep Meshing

[![CI](https://github.com/yunfanzhou/topology-first-brep-meshing/actions/workflows/ci.yml/badge.svg)](https://github.com/yunfanzhou/topology-first-brep-meshing/actions/workflows/ci.yml)
[![Docs](https://github.com/yunfanzhou/topology-first-brep-meshing/actions/workflows/docs.yml/badge.svg)](https://yunfanzhou.github.io/topology-first-brep-meshing/)

Triangle meshing of B-rep CAD models that keeps the model's topology: every B-rep face becomes a
patch of triangles, every B-rep edge a chain of mesh edges, and every B-rep vertex a mesh vertex.
The pipeline meshes each face in its parameter domain, traces the face's boundary edges into the
mesh, aligns the edges that adjacent faces share, and fuses the faces into one conforming mesh; it
then remeshes that mesh to a target edge length, keeping the patches, the chains and the vertices.
A check confirms that each mesh matches the B-rep's topology.

**Documentation, tutorials and examples: https://yunfanzhou.github.io/topology-first-brep-meshing/**

[![A CAD model meshed by the pipeline, from the gallery](https://yunfanzhou.github.io/topology-first-brep-meshing/gallery/assets/home/poster.png)](https://yunfanzhou.github.io/topology-first-brep-meshing/gallery/)

## What is in this repository

| Path | Contents |
|---|---|
| `main.py`, `initial_meshing.py`, `run_one_patch.py`, `fuse.py`, [`operations`](operations), [`utils`](utils), [`cad_io`](cad_io) | The forward stage: `main.py` runs it; [`utils/config.py`](utils/config.py) holds its settings |
| [`remeshing`](remeshing) | The remeshing stage, `remesh.py` |
| `check_topology.py` | The topology check of both stages' meshes |
| `run_models.py` | Both stages and the check on every model of a folder |
| `get_distance.py`, `get_metrics.py` | Evaluation: the distance to the CAD model, the quality of the triangles |
| [`data`](data) | Test models: 15 small ones in `data/simple`, 35 larger ones in `data/models` |
| [`tests`](tests) | Unit tests (`pytest tests`) |
| [`docs`](docs) | The documentation site and its tested examples |
| [`third_party`](third_party) | The licenses of the C++ tools the pipeline calls |

## The two stages

1. **Forward stage** (`main.py`, Python): meshes each face in its parameter domain with Mmg, to a
   target geometric error, traces the face's boundary edges into the mesh, aligns the shared edges
   of adjacent faces, and fuses all patches into one conforming mesh, `fused.pkl`.
2. **Remeshing stage** (`remeshing/remesh.py`): remeshes the fused mesh to a target edge length with
   wildmeshing-toolkit's isotropic remeshing, in memory, keeping patches, feature chains and
   corners; it writes `remeshed.vtu` and `remeshed_edges.vtu`.

## Quick start

```bash
pip install -r requirements.txt     # Python 3.11; see Installation below
python main.py data/simple/Box.hdf5 out/Box --error_rel 0.05
python remeshing/remesh.py out/Box --len_rel 0.05
python check_topology.py data/simple/Box.hdf5 out/Box
```

`--error_rel` is the forward stage's target geometric error (default 1e-3) and `--len_rel` the
remeshing's target edge length (default 0.05), both relative to the bounding box diagonal: two
different quantities, set independently. The check prints `topology OK` for each stage's mesh. The
[first run](https://yunfanzhou.github.io/topology-first-brep-meshing/getting-started/first-run/)
walks through it, and the
[reference](https://yunfanzhou.github.io/topology-first-brep-meshing/reference/) lists every option
and output file.

The inputs are CAD models in the ABS HDF5 format; a STEP file converts to it with a separate tool,
see [STEP files](https://yunfanzhou.github.io/topology-first-brep-meshing/getting-started/step-files/).

## Installation

Python 3.11: the models are read with [abs-hdf5](https://pypi.org/project/abs-hdf5/) 0.2.2, which
has packages only for Python 3.9 to 3.11.

```bash
pip install -r requirements.txt
```

pip builds two packages from source: a fork of pygeodesic, and wildmeshing-toolkit's `wildmeshing`
(the remeshing stage), at a pinned commit. They need git, a C++ compiler with C++20 library support
(the Xcode command-line tools 16.3 or newer on macOS, g++ or clang on Linux, Visual Studio on
Windows), and GMP on Linux (`apt install libgmp-dev`) and macOS (`brew install gmp`). The build of
`wildmeshing` takes several minutes and about 2.5 GB of memory per compile job. Mmg comes with the
mmgpy package. [Installation](https://yunfanzhou.github.io/topology-first-brep-meshing/getting-started/installation/)
has the details: the compilers that build it on macOS, Windows, and smaller machines.

## Test models

`data/simple` has 15 small models, on which CI runs both stages, the check and the evaluation
scripts on Linux, macOS and Windows. `data/models` has 35 larger ones: 27 from the ABC dataset, 4
assemblies from the Fusion 360 Gallery assembly dataset and 4 toy models (sources and sizes in
[`data/models/README.md`](data/models/README.md)). They are under their datasets' terms, not this
repository's license. `python run_models.py` runs both stages and the check on all of them; all 35
pass on macOS (arm64), in about 10 minutes together, most of it on `00001269`, whose forward mesh
has 3 million triangles.

## Citing

The pipeline is described in
[*Topology-First B-Rep Meshing*](https://cims.nyu.edu/gcl/papers/2026-brep-meshing.pdf), ACM
Transactions on Graphics (SIGGRAPH Asia 2026):

```bibtex
@article{zhou2026topology,
  title   = {Topology-First B-Rep Meshing},
  author  = {Zhou, YunFan and Zint, Daniel and Izadyar, Nafiseh and Tao, Michael
             and Panozzo, Daniele and Schneider, Teseo},
  journal = {ACM Transactions on Graphics},
  year    = {2026}
}
```

## License

MIT, see [`LICENSE`](LICENSE). The C++ tools the pipeline calls are third-party software under their
own licenses (Mmg is LGPL-3.0); see [`third_party/README.md`](third_party/README.md) and
[License](https://yunfanzhou.github.io/topology-first-brep-meshing/about/license/).
