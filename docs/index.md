# Topology-First B-Rep Meshing

Triangle meshing of B-rep CAD models that keeps the model's topology.

<div><brep-viewer example="home"></brep-viewer></div>

The pipeline turns a B-rep CAD model, read from the ABS HDF5 format, into a triangle mesh with the
model's topology: every face of the B-rep becomes a patch of triangles, every edge a chain of mesh
edges, and every vertex a mesh vertex. It meshes each face in its parameter domain, traces the
face's boundary edges into the mesh, aligns the edges that adjacent faces share, and fuses the
faces into one conforming mesh; it then remeshes that mesh to a target edge length, keeping the
patches, the chains and the vertices. A check confirms that a mesh matches the B-rep's topology,
and two scripts measure the distance to the model and the quality of the triangles.

## The two stages

1. **The forward stage**, [`main.py`](reference/main.md), in Python: meshes the faces, in
   parallel, to a target geometric error ([`--error_rel`](reference/main.md#error_rel)), traces and
   aligns their edges, and writes the fused mesh with its face, edge and vertex ids,
   [`fused.pkl`](reference/outputs.md#fused-pkl). It runs Mmg to mesh the faces.
2. **The remeshing stage**, [`remeshing/remesh.py`](reference/remesh.md): remeshes the fused mesh to
   a target edge length ([`--len_rel`](reference/remesh.md#len_rel)) with wildmeshing-toolkit's
   isotropic remeshing, in memory, and writes
   [`remeshed.vtu`](reference/outputs.md#remeshed-vtu) and
   [`remeshed_edges.vtu`](reference/outputs.md#remeshed-edges-vtu).

[`check_topology.py`](reference/check_topology.md) checks the output of either stage against the
model.

## Where to go

- **[Installation](getting-started/installation.md)**: Python 3.11, `requirements.txt`, and the
  build of the remeshing package.
- **[First run](getting-started/first-run.md)**: a small model through both stages and the check.
- **[STEP files and the ABS HDF5 format](getting-started/step-files.md)**: the input format, and
  how to convert a STEP file to it.
- **[Tutorials](tutorials/index.md)**: each stage and its settings, checking and measuring the
  results, larger models, and reading the outputs.
- **[Gallery](gallery/index.md)**: the pipeline's results, interactive.
- **[Reference](reference/index.md)**: every option of every script, the output files, and the
  settings.
- **[Concepts](concepts/index.md)**: what the topology check guarantees.

The pipeline is described in *Topology-First B-Rep Meshing*, by YunFan Zhou, Daniel Zint, Nafiseh
Izadyar, Michael Tao, Daniele Panozzo and Teseo Schneider (ACM Transactions on Graphics, SIGGRAPH
Asia 2026): see [Citing](about/citing.md). The code is [MIT licensed](about/license.md).
