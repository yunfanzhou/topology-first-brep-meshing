# First run

The Box of `data/simple` (6 faces, 12 edges, 8 vertices) through both stages and the topology check.
Run the commands from the repository root, after the [installation](installation.md).

## The forward stage

```bash
--8<-- "docs/examples/shell/first_run.sh:forward"
```

`main.py` meshes each face of the model in its parameter domain, traces the face's boundary edges into
that mesh, aligns the edges that neighbouring faces share, and fuses the faces into one mesh
([the forward stage](../tutorials/forward-stage.md) explains each step). It prints
`Data saved at: out/Box/fused.pkl`. The fused mesh has 764 vertices and 1,524 triangles; each of its
triangles belongs to one B-rep face, each B-rep edge is a chain of its edges, and each B-rep vertex one
of its vertices.

[`--error_rel`](../reference/main.md#error_rel) is the forward stage's target error, the mean distance of
the mesh from the curves and surfaces, relative to the bounding box diagonal (89.4 for the Box). The Box has only flat faces and
straight edges, so it gives the same mesh at the default, 0.001: the setting matters on curved faces
([error and edge length](../tutorials/error-and-edge-length.md)).

## The remeshing stage

```bash
--8<-- "docs/examples/shell/first_run.sh:remesh"
```

`remesh.py` remeshes `fused.pkl` with wildmeshing-toolkit's isotropic remeshing, towards edges of
[`--len_rel`](../reference/remesh.md#len_rel) times the bounding box diagonal (0.05 is the default:
4.47 on the Box), and keeps every face, chain and corner of the fused mesh
([the remeshing stage](../tutorials/remeshing-stage.md)). It logs the remeshing's passes, and ends with
`remeshed mesh written to .../out/Box/remeshed.vtu: 1516 triangles`. The remeshed mesh has 760
vertices; its edges are 4.49 long on average.

## The topology check

```bash
--8<-- "docs/examples/shell/first_run.sh:check"
```

```text
forward: topology OK
remeshed: topology OK
```

`check_topology.py` compares both meshes with the B-rep: every B-rep vertex is one mesh vertex, every
B-rep edge a chain of mesh edges between its two corners, and every face a patch bordered by the chains
of its own edges. It exits with status 1 if a check fails
([what the check guarantees](../concepts/topology.md)).

The three commands take 0.9, 0.2 and 0.5 seconds on a laptop (Apple M3 Max).

<div>
<brep-viewer example="first_run"></brep-viewer>
</div>

The CAD model's own triangles (the ones the ABS HDF5 file stores for display), the forward stage's mesh
and the remeshed mesh, a color per B-rep face, the B-rep edges as lines and the B-rep vertices as points:
drag to rotate, scroll to zoom.

## What it wrote

```text
out/Box/
    fused.pkl              the forward stage's mesh: triangles, faces, chains, corners
    result.json            the forward stage's log: status and time of each face
    checkpoints/           the forward stage's intermediate results, for --resume
    remeshed.vtu           the remeshed triangles, with the B-rep face of each
    remeshed_edges.vtu     the chains of the remeshed mesh, with the B-rep edge of each segment
    remeshed_report.json   the remeshing's statistics
```

[Output files](../reference/outputs.md) describes each file; [using the outputs](../tutorials/using-the-outputs.md)
reads them in Python. ParaView opens the `.vtu` files: color by `patch_id` for the faces and by `edge_id`
for the chains.

## Next

- [The forward stage](../tutorials/forward-stage.md): what each step does, and the files it writes.
- [Error and edge length](../tutorials/error-and-edge-length.md): the two settings and what they change.
- [STEP files and the ABS HDF5 format](step-files.md): meshing your own models.
