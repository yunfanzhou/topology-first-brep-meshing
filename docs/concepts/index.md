# Concepts

A B-rep (boundary representation) describes a solid in two parts. Its topology is a set of faces, edges
and vertices, and how they connect: a face is bounded by loops of edges, an edge joins two vertices
(or one, for a closed edge) and lies between the faces that use it. Its geometry gives each face a
surface, trimmed by curves in the surface's parameter domain, each edge a curve and each vertex a
point. The geometry of a CAD file is approximate: a face's trimming curves and the edge's 3D curve
agree only within a tolerance, surfaces have seams and points where their parameterization collapses
(a cone's apex, a sphere's poles).

A mesh made face by face from the geometry alone can lose the topology: two faces whose meshes do not
meet along their edge, an edge that ends up split or merged with another, a vertex that disappears.
This pipeline makes the topology the fixed part: the mesh has, by construction, one patch of triangles
per B-rep face, one chain of mesh edges per B-rep edge and one mesh vertex per B-rep vertex, connected
as the B-rep's are; the geometry is approximated within that structure. Every step keeps the
structure, and [`check_topology.py`](../reference/check_topology.md) checks it on the result.

The approach is that of the paper Zhou, Zint, Izadyar, Tao, Panozzo and Schneider,
[Topology-First B-Rep Meshing](https://cims.nyu.edu/gcl/papers/2026-brep-meshing.pdf), ACM Transactions
on Graphics (SIGGRAPH Asia), 2026 ([citing](../about/citing.md)).

## The two stages

| Stage | Script | Input | Output | What it keeps of the topology |
|---|---|---|---|---|
| Forward | `main.py` | the B-rep (ABS HDF5) | `fused.pkl` | builds it: patches cut out by their traced edges, the two sides of every edge aligned and fused |
| Remeshing | `remeshing/remesh.py` | `fused.pkl` | `remeshed.vtu`, `remeshed_edges.vtu` | keeps it: face ids as a triangle field, chains as feature curves, vertices fixed |

**The forward stage** builds the structure. Each B-rep edge becomes one polyline, used by every face
along the edge, with its ends on the B-rep vertices. Each face is meshed in its own parameter domain,
a rectangle in the plane, with a metric from its surface, so that faces of every surface type are meshed
the same way. The face's loops
of edges are traced into that mesh as paths of mesh edges along the polylines, and cut the face out: the
patch's boundary is its own edges, by construction. Then the faces along each edge are given the same
vertices on it, and fused into one mesh where neighbouring patches share their chains. The forward
mesh's triangles follow the parameter domains and the traced paths: they are fine near the edges and
often thin. [The forward stage](../tutorials/forward-stage.md) goes through the steps.

**The remeshing stage** improves the triangles without touching the structure. wildmeshing-toolkit's
isotropic remeshing moves, splits, collapses and swaps the triangles towards a uniform edge length, with
three constraints: a triangle keeps the face id of the triangle it comes from, a chain stays a chain (its
vertices move only along it, its edges are never swapped), and the B-rep vertices do not move. An
envelope around the forward mesh holds the surface. [The remeshing stage](../tutorials/remeshing-stage.md)
describes it.

The two stages have separate settings: the forward stage a target error, the remeshing a target edge
length ([error and edge length](../tutorials/error-and-edge-length.md)).

## The pages

| Page | What it explains |
|---|---|
| [What the topology check guarantees](topology.md) | What `check_topology.py` checks, what follows from it, and what it does not check |

## Where the concepts live in the code

| Concept | Code |
|---|---|
| The edges' polylines | `create_feature_edge_geometry_data` in `initial_meshing.py`; `refine_edge_mesh` in `operations/remesh_background.py` |
| A face meshed in its parameter domain | `run_initial_meshing_for_face` in `initial_meshing.py`; Mmg in `operations/remesh_background.py`; the edges inserted in `operations/embed_geodesic.py` |
| Seams and collapsed sides of the domain | `operations/stitch.py`; `align_seam_edges_from_tags` in `operations/align.py`; `stitch_singularity_fans_3d` in `operations/remesh_background.py` |
| Tracing the loops, cutting the patch out | `local_step_one_patch` in `run_one_patch.py`; `operations/trace.py`, `operations/extract.py` |
| Snapping the chains onto the polylines | `operations/snapping.py` |
| Aligning the sides of each edge | `align_adjacent_patches` in `operations/align.py` |
| Fusing | `fuse_meshing` in `fuse.py` |
| The remeshing and its constraints | `remeshing/remesh.py`, wildmeshing-toolkit's `isotropic_remeshing` |
| The topology check | `check_topology.py` |

To use the pipeline, start from the [first run](../getting-started/first-run.md) and the
[tutorials](../tutorials/index.md).
