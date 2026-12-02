# Using the outputs

Both stages write meshes that carry the B-rep: the forward stage's `fused.pkl` and the remeshing stage's
`remeshed.vtu` and `remeshed_edges.vtu` say which B-rep face each triangle belongs to, which mesh edges
make up each B-rep edge, and which mesh vertex each B-rep vertex is. This page reads them in Python, with
NumPy, meshio and pickle only, and writes them in other formats.

## A run

The script `docs/examples/python/read_outputs.py` reads the Box's outputs of
[the first run](../getting-started/first-run.md); run it from the repository root after that run. Its
three parts follow.

## The forward stage's mesh: `fused.pkl`

```python
--8<-- "docs/examples/python/read_outputs.py:fused"
```

```text
forward: 764 vertices, 1524 triangles, 6 faces, 12 edges, 8 vertices of the B-rep
triangles of face 0: 165
edge 0: 11 mesh vertices, from 93 to 70
B-rep vertex 0 is mesh vertex 93 at [30.37007339  3.55434231  0.        ]
```

`fused.pkl` is a pickled tuple of five entries ([`fused.pkl`](../reference/outputs.md#fused-pkl)):

- `V`, `F`: the vertices and the triangles, as lists; `numpy.asarray` makes them arrays.
- `patch_to_fids`: B-rep face id → the indices of its triangles in `F`. Every triangle is in exactly one
  face; the loop above turns it into a face id per triangle.
- `feature_edge_id_to_vids`: B-rep edge id → its chain, the indices of its vertices in order, from one of
  its corners' vertices to the other's. A closed edge (a full circle) starts and ends at the same vertex;
  an edge of zero length is a chain of one vertex, its corner's.
- `corner_id_to_vids`: B-rep vertex id → the index of its mesh vertex.

Reading it needs NumPy only: the pickle holds lists, dictionaries and NumPy arrays, none of the
pipeline's classes (unlike the files in `checkpoints/`).

## The remeshed mesh: `remeshed.vtu` and `remeshed_edges.vtu`

```python
--8<-- "docs/examples/python/read_outputs.py:remeshed"
```

```text
remeshed: 760 vertices, 1516 triangles
triangles of face 0: 150
edge 0: 14 mesh vertices, from B-rep vertex 1 to 0
B-rep vertex 0 is mesh vertex 49 at [30.37007339  3.55434231  0.        ]
```

The two files share their vertices ([`remeshed.vtu`](../reference/outputs.md#remeshed-vtu),
[`remeshed_edges.vtu`](../reference/outputs.md#remeshed-edges-vtu)):

- the triangles of `remeshed.vtu` have the cell field `patch_id`, the B-rep face of each;
- its vertices have the point field `vertex_id`, the B-rep vertex of each, -1 for the others;
- the segments (`line` cells) of `remeshed_edges.vtu` have the cell field `edge_id`, the B-rep edge of
  each. They are not in chain order: `chain` above orders them, starting from an end, or for a closed
  edge from its corner. An edge of zero length has no segment, only its corner's vertex.

The vertex numbering is the remeshing's own: vertex 93 of `fused.pkl` and vertex 49 of `remeshed.vtu`
are the same B-rep vertex, at the same position. Match the two meshes by the B-rep ids, not by indices.

## From the mesh to the B-rep

The ids in both outputs are the B-rep's own, as abs-hdf5 numbers them in the model's part: a face id is
a `face.id` of `part.Solid.faces`, an edge id an `edge.id` of `part.Solid.edges`, a vertex id the
`edge.start_vertex` or `edge.end_vertex` of its edges. With them, each triangle can be traced to the
surface it approximates, and each chain to its curve, its two vertices and the faces on either side.

A chain runs from one of its edge's vertices to the other, but not always from the edge's
`start_vertex`: in `fused.pkl` of Cylinder_Hole_Fillet, 10 of the 12 chains do, and 2 run the other
way. Compare the chain's first vertex with the corners' vertices to orient it.

## Exporting

Formats without per-triangle fields (OBJ, STL) lose the faces; one file per face keeps them apart. Gmsh's
format keeps them as physical groups:

```python
--8<-- "docs/examples/python/read_outputs.py:export"
```

It prints `wrote 6 faces to out/Box/faces and out/Box/remeshed.msh`. Each `face_<id>.obj` holds a face's
triangles, on its own vertices: the vertices of a chain are repeated in the files of the faces on its two
sides. In `remeshed.msh`, the physical group of a triangle is its face id plus one, since Gmsh numbers
groups from 1. meshio writes any of its other formats the same way, with the fields that the format
holds.

ParaView opens the `.vtu` files as they are: color `remeshed.vtu` by `patch_id`, and
`remeshed_edges.vtu` by `edge_id`.

## Recipes and pitfalls

- **Indices differ between the stages.** `fused.pkl` and `remeshed.vtu` number their vertices and
  triangles independently. Only the B-rep ids carry over.
- **Unordered segments.** Order the segments of `remeshed_edges.vtu` before walking an edge, as `chain`
  does, or as `check_topology.py` does in `ordered_chain`.
- **Zero-length edges.** Such an edge has no segment in `remeshed_edges.vtu` and a one-vertex chain in
  `fused.pkl`; code that expects two ends per edge has to allow for it.
- **`remeshed_edges.vtu` alone.** It holds every vertex of the remeshed mesh, not only those of the
  chains: read the triangles from `remeshed.vtu`.

## See also

- [Output files](../reference/outputs.md): every field of every file
- [The forward stage](forward-stage.md), [the remeshing stage](remeshing-stage.md)
- [What the topology check guarantees](../concepts/topology.md): what holds of the faces, chains and
  corners
