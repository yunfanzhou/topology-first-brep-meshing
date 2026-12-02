# What the topology check guarantees

`check_topology.py` compares a mesh with the B-rep it was made from. This page says exactly what it
compares, read from its code: what a mesh that passes is known to have, and what passing does not
establish. [Checking and measuring](../tutorials/checking-and-measuring.md#the-topology-check) runs it,
and shows a failure.

## What it reads

**The B-rep**: the first part (part 0) of the model file, read with abs-hdf5. From each half-edge of
each loop of each face, it records the edge's two vertices (`start_vertex`, `end_vertex`), the faces
that use the edge, and the edges at each vertex. Two half-edges of one edge that disagree on its
vertices stop the check (`Input: edge <id> has inconsistent corners.`).

**The mesh**, as four maps: the triangles; the face id of each triangle (the *patches*); the chain of
each B-rep edge, a list of mesh vertices; and the mesh vertex of each B-rep vertex (the *corners*).

- From `fused.pkl`, the four entries after the vertices, as they are.
- From `remeshed.vtu` and `remeshed_edges.vtu`: the triangles and their `patch_id`; the corners from
  `vertex_id`; and each edge's chain from its segments (`edge_id`), put in order from an end, or from a
  corner for a closed edge. Ordering fails, and so does the check, when a vertex has more than two
  segments of the edge (the chain branches), when the segments do not form one path, or when a closed
  chain has no corner on it. An edge of zero length has no segment: its chain is taken from `fused.pkl`
  in the same folder, as its corner's vertex.

## What it checks

In this order, stopping at the first failure of each mesh:

1. **Every B-rep vertex has a mesh vertex.** Every vertex of an edge of the B-rep is in the corner map.
2. **The corners.** For each B-rep vertex in the map: it has edges in the B-rep; each of its edges has
   a chain; its mesh vertex is the first or the last vertex of each of those chains. No two B-rep
   vertices have the same mesh vertex.
3. **The edges.** Every B-rep edge has a chain, and both ends of the chain are mesh vertices of the
   edge's own B-rep vertices.
4. **The faces.** Every B-rep face is in the patch map. For every pair of consecutive vertices of every
   chain (a *segment*), the set of patches of the triangles that have that segment as an edge is exactly
   the set of B-rep faces that use the edge. Every triangle that has a segment of an edge's chain as one
   of its edges belongs to one of that edge's faces.

It prints `<mesh>: topology OK` or `<mesh>: topology FAILED: <the first mismatch>` for each of the
forward and the remeshed mesh, and exits with status 1 if one failed
([its output](../reference/outputs.md#check-topology)).

## What a mesh that passes has

- **One mesh vertex per B-rep vertex**, distinct for distinct B-rep vertices, at which the chains of all
  of that vertex's edges end.
- **One chain per B-rep edge, a path of mesh edges** from the mesh vertex of one of its B-rep vertices to
  that of the other (or back to the same one, for a closed edge). Consecutive chain vertices are joined
  by a mesh edge: a segment that is not an edge of a triangle has no patches around it, which is not the
  set of the edge's faces. For the remeshed mesh, the chain does not branch.
- **Patches that meet the chains as the faces meet the edges.** Along every segment of an edge's chain,
  the triangles on it belong to the faces that use the edge and to no other, and each of those faces has
  a triangle there: on an edge between two faces, the segment lies between the two patches; on a seam
  edge, used twice by one face, inside that face's patch. No triangle touches the chain of an edge that
  is not one of its face's.

Together: the B-rep's vertices, edges and faces are all in the mesh, and every place where the B-rep
says two faces meet along an edge, their patches meet along that edge's chain.

## What it does not check

- **Positions.** No vertex position is compared with the B-rep. A copy of the Box's `fused.pkl` with a
  B-rep vertex's mesh vertex moved 50 units away passes. How far the mesh is from the CAD model is
  measured by [`get_distance.py`](../tutorials/checking-and-measuring.md#the-distance-get_distancepy).
- **Patch boundaries away from the chains.** Only the mesh edges on chains are looked at. A copy of the
  Box's `fused.pkl` with one triangle in the middle of face 0 (none of its vertices on a chain) moved to
  face 1 passes, although face 1 is then two pieces and meets face 0 away from any edge. So the check
  does not establish that a patch is connected, that it is a disk or has the face's number of holes, or
  that patches meet only along chains. Nor that every triangle is in a patch, or that every patch is a
  B-rep face, for triangles away from the chains.
- **The inside of the chains.** It checks the ends of each chain, not its inner vertices: a chain that
  passed through another B-rep vertex's mesh vertex, or crossed another chain, would not be reported.
- **Orientation.** A copy with one triangle's vertex order reversed passes.
- **Mesh quality and validity.** Degenerate or thin triangles, non-manifold edges away from the chains,
  self-intersections: [`get_metrics.py`](../tutorials/checking-and-measuring.md#the-triangles-get_metricspy)
  measures the angles, and the remeshing's report counts non-manifold edges and vertices.
- **Other parts.** Only part 0 of the file: the output of `main.py --part 1` or higher is compared with
  the wrong B-rep.

The three copies of the Box above were made by changing the `fused.pkl` of
[the first run](../getting-started/first-run.md) in Python, as in
[the failing example](../tutorials/checking-and-measuring.md#a-failing-check); the check printed
`forward: topology OK` for each.

## See also

- [Reference: `check_topology.py`](../reference/check_topology.md)
- [Checking and measuring](../tutorials/checking-and-measuring.md)
- [Using the outputs](../tutorials/using-the-outputs.md): the same maps, read in Python
