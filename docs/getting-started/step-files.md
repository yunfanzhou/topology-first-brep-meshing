# STEP files and the ABS HDF5 format

The pipeline reads B-rep models in the ABS HDF5 format, with
[abs-hdf5](https://pypi.org/project/abs-hdf5/) 0.2.2. CAD systems export STEP files;
[cadmesh](https://github.com/better-step/cadmesh) converts STEP files to ABS HDF5. This page describes
what an ABS HDF5 file holds and what the pipeline reads from it, installs and runs the converter, and
explains how a STEP file with several bodies becomes several parts. The tutorial
[From a STEP file to a mesh](../tutorials/step-to-mesh.md) runs the whole pipeline on a converted model.

## What an ABS HDF5 file holds

An ABS HDF5 file has a group `parts`, whose attribute `version` is `"2.0"`, and in it a group per part,
`part_001`, `part_002`, and so on. A part is one shape of the STEP file (see
[Models with several parts](#models-with-several-parts)). Each part has three groups:

`geometry`
:   - `surfaces`: one per face, its type (`Plane`, `Cylinder`, `Cone`, `Sphere`, `Torus`, `BSpline`,
      `Extrusion`, `Revolution`, `Offset` or `Other`), its parameters, and `trim_domain`, the rectangle
      of the parameter domain that holds the face.
    - `3dcurves`: one per edge, its type (`Line`, `Circle`, `Ellipse`, `BSpline` or `Other`), its
      parameters and `interval`, the edge's parameter range.
    - `2dcurves`: one per half-edge, the edge drawn in the parameter domain of the face it bounds.
    - `vertices`: the positions of the B-rep vertices; `bbox`: the part's bounding box.

`topology`
:   - `solids`, made of `shells`, made of `faces`.
    - `faces`: each names its surface, its `surface_orientation` (whether the face's normal is the
      surface's), its `loops` and its `outer_loop`, its parameter bounds (`exact_domain`) and its
      singular points (`singularities`: where the surface collapses to a point, such as a cone's apex).
    - `loops`: each a closed sequence of half-edges.
    - `halfedges`: each names its edge, its 2D curve, its orientation with respect to the edge, and its
      mate, the half-edge of the same edge in the neighbouring face.
    - `edges`: each names its 3D curve and its start and end vertex.

`mesh`
:   A triangle mesh per face (`points`, `triangle`), made by OpenCASCADE when the file is converted,
    with a deflection of 1/1000 of the largest side of the bounding box.

`docs/examples/shell/step_inspect.sh` reads the converted model of the tutorial, `data/step/00004286.hdf5`,
with abs-hdf5 and counts what it holds:

```bash
--8<-- "docs/examples/shell/step_inspect.sh:inspect"
```

```text
1 part(s)
part 0: 1 solid(s), 1 shell(s), 75 faces, 89 loops, 438 half-edges, 219 edges, 144 vertices
  surfaces: Cylinder 30, Plane 20, BSpline 8, Cone 8, Torus 7, Extrusion 2
  curves: BSpline 80, Circle 74, Line 52, Ellipse 13
  meshes: 7341 triangles
```

Every edge has two half-edges here (438 = 2 × 219): the solid is closed. The 75 faces have 89 loops: 7
faces have holes, 14 inner loops in all.

## What the pipeline reads

[`main.py`](../reference/main.md) reads one part, [`--part`](../reference/main.md#part) (part 0 by
default), and meshes every face of it, whatever solid or shell the face belongs to. From the file it uses:

- **the surfaces**: it evaluates each face's surface (points and derivatives at parameter values), starts
  the face's mesh from a grid of its `trim_domain`, takes the periodicity of cylinders, cones, spheres,
  tori and surfaces of revolution from their type, and handles the face's singular points;
- **the 3D curves**: it samples each edge's curve into a polyline, finer where the curve bends, to the
  target error, and snaps the polyline's ends to the edge's two vertices;
- **the topology**: faces, loops, half-edges with their orientation, edges with their vertices, and each
  face's `surface_orientation`;
- **the bounding box**: [`--error_rel`](../reference/main.md#error_rel) and
  [`--len_rel`](../reference/remesh.md#len_rel) are fractions of its diagonal.

It does not read the meshes, nor the 2D curves. abs-hdf5 turns the 2D curves into trimming polygons when
it reads a file, and [`get_distance.py`](../reference/get_distance.md) uses those to keep the points it
samples on a face inside the face. [`check_topology.py`](../reference/check_topology.md) reads the
topology of part 0. The viewer's `cad` view shows the file's meshes.

## Installing the converter

cadmesh is the Python package `steptohdf5` (version 0.2.8), under the GPL-3.0 license. It is built on
pythonocc-core, the Python bindings of OpenCASCADE, which comes from conda-forge only: PyPI has no
package of it. For these two reasons it is not in `requirements.txt`. Install it in an environment of its
own, apart from the pipeline's ([Installation](installation.md)); the ABS HDF5 files are all that passes
from one to the other.

With [micromamba](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html)
(`conda` and `mamba` take the same arguments):

```bash
--8<-- "docs/examples/shell/step_install.sh:install"
```

This makes an environment `cadmesh` with Python 3.12 and pythonocc-core 8.0.1.2 from conda-forge, and
installs cadmesh from GitHub at a pinned commit (`350d12c`, version 0.2.8), the one
`data/step/00004286.hdf5` was converted with. `--no-deps` keeps pip from installing libigl, which
steptohdf5 lists as a dependency but does not import, and from replacing the conda packages. The
conversion depends on the version of OpenCASCADE: keep the version of pythonocc-core to get the same
files. The environment took 52 seconds to create on a laptop, most of it downloading pythonocc-core and
OpenCASCADE.

The command `steptohdf5` has four options:

```bash
--8<-- "docs/examples/shell/step_install.sh:help"
```

```text
usage: steptohdf5 [-h] [--input INPUT] [--output OUTPUT] [--log LOG]
                  [--hdf5_file HDF5_FILE]

Process STEP files in a directory.

options:
  -h, --help            show this help message and exit
  --input INPUT         Path to the text file with the list of STEP files.
  --output OUTPUT       Path to the directory where results will be saved.
  --log LOG             Path to the directory where logs will be saved.
  --hdf5_file HDF5_FILE
                        Path to the HDF5 file where results will be saved.
```

`--hdf5_file` is read but not used.

### The Docker image

cadmesh also comes as a Docker image, `itsmechandu/steptohdf5`, for amd64 and arm64. Its tag `0.2.8` is
built from cadmesh's tag `v0.2.8`, whose command line is the one above; the image's entry point is
`steptohdf5`. From the repository root, with the list file of [Converting](#converting):

```bash
--8<-- "docs/examples/shell/step_docker.sh:docker"
```

`-v` mounts the current directory into the container; `--user` makes the files it writes yours. cadmesh's
README shows `steptohdf5 --list input.txt -o hdf5 -l logs -j 4` for the image: the command has none of
these options and stops with `steptohdf5: error: unrecognized arguments`.

## Converting

`steptohdf5` reads a list file, with one STEP file per line (relative paths are relative to the directory
the command runs in), and converts the files four at a time. `docs/examples/shell/step_convert.sh` lists
the STEP files of `data/step/` and converts them:

```bash
--8<-- "docs/examples/shell/step_convert.sh:list"
--8<-- "docs/examples/shell/step_convert.sh:convert"
```

```text
Successful conversions: [PosixPath('data/step/00004286.step')]
Failed conversions: []
```

It takes 2.4 seconds for this file (0.6 MB of STEP, 75 faces); the STEP files of the 27 ABC models of
`data/models`, of 1 to 268 faces, took 8.8 seconds together. What it writes:

- **the HDF5 files**, under `--output`, in a path that keeps the names of the two directories that hold
  the STEP file: `data/step/00004286.step` becomes `out/step/hdf5/data/step/00004286.hdf5`. A file listed
  without a directory becomes `<output>/<name>.hdf5`.
- **two lists next to the list file**, named after it: `out/step/input.txtsuccess.txt`, the files
  converted, and `out/step/input.txtfailed.txt`, a line per failed file with the error.
- **no log**: the `--log` directory is made but stays empty, as the converter's logging is switched off
  in its code.

The command exits with status 0 even when files fail: read `input.txtfailed.txt`. Its messages say little:

| Cause | Line in `input.txtfailed.txt` |
|---|---|
| the file does not exist | `(PosixPath('missing.step'), '')` |
| OpenCASCADE cannot read it | `(PosixPath('broken.step'), "cannot access local variable 'shapes' where it is not associated with a value")`, with OpenCASCADE's own error on the output |

A shape of the file that fails to convert is left out, with a line `Error: ...` on the output, and the
file still counts as converted, with one part fewer. None of the 46 ABC STEP files converted for this
page failed.

Converting a file twice on the same machine gives the same file, byte for byte. On another machine the
topology, surfaces, 3D curves and vertices are the same, but some 2D curves are not: the ABC STEP files
hold no 2D curves, so OpenCASCADE computes them by projecting the edges onto the faces when it reads the
file, and a few come out as a line on one machine and as a B-spline on another. The meshes differ too.
`.github/workflows/step.yml` converts `data/step/00004286.step` on Linux whenever `data/step/` or the
examples of this page change, and checks the result against the vendored file on these terms.

## Inspecting the result

`step_inspect.sh` ([above](#what-an-abs-hdf5-file-holds)) reads any converted file: change its path.
`read_parts` returns the parts, each with `Solid.faces`, `Solid.edges`, `Solid.halfedges`,
`Solid.loops`, `Solid.shells`, `Solid.solids` and `vertices`; `read_meshes` the meshes of the faces.
Check the number of parts and their faces before meshing a model: part 0 is what the pipeline meshes by
default.

## The 2.0 and 3.0 layouts

cadmesh writes the layout 2.0: the attribute `version` of `parts` is `"2.0"`, and every surface, curve and
topological entity is a group of its own (`topology/faces/000`, `topology/faces/001`, ...). All 50 models
in `data/` have this layout.

cadmesh's `scripts/convert_new_format.py` rewrites a copy of a file in the layout 3.0: each kind of entity
becomes one flat array with an index array (`topology/faces` and `topology/face_index`, ...), and the
meshes become float32 arrays. The script takes the option `--path` and writes `<model>.hdf5_new.hdf5`
(cadmesh's README says `--input` and `<model>_new.hdf5`).

The pipeline cannot read the layout 3.0. abs-hdf5 0.2.2 stops on a 3.0 file of `data/simple/Box.hdf5`,
and so does `main.py`:

```text
AttributeError: 'Dataset' object has no attribute 'values'
```

abs-hdf5 1.0.0 reads both layouts (the same faces, edges and surface points from the 2.0 and the 3.0 file
of `Box.hdf5` and `Cylinder_Hole.hdf5`), but the pipeline uses the API of 0.2, which 1.0 changed. Keep
the files in the layout 2.0.

## Models with several parts

cadmesh makes a part of each shape that OpenCASCADE's STEP reader returns for the file, one per root of
the file, in the file's order:

- **A body per product.** In the ABC dataset, a model of several bodies has one product per body and no
  assembly, so each body is a root and becomes a part. `data/models/00004066.hdf5` is such a model: its
  STEP file has three products, "Mast 2", "Mast" and "Base", and the file three parts, of 4, 4 and 14
  faces. Of the 6,204 STEP files of 50 kB to 2 MB in the dataset's first chunk, 2,775 have more than one
  product.
- **Surface bodies** become parts too, with a shell and no solid. In ABC model 00005740, part 0 is one
  planar face and the solid is part 1: the part to mesh is not always part 0.
- **A root that holds several solids**, such as an assembly, becomes one part with several solids. A STEP
  file that OpenCASCADE writes from a box and a cylinder (an assembly of two products) converts to one
  part with 2 solids and 9 faces; the Fusion 360 Gallery assemblies in `data/models` hold 2
  (`20451_557fe5cd`, `20451_84d8b290`) and 34 (`22832_731d3b9f`) solids in their one part.

12 of the 50 models in `data/` have several parts:

| Model | Parts | Faces per part |
|---|---|---|
| `data/simple/Ellipse.hdf5` | 2 | 1, 6 |
| `data/simple/offset.hdf5` | 8 | 2, 2, 1, 6, 26, 18, 20, 1 |
| `data/models/00001105.hdf5` | 2 | 8, 66 |
| `data/models/00003039.hdf5` | 13 | 62, 1, 1, 1, 1, 1, 1, 4, 80, 4, 12, 15, 18 |
| `data/models/00004066.hdf5` | 3 | 4, 4, 14 |
| `data/models/00005122.hdf5` | 3 | 38, 180, 50 |
| `data/models/00006254.hdf5` | 2 | 54, 54 |
| `data/models/00007345.hdf5` | 2 | 3, 28 |
| `data/models/00007924.hdf5` | 5 | 28, 6, 18, 4, 40 |
| `data/models/00008818.hdf5` | 3 | 25, 54, 75 |
| `data/models/00009002.hdf5` | 2 | 6, 38 |
| `data/models/00009839.hdf5` | 2 | 16, 62 |

`main.py` meshes one part, [`--part`](../reference/main.md#part), 0 by default: every face of that part,
all its solids and shells, into one mesh. The other scripts read part 0:
[`run_models.py`](../reference/run_models.md) runs `main.py` without `--part`, so it meshes part 0 of each
model; `get_distance.py` samples part 0; `check_topology.py` checks against the topology of part 0 and has
no option for another part.

To mesh every part, run both stages once per part, each into an output directory of its own.
`docs/examples/shell/step_parts.sh` counts the parts of `00004066.hdf5` (3) and meshes them:

```bash
--8<-- "docs/examples/shell/step_parts.sh:count"
--8<-- "docs/examples/shell/step_parts.sh:parts"
```

The three parts take 7 seconds together and give remeshed meshes of 1,056, 1,046 and 1,432 triangles in
`out/00004066/part_0`, `part_1` and `part_2`. The meshes are separate: the pipeline does not merge parts.

The topology check applies to part 0 only:

```bash
--8<-- "docs/examples/shell/step_parts.sh:check"
```

```text
forward: topology OK
remeshed: topology OK
```

On `out/00004066/part_2` it compares part 2's mesh with part 0's topology and fails
(`Corner 0: edge 6 chain ends (340, 702) do not include the corner vertex 164.`); on `part_1` it passes
only because parts 0 and 1, two masts, have the same faces, edges and vertices (4, 7 and 5), numbered alike
and joined alike.
