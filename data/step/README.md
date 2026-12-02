# STEP example

A STEP file and its conversion to the ABS HDF5 format, for the tutorial
`docs/tutorials/step-to-mesh.md` ("From a STEP file to a mesh") and `docs/getting-started/step-files.md`.

These files are not covered by this repository's MIT license: the model belongs to the ABC dataset and is
under its terms.

| File | What |
|---|---|
| `00004286.step` | ABC model `00004286`, the file `00004286/00004286_f69bf34d6f7e4eb887450aa2_step_012.step` of the dataset's first STEP chunk, `abc_0000_step_v00.7z`, unchanged but for its name (0.6 MB). Its product is named "Throttle Body No Sensor R5". |
| `00004286.hdf5` | Its conversion to ABS HDF5 with cadmesh (5.6 MB), by `docs/examples/shell/step_convert.sh`. |

The model is one solid in one part: 75 faces (30 cylinders, 20 planes, 8 cones, 8 B-spline surfaces, 7 tori
and 2 extrusions), 219 edges and 144 vertices.

## Source and terms

From the ABC dataset, https://deep-geometry.github.io/abc-dataset/ (Koch et al., *ABC: A Big CAD Model Dataset
For Geometric Deep Learning*, CVPR 2019). The copyright of the CAD models is owned by their creators; for
licensing details, see the Onshape Terms of Use, section 1.g.ii. The dataset's authors give no warranties
regarding the dataset.

## The conversion

`00004286.hdf5` was written by cadmesh (https://github.com/better-step/cadmesh, package `steptohdf5` 0.2.8,
commit `350d12c7d93c17bddb19db372d8ab9a4e18ca7d6`) with pythonocc-core 8.0.1.2 from conda-forge, on macOS
(arm64), with the commands of `docs/examples/shell/step_install.sh` and `docs/examples/shell/step_convert.sh`.
Converting again on the same machine gives the same file, byte for byte. `.github/workflows/step.yml` converts
the STEP file on Linux and checks that the result matches this file (see the workflow for what "matches"
means).
