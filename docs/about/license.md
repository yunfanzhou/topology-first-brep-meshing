# License

The pipeline's code is released under the
[MIT License](https://github.com/yunfanzhou/topology-first-brep-meshing/blob/main/LICENSE).

## The tools it calls

The pipeline calls two C++ tools, which `requirements.txt` installs and which keep their own
licenses ([`third_party/README.md`](https://github.com/yunfanzhou/topology-first-brep-meshing/blob/main/third_party/README.md)):

- **Mmg 5.8.0** (the forward stage; [LGPL-3.0](https://github.com/MmgTools/mmg)), from the mmgpy
  package: its library through mmgpy, or with [`--mmg binary`](../reference/main.md#mmg) its
  `mmg2d_O3` executable.
- **The isotropic remeshing** (the remeshing stage): wildmeshing-toolkit
  ([MIT](https://github.com/wildmeshing/wildmeshing-toolkit)), from its Python package
  `wildmeshing`, built from source; the build downloads the toolkit's dependencies, each under
  its own license.

The other Python packages `requirements.txt` installs have their own licenses too.

## The test models

The 35 models of
[`data/models`](https://github.com/yunfanzhou/topology-first-brep-meshing/tree/main/data/models)
are not covered by this repository's MIT license: the ABC and Fusion 360 Gallery models belong to
their datasets and are under those datasets' terms (sources in its `README.md`).

## The STEP converter

[cadmesh](https://github.com/better-step/cadmesh), which converts STEP files to the ABS HDF5
format, is licensed under GPL-3.0. The pipeline does not include it, link it or import it, and
`requirements.txt` does not install it: it is a separate program, installed and run on its own
(see [STEP files](../getting-started/step-files.md)).

## This site

The site's mesh viewer is adapted from
[wildmeshing-toolkit's](https://github.com/wildmeshing/wildmeshing-toolkit/tree/main/docs/viewer)
(MIT), and uses [three.js](https://threejs.org/) (MIT).
