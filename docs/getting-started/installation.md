# Installation

The pipeline is a set of Python scripts, run from the root of the repository; there is no package
to install. `requirements.txt` installs what they need, including the two C++ tools they call,
Mmg and wildmeshing-toolkit's isotropic remeshing. CI installs it and runs the pipeline on Linux,
macOS and Windows.

## Requirements

- **Python 3.11.** The models are read with [abs-hdf5](https://pypi.org/project/abs-hdf5/), which
  has packages only for Python 3.9 to 3.11. The pipeline uses its 0.2 API (`requirements.txt` pins
  0.2.2), which abs-hdf5 1.0 changed (`part.Solid` became `part.solids`).
- **git and a C++ compiler** with C++20 library support, for the two packages pip builds from
  source: the Xcode command-line tools 16.3 or newer on macOS (see [macOS](#macos) for older
  ones), g++ or clang on Linux, Visual Studio on Windows. CMake comes from PyPI.
- **[GMP](https://gmplib.org/)**, which wildmeshing-toolkit links:

    === "Linux"

        ```bash
        sudo apt install libgmp-dev
        ```

    === "macOS"

        ```bash
        brew install gmp
        ```

    === "Windows"

        Nothing to do: the build downloads GMP.

## Installing

```bash
git clone https://github.com/yunfanzhou/topology-first-brep-meshing.git
cd topology-first-brep-meshing
python3.11 -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The first install takes several minutes, most of it building wildmeshing-toolkit (below). pip keeps
the wheel it builds in its cache, so another environment on the same machine reuses it.

### What `requirements.txt` installs

Pinned versions of NumPy, SciPy, libigl, meshio, h5py, triangle, geomdl, PyVista and the others
the scripts import, pandas and pytest for the evaluation scripts and the tests, and three packages
that need a word each:

- **pygeodesic, from a fork**: https://github.com/yunfanzhou/pygeodesic, at a pinned commit, which
  adds geodesic tracing between points on faces and edges. pip builds it from source, so it needs
  the C++ compiler. The PyPI release of pygeodesic does not work with this pipeline: with it
  installed, `main.py` stops with an `ImportError` that says so: uninstall it
  (`pip uninstall pygeodesic`) and run `pip install -r requirements.txt` again.
- **Mmg 5.8.0** (the forward stage), from the mmgpy package (`mmgpy==0.17.1`). By default `main.py`
  runs Mmg in memory through mmgpy, in a helper process per worker, which kills a run longer than
  an hour ([`mmg_timeout_seconds`](../reference/config.md#mmg_timeout_seconds) in
  `utils/config.py`). [`--mmg binary`](../reference/main.md#mmg) runs its `mmg2d_O3` executable on
  files instead, the one in the mmgpy package or the build
  [`--mmg2d_path`](../reference/main.md#mmg2d_path) names. The meshes are the same, bit for bit;
  CI checks this on every model of `data/simple`.
- **wildmeshing** (the remeshing stage), wildmeshing-toolkit's Python package, which runs its
  isotropic remeshing. pip builds it from source, at a pinned commit of the toolkit's `main`: the
  pipeline needs three of its pull requests, #1137 (`feature_fields` on the in-memory route), #1139
  (the fold check at sharp curves) and #1151 (one Eigen heap alignment on x86-64), which no release
  has yet. See [Building wildmeshing](#building-wildmeshing).

## Building wildmeshing

The build needs git, the C++ compiler and GMP of the [requirements](#requirements). It downloads
about 30 dependencies and takes several minutes (about 4 on a 16-core laptop), with about 2.5 GB
of memory per compile job. On a machine with less memory, limit the number of jobs:

```bash
CMAKE_BUILD_PARALLEL_LEVEL=2 pip install -r requirements.txt
```

(CI does this on its macOS runners, which have 7 GB.)

### macOS

The pinned commit builds with a limited range of compilers:

| Compiler | Result |
|---|---|
| Command-line tools 16.2 (Apple clang 16) | fails: `no member named 'atomic_ref' in namespace 'std'` |
| Homebrew LLVM 19.1.7 | builds, with the commands below |
| Homebrew LLVM 23.1.5 | fails: `no template named 'vector' in namespace 'std'` (in a dependency) |

With command-line tools older than 16.3, install LLVM 19 (`brew install llvm@19`; it is not put on
the PATH and does not replace Apple's compiler) and build `wildmeshing` with it:

```bash
L=$(brew --prefix llvm@19); SDK=$(xcrun --show-sdk-path)
SDKROOT=$SDK CMAKE_ARGS="-DCMAKE_OSX_SYSROOT=$SDK -DCMAKE_CXX_SCAN_FOR_MODULES=OFF" \
CC=$L/bin/clang CXX=$L/bin/clang++ LDFLAGS="-L$L/lib/c++ -Wl,-rpath,$L/lib/c++" \
pip install "$(grep '^wildmeshing @' requirements.txt)"
pip install -r requirements.txt
```

The first `pip install` builds only `wildmeshing`, the line of `requirements.txt` that names it;
the second installs the rest with the default compiler. Without the two SDK settings, the build of
the Python module stops with `'unistd.h' file not found`.

### Windows

The build needs Visual Studio, and downloads GMP. The toolkit's dependencies nest deep enough to
pass Windows' limit on the length of a path (`MAX_PATH`) under the default temporary folder. CI
enables long paths in git (`git config --global core.longpaths true`) and sets `TMP` and `TEMP` to
a short folder, `D:\t`, before `pip install -r requirements.txt`.

## Checking the installation

```bash
pytest tests
```

runs the unit tests of both stages, about 90, in a few seconds.
`tests/test_docs_examples.py` runs the commands of this documentation; it is skipped unless
`BREP_DOC_EXAMPLES=1` is set (see [Writing documentation](../developer/documentation.md#examples)).
Then mesh a first model: [First run](first-run.md).

## The documentation

To build this site, install its requirements as well, MkDocs and its Material theme:

```bash
pip install -r docs/requirements.txt
mkdocs serve            # http://127.0.0.1:8000, rebuilt on every change
mkdocs build --strict   # as CI does: a broken link or anchor fails the build
```

[Writing documentation](../developer/documentation.md) describes how the site is made.
