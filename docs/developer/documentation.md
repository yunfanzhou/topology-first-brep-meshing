# Writing documentation

The site is MkDocs with the Material theme, built from `docs/` by `mkdocs.yml`. Everything on it is
either written in `docs/` or generated from the code on every build; nothing generated is committed.

## Building the site

```bash
pip install -r requirements.txt -r docs/requirements.txt
mkdocs serve            # http://127.0.0.1:8000, rebuilt on every change
mkdocs build --strict   # as CI does: a broken link or anchor fails the build
```

CI (`.github/workflows/docs.yml`) builds the site with `--strict` on every pull request, runs the
examples, and deploys the site from `main` to the `gh-pages` branch.

## What is generated

- `docs/tools/gen_reference.py` writes `reference/<script>.md` for each command-line script from its
  argument parser: every option, with its type, default and help text. The help text is the
  documentation of an option: improve it in the script, and `--help` and the reference change with
  it. `gen_reference.py --check` (run in CI) fails when an option has no help text.
- `docs/tools/gen_gallery.py` writes `gallery/index.md` from `docs/gallery/*.yaml`.
- `docs/tools/build_gallery.py` runs the gallery's examples and writes the viewer's assets to
  `docs/gallery/assets/<id>/` (not committed; CI builds them). See [The viewer](viewer.md).

## Examples

Every command or script on the site is a file under `docs/examples/`, included into pages, and run by
the tests. A page never contains a command of its own that is not in one of these files. The exception
is [Installation](../getting-started/installation.md): commands that install software are written on the
page, as they cannot run in the tests.

| Directory | What | How it is tested |
|---|---|---|
| `docs/examples/shell/<name>.sh` | commands, as a reader types them at the repository root | `bash -e <name>.sh` |
| `docs/examples/python/<name>.py` | a script that reads the pipeline's outputs | `python <name>.py` |

`tests/test_docs_examples.py` runs each one in a directory of its own, which holds a symbolic link to
every top-level entry of the repository (`main.py`, `remeshing/`, `data/`, ...), so the commands run
there as they would at the repository root, and their outputs (`out/...`) stay in that directory. The
examples take minutes together, so the test runs only when `BREP_DOC_EXAMPLES=1` (as in the docs
workflow), and only on Linux and macOS:

```bash
BREP_DOC_EXAMPLES=1 pytest tests/test_docs_examples.py -v
BREP_DOC_EXAMPLES=1 pytest tests/test_docs_examples.py -k first_run   # one example
```

Conventions, so that the files run the same in the tests and on a reader's machine:

- **Paths** are relative to the repository root: `python main.py data/simple/Box.hdf5 out/Box`.
- **Outputs** go under `out/`, which git ignores, in a directory named after the model.
- **Python examples** read outputs with NumPy, meshio, `json` and `pickle`, not with the pipeline's
  own modules, so that `python docs/examples/python/<name>.py` runs from the repository root as it is.
- **Small and fast**: an example takes seconds, a minute at most. Pick a small model and options that
  keep the run short; the tutorial says what to change for quality or for larger models.
- **Order**: an example that needs another one's outputs says so on a line of its own,
  `# docs-example: needs shell/first_run.sh`, and the test runs that one first, in the same directory.
- **Sections**: mark the part a page shows with snippet markers, and include it by name:

    ```bash
    # --8<-- [start:forward]
    python main.py data/simple/Box.hdf5 out/Box --error_rel 0.05
    # --8<-- [end:forward]
    ```

    ```markdown
    ;--8<-- "docs/examples/shell/first_run.sh:forward"
    ```

    Inside a fenced block on the page, with the language set (```` ```bash ````). Paths are relative
    to the repository root. A section name may not start with a digit.
- An example that cannot run in the tests (one that needs software outside `requirements.txt`, such as
  the STEP converter) starts with `# docs-example: not run (<reason>)`, and the test skips it; it
  needs a test of its own elsewhere (the STEP converter's is `.github/workflows/step.yml`).

## Renderings

Pages show meshes in the interactive viewer `<brep-viewer>`, by the id of a gallery example:

```html
<div>
<brep-viewer example="box"></brep-viewer>
</div>
```

The examples are listed in `docs/gallery/*.yaml` (one file per part of the site: `gallery.yaml`,
`tutorials.yaml`, `step.yaml`); each runs the pipeline on a model, or a scene function, and names the
views it shows. [The viewer](viewer.md) describes the list, the views and how to build the assets.

## A tutorial page

One page per topic, `docs/tutorials/<name>.md`, in this order:

1. **What it covers**, in a paragraph, and when it matters.
2. **A run**: the commands, from `docs/examples/`, and a viewer of what they make.
3. **Key settings**: the options that matter for the topic, each with what it changes and when to
   change it, a link to its reference entry (`../reference/main.md#error_rel`), and the numbers a
   reader needs (what the default gives on the example, what a coarser or finer value gives). Measure
   them: run the example and say what came out.
4. **Outputs**: the files written, the fields on the mesh, what the reports hold.
5. **Recipes and pitfalls**: what goes wrong in practice and what to do.
6. **See also**: the reference pages, related tutorials, the paper.

The pipeline runs from the command line; pages show commands, and Python only to read outputs.

Write in plain declarative sentences, present tense, without marketing. Numbers come from runs, not
from memory: if a page says "about 1,000 triangles", an example produced it.
