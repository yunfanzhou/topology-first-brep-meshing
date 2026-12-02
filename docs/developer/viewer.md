# The viewer

`<brep-viewer>` is the site's interactive mesh viewer (`docs/viewer`, three.js), adapted from
[wildmeshing-toolkit's](https://github.com/wildmeshing/wildmeshing-toolkit/tree/main/docs/viewer)
`<wmtk-viewer>`. A page shows a gallery example by its id:

```html
<div>
<brep-viewer example="box"></brep-viewer>
</div>
```

## The examples

The examples are listed in `docs/gallery/*.yaml`, each a list under `examples:`:

```yaml
examples:
  - id: box                    # the directory of its assets, and how pages refer to it
    title: Box                 # the gallery's heading for it
    group: gallery             # gallery or tutorials: the gallery page's sections
    tutorial: getting-started/first-run.md   # optional: the page that explains it, relative to docs/
    # one of:
    model: data/simple/Box.hdf5   # a model, run through the pipeline (main.py, remesh.py)
    part: 0                       # optional, main.py --part
    error_rel: 0.05               # main.py --error_rel
    len_rel: 0.05                 # remesh.py --len_rel
    scene: scenes_tutorials:one_face   # or: a function of a module of docs/gallery/ (module:function)
    views: [cad, remeshed]     # with a model: any of cad, forward, remeshed, in this order on screen
    labels: CAD|Remeshed       # the views' titles
    color: face                # face, angle or plain: how the viewer colors triangles at first
    camera: [1, 0.6, 1.6]      # optional: the direction the camera looks from
    zoom: 1                    # optional
    max_cells: 300000          # optional: the build fails when a view has more triangles
```

The views of a model:

- `cad`: the triangles the CAD file holds for each of its faces (the ABS HDF5 file's own meshes);
- `forward`: the forward stage's `fused.pkl`;
- `remeshed`: the remeshing stage's `remeshed.vtu`, with `remeshed_edges.vtu`.

Each shows the B-rep faces (a color per face, neighbouring faces apart), the B-rep edges (lines) and
the B-rep vertices (points). The views share one camera.

A scene returns its views as a list of dicts, for what a model's stages do not show (a face in its
parameter domain, say):

```python
def one_face():
    return [
        dict(label="Parameter domain",
             V=V_uv,            # float (n, 2) or (n, 3)
             F=F,               # int (m, 3)
             face=None,         # int (m,): the B-rep face of each triangle, or None
             lines=E,           # int (k, 2): vertex pairs drawn as lines, or None
             line_id=None,      # int (k,): the B-rep edge of each line, or None
             points=None,       # int (p,): vertices drawn as points, or None
             point_id=None),    # int (p,): the B-rep vertex of each point, or None
        dict(label="On the surface", V=V_3d, F=F, ...),
    ]
```

The builder computes each triangle's smallest angle and the face colors.

## Building the assets

```bash
python docs/tools/build_gallery.py                 # every example
python docs/tools/build_gallery.py box first_run   # some
python docs/tools/build_gallery.py --posters       # and a still image of each
python docs/tools/build_gallery.py --check         # the pages name only examples that exist
mkdocs serve
```
