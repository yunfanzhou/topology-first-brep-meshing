"""Write the gallery page, gallery/index.md, from docs/gallery/*.yaml (mkdocs-gen-files).

Run by mkdocs-gen-files on every build (mkdocs.yml). Every example gets its title, its viewer
(<brep-viewer example="<id>">), a link to the page that explains it, and what it runs, by group.
The viewer's assets come from docs/tools/build_gallery.py.
"""

from pathlib import Path

import mkdocs_gen_files
import yaml

ROOT = Path(__file__).resolve().parents[2]
REPO = "https://github.com/yunfanzhou/topology-first-brep-meshing/blob/main"

examples = []
for path in sorted((ROOT / "docs" / "gallery").glob("*.yaml")):
    examples += (yaml.safe_load(path.read_text()) or {}).get("examples") or []
# An example explained by a page that is not published (mkdocs.yml's draft_docs) is left out with
# it; its assets are still built.
drafts = mkdocs_gen_files.config.draft_docs
examples = [e for e in examples if not (drafts and e.get("tutorial") and drafts.match_file(e["tutorial"]))]

# The sections, in this order; a group not listed here gets a section of its own after them.
GROUPS = {
    "models": ("Larger models",
               "Models of `data/models`, from the [ABC dataset](https://deep-geometry.github.io/abc-dataset/) "
               "and the [Fusion 360 Gallery](https://github.com/AutodeskAILab/Fusion360GalleryDataset) "
               f"assembly dataset ([sources]({REPO}/data/models/README.md); they are under their datasets' "
               "terms)."),
    "simple": ("The test models",
               "The 15 models of `data/simple`, with `--error_rel 0.05` and `--len_rel 0.05`."),
    "gallery": ("More examples", ""),
    "tutorials": ("The tutorials", "The runs of the tutorials."),
}
LABELS = {"cad": "the CAD file's own triangles", "forward": "the forward stage's mesh",
          "remeshed": "the remeshed mesh"}

lines = [
    "# Gallery",
    "",
    "Each example runs the pipeline on a model, or a scene, from the current code: CI runs them again "
    "whenever the code they depend on changes "
    f"([`docs/gallery/`]({REPO}/docs/gallery)). [The viewer](../developer/viewer.md) describes how "
    "they are built.",
    "",
    "The views are side by side, with one camera: drag to rotate, right-drag to pan, click and then "
    "scroll to zoom, and *Reset* to frame the meshes again. The triangles are colored by B-rep face (a color per "
    "face; faces that share an edge differ), by their smallest angle (from 0 to 60 degrees) or plain. "
    "The B-rep edges are the black lines and the B-rep vertices the white points. Hovering over a view "
    "shows the face, the edge, the vertex and the triangle under the pointer, and highlights the face, "
    "the edge and the vertex in every view.",
    "",
]
order = list(GROUPS) + sorted({e.get("group", "gallery") for e in examples} - set(GROUPS))
for group in order:
    members = [e for e in examples if e.get("group", "gallery") == group]
    if not members:
        continue
    heading, blurb = GROUPS.get(group, (group.replace("-", " ").replace("_", " ").capitalize(), ""))
    lines += [f"## {heading}", ""]
    if blurb:
        lines += [blurb, ""]
    for e in members:
        lines += [f"### {e['title']}", "", "<div>", f'<brep-viewer example="{e["id"]}"></brep-viewer>',
                  "</div>", ""]
        if e.get("description"):
            lines += [e["description"].strip(), ""]
        if "model" in e:
            views = e.get("views", ["cad", "remeshed"])
            views = [views] if isinstance(views, str) else views
            options = [f"`{e['model']}`"]
            if e.get("part"):
                options.append(f"part {e['part']}")
            run = []
            if "forward" in views or "remeshed" in views:
                run.append("[`main.py`](../reference/main.md)"
                           + (f" `--error_rel {e['error_rel']}`" if "error_rel" in e else ""))
            if "remeshed" in views:
                run.append("[`remesh.py`](../reference/remesh.md)"
                           + (f" `--len_rel {e['len_rel']}`" if "len_rel" in e else ""))
            shown = ", ".join(LABELS.get(v, v) for v in views)
            runs = f"; {', then '.join(run)}" if run else ""
            lines += [f"{', '.join(options)}{runs}. The views: {shown}.", "{: .gallery-run }", ""]
        elif "scene" in e:
            module, _, function = e["scene"].partition(":")
            lines += [f"The scene is `{function}` in "
                      f"[`docs/gallery/{module}.py`]({REPO}/docs/gallery/{module}.py).", ""]
        if e.get("tutorial"):
            lines += [f"Explained in [the tutorial](../{e['tutorial']}).", ""]

with mkdocs_gen_files.open("gallery/index.md", "w") as f:
    f.write("\n".join(lines))
