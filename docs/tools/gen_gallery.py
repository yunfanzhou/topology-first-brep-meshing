"""Writes the gallery page, gallery/index.md, from docs/gallery/*.yaml (mkdocs-gen-files).

A stub until the generator is written."""
import mkdocs_gen_files

with mkdocs_gen_files.open("gallery/index.md", "w") as f:
    f.write("# Gallery\n\n*To be generated.*\n")
