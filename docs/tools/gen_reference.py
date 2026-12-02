"""Writes the command-line reference, reference/<script>.md, from the scripts' argument parsers (mkdocs-gen-files).

A stub until the generator is written: it writes a placeholder per script."""
import mkdocs_gen_files

for script in ("main", "remesh", "check_topology", "run_models", "get_distance", "get_metrics"):
    with mkdocs_gen_files.open(f"reference/{script}.md", "w") as f:
        f.write(f"# {script}.py\n\n*To be generated.*\n")
