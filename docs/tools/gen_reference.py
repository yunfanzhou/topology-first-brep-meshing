"""Generate the command-line reference from the scripts' argument parsers.

Every command-line script builds its parser in a function, build_parser(), that this imports and
calls without running the script. For each script it writes

    reference/<script>.md    the usage, the description, and every argument and option with its
                             type, default and help text, under an anchor named after its dest
                             (reference/main.md#error_rel, reference/remesh.md#len_rel)

mkdocs-gen-files runs this on every build (mkdocs.yml); nothing it writes is committed. The help
text is the documentation of an option: improve it in the script, and `--help` and the reference
change with it. Run it directly to check the parsers, as CI does:

    python docs/tools/gen_reference.py --check      # every argument and option has help text
    python docs/tools/gen_reference.py --out DIR    # write the pages to DIR instead
"""

import argparse
import importlib.util
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = "https://github.com/yunfanzhou/topology-first-brep-meshing/blob/main/"

# The pages, in the navigation's order: the page name, the script, the pages to read with it
# (relative to docs/), and what it outputs (anchors of reference/outputs.md).
SCRIPTS = [
    dict(page="main", script="main.py",
         see=[("The forward stage", "tutorials/forward-stage.md"),
              ("Error and edge length", "tutorials/error-and-edge-length.md")],
         writes=[("fused.pkl", "fused-pkl"), ("result.json", "result-json"),
                 ("checkpoints/", "checkpoints"), ("oversized_patch_dumps/", "oversized-patch-dumps")]),
    dict(page="remesh", script="remeshing/remesh.py",
         see=[("The remeshing stage", "tutorials/remeshing-stage.md"),
              ("Error and edge length", "tutorials/error-and-edge-length.md")],
         writes=[("remeshed.vtu", "remeshed-vtu"), ("remeshed_edges.vtu", "remeshed-edges-vtu"),
                 ("remeshed_report.json", "remeshed-report-json")]),
    dict(page="check_topology", script="check_topology.py",
         see=[("Checking and measuring", "tutorials/checking-and-measuring.md"),
              ("What the topology check guarantees", "concepts/topology.md")],
         writes=[("what it prints", "check-topology")]),
    dict(page="run_models", script="run_models.py",
         see=[("Larger models", "tutorials/larger-models.md")],
         writes=[("a folder per model, with a log per step", "run-models")]),
    dict(page="get_distance", script="get_distance.py",
         see=[("Checking and measuring", "tutorials/checking-and-measuring.md")],
         writes=[("the distance CSV", "distance-csv")]),
    dict(page="get_metrics", script="get_metrics.py",
         see=[("Checking and measuring", "tutorials/checking-and-measuring.md")],
         writes=[("the quality CSVs", "metrics-csv")]),
]

USAGE_WIDTH = 90


def load_parser(script):
    """The script's build_parser(), called: importing a script runs nothing but its imports."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))  # the scripts import the pipeline's modules from the root
    name = "_reference_" + re.sub(r"\W", "_", script)
    spec = importlib.util.spec_from_file_location(name, ROOT / script)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(name, None)
    if not callable(getattr(module, "build_parser", None)):
        raise RuntimeError(f"{script} has no build_parser()")
    return module.build_parser()


def documented(parser):
    """The arguments and options, without --help."""
    return [a for a in parser._actions if not isinstance(a, argparse._HelpAction)]


def usage(parser, command):
    formatter = parser.formatter_class(prog=command, width=USAGE_WIDTH)
    formatter.add_usage(parser.usage, parser._actions, parser._mutually_exclusive_groups)
    return formatter.format_help().strip()


def expand_help(action, prog):
    """The help text as --help prints it (argparse fills in %(default)s and the like)."""
    text = action.help or ""
    if "%" not in text:
        return text
    params = {k: v for k, v in dict(vars(action), prog=prog).items() if v is not argparse.SUPPRESS}
    for k, v in list(params.items()):
        if hasattr(v, "__name__"):
            params[k] = v.__name__
    if params.get("choices") is not None:
        params["choices"] = ", ".join(map(str, params["choices"]))
    return text % params


def escape(text):
    """Markdown-safe text: < > & and * outside code spans would be read as HTML and emphasis."""
    parts = re.split(r"(`[^`]*`)", text)
    for i in range(0, len(parts), 2):
        parts[i] = (parts[i].replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                    .replace("*", r"\*"))
    return "".join(parts)


FILE_NAME = re.compile(r"[\w<>/.*-]*[\w>*]\.(?:pkl|vtu|json|hdf5|csv|msh|png|py)\b")
OPTION = re.compile(r"(?<![\w-])(--?[A-Za-z][\w-]*)(?: (\w+))?")


def help_markdown(text, by_flag):
    """Help text as Markdown: file names in code; options in code, with a value among their choices
    (`--mmg binary`), and linked when on this page."""
    text = FILE_NAME.sub(lambda m: f"`{m.group(0)}`", re.sub(r"\s+", " ", text).strip())
    out = []
    for i, part in enumerate(re.split(r"(`[^`]*`)", text)):
        if i % 2:  # a code span
            out.append(part)
            continue
        pos = 0
        for m in OPTION.finditer(part):
            flag, word = m.group(1), m.group(2)
            action = by_flag.get(flag)
            if word is not None and not (action and action.choices and word in action.choices):
                word = None  # the next word is text, not the option's value
            code = f"`{flag} {word}`" if word else f"`{flag}`"
            out.append(escape(part[pos:m.start()]))
            out.append(f"[{code}](#{action.dest})" if action else code)
            pos = m.end() if word else m.end(1)
        out.append(escape(part[pos:]))
    return "".join(out)


def show_default(value):
    """A default as the reader would type it: paths inside the repository relative to it."""
    if isinstance(value, str):
        if value.startswith(str(ROOT) + os.sep):
            return "<repository>/" + Path(value).relative_to(ROOT).as_posix()
        return value
    return repr(value)


def meta_line(action):
    """'**float** · default `0.05`', '**flag**', '**str** · required', ..."""
    if action.nargs == 0:  # store_true, store_const, count, ...
        return "**flag**"
    kind = getattr(action.type, "__name__", None) or "str"
    if action.nargs not in (None, "?"):
        kind = f"list of {kind}"
    bits = [f"**{kind}**"]
    if action.choices is not None:
        bits.append("one of " + ", ".join(f"`{c}`" for c in action.choices))
    positional = not action.option_strings
    if action.required or (positional and action.nargs is None):
        bits.append("required")
    elif action.default is None:
        if not re.search(r"\bdefault\b", action.help or ""):  # else the help says what happens
            bits.append("unset by default")
    elif action.default is not argparse.SUPPRESS:
        bits.append(f"default `{show_default(action.default)}`")
    return " · ".join(bits)


def split_description(text):
    """The first paragraph of the description, on one line, and the rest as written."""
    text = (text or "").strip("\n")
    paragraphs = re.split(r"\n\s*\n", text.strip())
    first = re.sub(r"\s+", " ", paragraphs[0]).strip() if paragraphs and paragraphs[0].strip() else ""
    rest = "\n\n".join(paragraphs[1:]).strip("\n")
    return first, rest


def reference_page(entry, parser, published=lambda page: True):
    script = entry["script"]
    command = f"python {script}"
    actions = documented(parser)
    by_flag = {s: a for a in actions for s in a.option_strings}

    lines = [f"# {Path(script).name}", ""]
    first, rest = split_description(parser.description)
    if first:
        lines += [escape(first), ""]
    lines += ["```text", usage(parser, command), "```", ""]

    see = [f"[{title}](../{page})" for title, page in entry["see"] if published(page)]
    if see:
        lines.append("See also: " + ", ".join(see) + ".  ")
    lines += ["Output: " + ", ".join(f"[{what}](outputs.md#{anchor})" for what, anchor in entry["writes"]) + ".  ",
              f"Source: [`{script}`]({SOURCE}{script}).", ""]

    if rest or parser.epilog:
        lines += ["## Details", "", "As `--help` prints it:", "", "```text"]
        lines += [rest] if rest else []
        if parser.epilog:
            lines += ([""] if rest else []) + [parser.epilog.strip("\n")]
        lines += ["```", ""]

    def section(heading, group):
        if not group:
            return []
        out = [f"## {heading}", ""]
        for a in group:
            name = a.option_strings[-1] if a.option_strings else a.dest
            names = ", ".join(f"`{s}`" for s in a.option_strings) if len(a.option_strings) > 1 else f"`{name}`"
            out += [f"### {names} {{ #{a.dest} }}", "", meta_line(a), ""]
            text = expand_help(a, command)
            if text:
                out += [help_markdown(text, by_flag), ""]
        return out

    lines += section("Arguments", [a for a in actions if not a.option_strings])
    lines += section("Options", [a for a in actions if a.option_strings])
    return "\n".join(lines).rstrip() + "\n"


def check():
    errors = []
    for entry in SCRIPTS:
        script = entry["script"]
        try:
            parser = load_parser(script)
        except Exception as e:  # noqa: BLE001 - reported, and --check fails
            errors.append(f"{script}: cannot build its parser: {e!r}")
            continue
        seen = {}
        for a in documented(parser):
            name = "/".join(a.option_strings) or a.dest
            if not (a.help or "").strip() or a.help is argparse.SUPPRESS:
                errors.append(f"{script}: {name} has no help text")
            if a.dest in seen:
                errors.append(f"{script}: {name} and {seen[a.dest]} share the anchor #{a.dest}")
            seen[a.dest] = name
        for _, page in entry["see"]:
            if not (ROOT / "docs" / page).exists():
                errors.append(f"{script}: the page it links, docs/{page}, does not exist")
    return errors


def generate(write, published=lambda page: True):
    for entry in SCRIPTS:
        write(f"reference/{entry['page']}.md", reference_page(entry, load_parser(entry["script"]), published),
              entry["script"])


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--check", action="store_true", help="check that every argument and option has help text")
    p.add_argument("--out", type=Path, help="write the generated pages to this directory")
    args = p.parse_args()
    if args.check:
        errors = check()
        for e in errors:
            print(e, file=sys.stderr)
        print(f"{len(SCRIPTS)} scripts, {len(errors)} problems")
        sys.exit(1 if errors else 0)
    if args.out:
        def write(rel, text, script):
            path = args.out / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        generate(write)
        return
    p.error("run by mkdocs-gen-files, or with --check or --out")


if __name__ == "__main__":
    main()
else:
    # Run by mkdocs-gen-files.
    import mkdocs_gen_files

    def _write(rel, text, script):
        with mkdocs_gen_files.open(rel, "w") as f:
            f.write(text)
        # "Edit this page" opens the script, where the help text is
        mkdocs_gen_files.set_edit_path(rel, f"../{script}")

    _config = mkdocs_gen_files.config

    def _published(page):
        return not (_config.draft_docs and _config.draft_docs.match_file(page))

    generate(_write, _published)
