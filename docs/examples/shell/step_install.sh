# docs-example: not run (needs micromamba)
# Installs the STEP converter, cadmesh (https://github.com/better-step/cadmesh), in an environment of its own,
# as docs/getting-started/step-files.md shows. .github/workflows/step.yml runs it.

# --8<-- [start:install]
micromamba create -y -n cadmesh -c conda-forge python=3.12 pythonocc-core=8.0.1.2 \
    numpy h5py meshio joblib tqdm pip
micromamba run -n cadmesh pip install --no-deps \
    git+https://github.com/better-step/cadmesh@350d12c7d93c17bddb19db372d8ab9a4e18ca7d6
# --8<-- [end:install]

# --8<-- [start:help]
micromamba run -n cadmesh steptohdf5 --help
# --8<-- [end:help]
