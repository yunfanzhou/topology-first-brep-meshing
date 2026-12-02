# docs-example: not run (needs cadmesh)
# Converts the STEP files of data/step to ABS HDF5 with cadmesh (docs/examples/shell/step_install.sh), as
# docs/tutorials/step-to-mesh.md shows. .github/workflows/step.yml runs it and compares the result with
# data/step/00004286.hdf5.

# --8<-- [start:list]
mkdir -p out/step
ls data/step/*.step > out/step/input.txt
# --8<-- [end:list]

# --8<-- [start:convert]
micromamba run -n cadmesh steptohdf5 --input out/step/input.txt \
    --output out/step/hdf5 --log out/step/logs
# --8<-- [end:convert]

# --8<-- [start:result]
cat out/step/input.txtfailed.txt
ls out/step/hdf5/data/step
# --8<-- [end:result]
