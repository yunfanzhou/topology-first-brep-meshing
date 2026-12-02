# docs-example: not run (needs Docker)
# Converts the STEP files listed in out/step/input.txt (docs/examples/shell/step_convert.sh) with cadmesh's Docker
# image instead of an environment of its own.

# --8<-- [start:docker]
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD":/workspace -w /workspace \
    itsmechandu/steptohdf5:0.2.8 \
    --input out/step/input.txt --output out/step/hdf5 --log out/step/logs
# --8<-- [end:docker]
