# tutorials/larger-models.md: a line per model of a run_models.py output folder (out/three_models_out, or the
# folder given): faces, triangles, times and memory, from result.json, fused.pkl and remeshed_report.json.
# docs-example: needs shell/larger_models.sh
import json
import os
import pickle
import sys

# --8<-- [start:table]
folder = sys.argv[1] if len(sys.argv) > 1 else "out/three_models_out"
print("model | faces | forward triangles | forward s | peak MB | remeshed triangles | remeshing s")
for model in sorted(os.listdir(folder)):
    out = os.path.join(folder, model)
    with open(os.path.join(out, "result.json")) as f:
        result = json.load(f)
    with open(os.path.join(out, "fused.pkl"), "rb") as f:
        V, F, patch_to_fids = pickle.load(f)[:3]
    with open(os.path.join(out, "remeshed_report.json")) as f:
        report = json.load(f)
    print(f"{model} | {len(patch_to_fids)} | {len(F)} | {result['runs'][-1]['duration_s']:.1f} | "
          f"{result['peak_memory_mb']:.0f} | {report['#f']} | {report['time_sec']:.1f}")
# --8<-- [end:table]
