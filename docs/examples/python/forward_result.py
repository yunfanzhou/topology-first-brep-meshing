# tutorials/forward-stage.md: what the forward stage's result.json records.
# docs-example: needs shell/forward_stage.sh
import json

# --8<-- [start:read]
with open("out/Cylinder_Hole_all/result.json") as f:
    result = json.load(f)

print("status:", result["status"])
print("faces:", result["total_patches"])
for run in result["runs"]:
    print("run:", run["started_at"], "->", run["finished_at"], f"({run['duration_s']} s)")
for face_id, face in sorted(result["patches"].items(), key=lambda item: int(item[0])):
    print(f"face {face_id}: {face['status']}, {face['duration_s']} s, {face['attempts']} attempt(s)")
print("failures:", result["failures"])
print("warnings:", result["warnings"])
print("peak memory:", result["peak_memory_mb"], "MB")
# --8<-- [end:read]
