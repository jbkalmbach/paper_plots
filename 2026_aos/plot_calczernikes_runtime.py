import json

import matplotlib.pyplot as plt

with open("ra_performance_2026-12-07_metadata.json") as f:
    data = json.load(f)

seq, rmin, rmean, rmax = [], [], [], []
for key, entry in data.items():
    if "calcZernikesTask max runtime" not in entry:
        continue
    seq.append(int(key))
    rmin.append(entry["calcZernikesTask min runtime"])
    rmean.append(entry["calcZernikesTask mean runtime"])
    rmax.append(entry["calcZernikesTask max runtime"])

# Sort by sequence number.
order = sorted(range(len(seq)), key=lambda i: seq[i])
seq = [seq[i] for i in order]
rmin = [rmin[i] for i in order]
rmean = [rmean[i] for i in order]
rmax = [rmax[i] for i in order]

fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(seq, rmax, label="Max runtime", color="#C8613A", lw=1.2)
ax.plot(seq, rmean, label="Mean runtime", color="#2F6B8A", lw=1.2)
ax.plot(seq, rmin, label="Min runtime", color="#4E9B7A", lw=1.2)

ax.set_xlabel("Sequence number")
ax.set_ylabel("Runtime (s)")
ax.set_title("calcZernikesTask runtime")
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig("calczernikes_runtime.png", dpi=150)
print(f"Plotted {len(seq)} sequence numbers -> calczernikes_runtime.png")
