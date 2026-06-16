import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("results_real_data.csv")

# 1) Workload (CPU)
plt.figure(figsize=(10,3))
label="CPU (κανονικοποιημένο)"
plt.title("Google Cluster Trace (υποσύνολο) - Χρονική σειρά CPU")
plt.xlabel("Time")
plt.ylabel("CPU")
plt.tight_layout()
plt.savefig("fig_cpu_series.png", dpi=200)
plt.show()

# 2) Instances over time (όλα μαζί)
plt.figure(figsize=(10,3))
plt.plot(df["instances_threshold"], label="Threshold", alpha=0.8)
plt.plot(df["instances_nn_only"], label="NN-only", alpha=0.8)
plt.plot(df["instances_fuzzy_only"], label="Fuzzy-only", alpha=0.8)
plt.plot(df["instances_hybrid"], label="Hybrid", linewidth=2.5)
plt.title("Scaling behaviour comparison (instances over time)")
plt.xlabel("Time")
plt.ylabel("Instances")
plt.legend()
plt.tight_layout()
plt.savefig("fig_instances_comparison.png", dpi=200)
plt.show()

# 3) Μόνο Hybrid (καθαρό)
plt.figure(figsize=(10,3))
plt.step(df["t"], df["instances_hybrid"], label="Hybrid (Proposed)")
plt.title("Proposed method - scaling decisions over time")
plt.xlabel("Time")
plt.ylabel("Instances")
plt.tight_layout()
plt.savefig("fig_hybrid_instances.png", dpi=200)
plt.show()