import pandas as pd
import numpy as np

def load_google_cpu(filepath):
    """
    Φόρτωση Google Cluster Trace (CPU usage ανά 5 λεπτά)
    """
    df = pd.read_csv(filepath)

    # κρατάμε μόνο CPU
    cpu = df["mean_cpu_usage"].values

    # κανονικοποίηση [0,1]
    cpu = (cpu - cpu.min()) / (cpu.max() - cpu.min())

    return cpu