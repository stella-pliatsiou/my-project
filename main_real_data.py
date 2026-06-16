import pandas as pd
import numpy as np

# =========================
# 1) ΦΟΡΤΩΣΗ ΔΕΔΟΜΕΝΩΝ
# =========================

# Διαβάζουμε το CSV με το ιστορικό φόρτου (CPU trace)
df = pd.read_csv("data/google_cpu.csv")

# Προσπαθούμε να βρούμε τη σωστή στήλη CPU (ανάλογα με την ονομασία στο αρχείο)
possible_cols = ["mean_cpu_usage", "mean CPU usage", "cpu_usage", "cpu"]
cpu_col = None
for c in possible_cols:
    # Ελέγχουμε αν υπάρχει κάποια από τις πιθανές στήλες
    if c in df.columns:
        cpu_col = c
        break

# Αν δεν βρεθεί στήλη CPU, σταματάμε με σφάλμα
if cpu_col is None:
    raise ValueError(f"Δεν βρέθηκε στήλη CPU. Columns: {df.columns.tolist()}")

# Μετατρέπουμε τη στήλη CPU σε αριθμητικά και κρατάμε μόνο έγκυρες τιμές
cpu_raw = pd.to_numeric(df[cpu_col], errors="coerce").to_numpy()
# Αφαιρούμε τα NaN που δημιουργήθηκαν από μη-μετατρέψιμες τιμές
cpu_raw = cpu_raw[~np.isnan(cpu_raw)]

# Έλεγχος επάρκειας δεδομένων
if len(cpu_raw) < 50:
    raise ValueError("Πολύ λίγα δεδομένα μετά τον καθαρισμό.")

# =========================
# 2) ΚΑΝΟΝΙΚΟΠΟΙΗΣΗ [0,1]
# =========================

# Υπολογίζουμε min/max για κλιμάκωση στο [0,1]
cmin, cmax = cpu_raw.min(), cpu_raw.max()
# Αν το σήμα είναι σταθερό, αποφεύγουμε διαίρεση με το μηδέν
if cmax == cmin:
    print("CPU είναι σταθερό (max==min). Θα γίνει όλα μηδενικά.")
    cpu = np.zeros_like(cpu_raw)
else:
    # Κλιμάκωση: (x-min)/(max-min)
    cpu = (cpu_raw - cmin) / (cmax - cmin)

# Εμφάνιση διαγνωστικών πληροφοριών
print("Loaded CPU column:", cpu_col)
print("CPU length:", len(cpu))
print("CPU normalized min/max:", cpu.min(), cpu.max(), "std:", np.std(cpu))

# =========================
# 3) LSTM PREP (WINDOWING)
# =========================

# Δημιουργούμε ακολουθίες εισόδου/εξόδου για LSTM
from models.lstm_utils import create_sequences
# Φτιάχνουμε το LSTM μοντέλο
from models.lstm_model import build_lstm

# Μήκος παραθύρου (window) για την είσοδο στο LSTM
WINDOW = 10
# X: εισόδοι (σειρές μήκους WINDOW), y: στόχος (επόμενη τιμή)
X, y = create_sequences(cpu, WINDOW)

# Reshape ώστε να ταιριάζει στο expected input σχήμα του LSTM: (samples, timesteps, features)
X = X.reshape((X.shape[0], X.shape[1], 1))
# Reshape ώστε το y να είναι σωστά διαστασιολογημένο: (samples, 1)
y = y.reshape((-1, 1))

# Διαγνωστικός έλεγχος διαστάσεων
print("X shape:", X.shape, "y shape:", y.shape)

# =========================
# 4) TRAIN/TEST SPLIT (για MAE/RMSE)
# =========================

# Κόβουμε τα δεδομένα χρονικά: 80% train, 20% test
split = int(0.8 * len(X))  # 80/20 split
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# =========================
# 5) TRAIN LSTM (μόνο στο train)
# =========================

# Φτιάχνουμε το μοντέλο LSTM με βάση το window size
model = build_lstm(WINDOW)
# Εκπαιδεύουμε το μοντέλο στο train set
model.fit(X_train, y_train, epochs=10, verbose=0)

# =========================
# 6) PREDICTION METRICS (MAE/RMSE στο TEST set)
# =========================

# Κάνουμε προβλέψεις στο test set
pred_test = model.predict(X_test, verbose=0).flatten()
# Παίρνουμε τις πραγματικές τιμές
true_test = y_test.flatten()

# Υπολογισμός MAE/RMSE
mae_test = float(np.mean(np.abs(true_test - pred_test)))
rmse_test = float(np.sqrt(np.mean((true_test - pred_test) ** 2)))

# Εμφάνιση μετρικών
print("\n LSTM Prediction Metrics (TEST SET)")
print("TEST MAE:", mae_test)
print("TEST RMSE:", rmse_test)

# =========================
# 7) BASELINES + HYBRID SIMULATION
# =========================

# Θα τρέξουμε προσομοίωση για ΟΛΟ το timeline X
# Εισάγουμε scalers/baselines και τη fuzzy απόφαση
from baselines.threshold_baseline import ThresholdScaler
from baselines.nn_only_baseline import NNOnlyScaler
from baselines.fuzzy_only_baseline import FuzzyOnlyScaler
from models.fuzzy_controller import fuzzy_decision
from simulation.environment import CloudEnv

# Αρχικοποιούμε τις μεθόδους (scalers) και το περιβάλλον
threshold = ThresholdScaler()
nn_only = NNOnlyScaler()
fuzzy_only = FuzzyOnlyScaler()
hybrid = CloudEnv()

# Λίστες για logs αποφάσεων/πόρων (instances) ανά χρονικό βήμα
log_threshold = []
log_nn = []
log_fuzzy = []
log_hybrid = []

# Μετρητές για υβριδικές αποφάσεις
count_up = count_down = count_none = 0

# Για κάθε χρονικό βήμα του X
for t in range(len(X)):
    # Πραγματικό τρέχον φορτίο στο σημείο t+WINDOW
    current = cpu[t + WINDOW]
    # Προβλεπόμενο φορτίο από το LSTM για το συγκεκριμένο t
    predicted = model.predict(X[t:t+1], verbose=0)[0][0]

    # Baseline 1: Threshold (αντιδραστική)
    log_threshold.append(threshold.step(current))

    # Baseline 2: NN-only (χρησιμοποιεί πρόβλεψη απευθείας)
    log_nn.append(nn_only.step(predicted))

    # Baseline 3: Fuzzy-only (χρησιμοποιεί μόνο το current)
    log_fuzzy.append(fuzzy_only.step(current))

    # Προτεινόμενη μέθοδος: Hybrid (απόφαση με NN + Fuzzy)
    action = fuzzy_decision(current, predicted)
    # Καταγράφουμε τύπο δράσης
    if action == "scale_up":
        count_up += 1
    elif action == "scale_down":
        count_down += 1
    else:
        count_none += 1

    # Εφαρμόζουμε τη δράση στο περιβάλλον και καταγράφουμε instances
    log_hybrid.append(hybrid.step(action))

# Εμφάνιση μετρήσεων αποφάσεων hybrid
print("\nHybrid action counts:", {"up": count_up, "down": count_down, "none": count_none})
print("Hybrid instances min/max:", min(log_hybrid), "/", max(log_hybrid))

# Επιλέγουμε τα αντίστοιχα cpu_current values ώστε να ταιριάζει το μήκος με τα logs
cpu_current = cpu[WINDOW:WINDOW + len(log_hybrid)]

# Δημιουργούμε DataFrame με τα αποτελέσματα
results = pd.DataFrame({
    "t": range(len(log_hybrid)),
    "cpu_current": cpu_current,
    "instances_threshold": log_threshold,
    "instances_nn_only": log_nn,
    "instances_fuzzy_only": log_fuzzy,
    "instances_hybrid": log_hybrid,
})

# Αποθηκεύουμε το αναλυτικό αποτέλεσμα
results.to_csv("results_real_data.csv", index=False)
print("\nSaved results_real_data.csv")

# =========================
# ΑΠΟΘΗΚΕΥΣΗ SUMMARY METRICS CSV
# =========================

# Αν υπάρχουν διαθέσιμες οι μετρικές, υπολογίζουμε σύνοψη
try:
    from evaluation.metrics import summary_metrics

    # Το load_series πρέπει να έχει ίδιο μήκος με τις λίστες instances
    load_series = cpu_current

    # Συγκεντρώνουμε rows για το summary CSV
    rows = []
    rows.append(summary_metrics("Threshold", load_series, log_threshold))
    rows.append(summary_metrics("NN-only", load_series, log_nn))
    rows.append(summary_metrics("Fuzzy-only", load_series, log_fuzzy))
    rows.append(summary_metrics("Hybrid (Proposed)", load_series, log_hybrid))

    # Μετατρέπουμε σε DataFrame και προσθέτουμε τις μετρικές του LSTM
    summary_df = pd.DataFrame(rows)
    summary_df["lstm_test_mae"] = mae_test
    summary_df["lstm_test_rmse"] = rmse_test

    # Αποθηκεύουμε το summary CSV
    summary_df.to_csv("results_summary.csv", index=False)

    print("Saved results_summary.csv (with LSTM MAE/RMSE)")
except Exception as e:
    # Αν κάτι λείπει (π.χ. metrics), το αγνοούμε
    print("ℹSkipping results_summary.csv (metrics.py not ready or missing):", e)

