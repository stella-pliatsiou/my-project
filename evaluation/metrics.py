import numpy as np

# ==========================================================
# A) Μετρικές πρόβλεψης (για αξιολόγηση του LSTM)
# ==========================================================


def mae(y_true, y_pred):
    """Μέσο Απόλυτο Σφάλμα (Mean Absolute Error)."""
    # Μετατρέπουμε τα inputs σε numpy arrays για ασφαλείς πράξεις
    y_true = np.asarray(y_true, dtype=float)
    # Μετατρέπουμε και τις προβλέψεις σε numpy arrays
    y_pred = np.asarray(y_pred, dtype=float)
    # Υπολογίζουμε την απόλυτη διαφορά και παίρνουμε τον μέσο όρο
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true, y_pred):
    """Μέσο Ριζωμένο Τετραγωνικό Σφάλμα (Root Mean Squared Error)."""
    # Μετατρέπουμε τα inputs σε numpy arrays
    y_true = np.asarray(y_true, dtype=float)
    # Μετατρέπουμε τις προβλέψεις σε numpy arrays
    y_pred = np.asarray(y_pred, dtype=float)
    # Υπολογίζουμε το μέσο τετραγωνικό σφάλμα
    mse = np.mean((y_true - y_pred) ** 2)
    # Επιστρέφουμε την τετραγωνική ρίζα του MSE
    return float(np.sqrt(mse))


# ==========================================================
# B) Μετρικές κλιμάκωσης / διαχείρισης πόρων (για baselines)
# ==========================================================


def count_scaling_actions(instances):
    """Μετρά πόσες φορές αλλάζει ο αριθμός instances (proxy για stability)."""
    # Μετατρέπουμε το input σε ακέραιους πίνακες (instances)
    inst = np.asarray(instances, dtype=int)
    # Αν έχουμε 0 ή 1 στοιχεία, δεν υπάρχει αλλαγή
    if len(inst) <= 1:
        return 0
    # Μετράμε πόσες φορές το current στοιχείο διαφέρει από το προηγούμενο
    return int(np.sum(inst[1:] != inst[:-1]))


def avg_instances(instances):
    """Υπολογίζει μέσο αριθμό instances (proxy κόστους)."""
    # Μετατρέπουμε τα instances σε float για ακριβές averaging
    inst = np.asarray(instances, dtype=float)
    # Επιστρέφουμε τον μέσο όρο
    return float(np.mean(inst))


def max_instances(instances):
    """Υπολογίζει μέγιστο αριθμό instances (peak capacity)."""
    # Μετατρέπουμε σε ακέραιους για ασφαλές max
    inst = np.asarray(instances, dtype=int)
    # Επιστρέφουμε το μέγιστο
    return int(np.max(inst))


def effective_load(load, instances):
    """Υπολογίζει effective load per instance: load / instances."""
    # Μετατρέπουμε το φορτίο σε float
    load = np.asarray(load, dtype=float)
    # Μετατρέπουμε τα instances σε float ώστε να γίνει σωστός διαχωρισμός
    inst = np.asarray(instances, dtype=float)
    # Αποφυγή διαίρεσης με 0: καθιστούμε τα instances τουλάχιστον 1
    inst = np.maximum(inst, 1.0)
    # Επιστρέφουμε την effective χρησιμοποίηση
    return load / inst


def sla_violations(load, instances, sla_threshold=0.85):
    """Υπολογίζει proxy παραβιάσεις SLA, όταν effective_load > sla_threshold.
    """
    # Υπολογίζουμε την effective χρησιμοποίηση
    eff = effective_load(load, instances)
    # Μετράμε πόσα σημεία ξεπερνούν το όριο SLA
    return int(np.sum(eff > sla_threshold))


def over_under_provisioning(load, instances, target=0.60, tolerance=0.10):
    """Proxy over/under provisioning σε σχέση με target utilization.

    - Under-provisioning όταν eff > target + tolerance
    - Over-provisioning  όταν eff < target - tolerance

    Επιστρέφει (over_count, under_count).
    """
    # Υπολογίζουμε effective utilization per instance
    eff = effective_load(load, instances)
    # Μετράμε over-provisioning (πολύ χαμηλή eff)
    over = int(np.sum(eff < (target - tolerance)))
    # Μετράμε under-provisioning (πολύ υψηλή eff)
    under = int(np.sum(eff > (target + tolerance)))
    # Επιστρέφουμε τα counts
    return over, under


def summary_metrics(method_name, load, instances, sla_threshold=0.85, target=0.60, tolerance=0.10):
    """Συνθέτει βασικές μετρικές για ένα baseline.
    """
    # Πόσες αλλαγές έγιναν στο scaling
    actions = count_scaling_actions(instances)
    # Μέσος αριθμός instances
    avg_inst = avg_instances(instances)
    # Μέγιστος αριθμός instances
    peak_inst = max_instances(instances)
    # Proxy παραβιάσεις SLA
    sla = sla_violations(load, instances, sla_threshold=sla_threshold)
    # Proxy over/under provisioning counts
    over, under = over_under_provisioning(load, instances, target=target, tolerance=tolerance)

    # Ετοιμάζουμε λεξικό αποτελεσμάτων
    return {
        "method": method_name,
        "scaling_actions": actions,
        "avg_instances": round(avg_inst, 4),
        "max_instances": peak_inst,
        "sla_violations": sla,
        "over_provision": over,
        "under_provision": under,
    }

