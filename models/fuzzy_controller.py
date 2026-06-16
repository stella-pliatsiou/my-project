def fuzzy_decision(current_load, predicted_load):
    if predicted_load > 0.75:
        return "scale_up"
    elif predicted_load < 0.30:
        return "scale_down"
    else:
        return "no_action"