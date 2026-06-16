class NNOnlyScaler:
    def __init__(self, initial_instances=3):
        self.instances = initial_instances

    def step(self, predicted_load):
        if predicted_load > 0.75:
            self.instances += 1
        elif predicted_load < 0.30 and self.instances > 1:
            self.instances -= 1
        return self.instances