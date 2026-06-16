class ThresholdScaler:
    def __init__(self, upper=0.75, lower=0.30, initial_instances=3):
        self.upper = upper
        self.lower = lower
        self.instances = initial_instances

    def step(self, current_load):
        if current_load > self.upper:
            self.instances += 1
        elif current_load < self.lower and self.instances > 1:
            self.instances -= 1
        return self.instances