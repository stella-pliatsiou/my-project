class FuzzyOnlyScaler:
    def __init__(self, initial_instances=3):
        self.instances = initial_instances

    def step(self, current_load):
        if current_load > 0.80:
            self.instances += 1
        elif current_load < 0.35 and self.instances > 1:
            self.instances -= 1
        return self.instances