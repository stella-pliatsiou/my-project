class CloudEnv:
    def __init__(self, initial_instances=3):
        self.instances = initial_instances

    def step(self, action):
        if action == "scale_up":
            self.instances += 1
        elif action == "scale_down" and self.instances > 1:
            self.instances -= 1
        return self.instances