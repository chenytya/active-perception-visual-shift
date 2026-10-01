# Active Perception / Robot Learning

The first learned method is Behavioral Cloning from expert viewpoint choices. The PyTorch policy model is an untrained scaffold. Until weights are trained and validated, `ActiveViewPolicy` explicitly uses the deterministic expert for the runnable demo. It never treats random initial weights as a trained policy.
