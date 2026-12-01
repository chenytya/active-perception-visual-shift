"""R2 eye-in-hand Franka Panda system for the six named inspection views.

CPU-only modules (``camera_pose``, ``kinematics``, ``motion_planner``) import only
NumPy and the shared view definitions. ``panda_env`` needs Isaac Sim and must be
imported after ``isaacsim.SimulationApp`` has started.
"""
