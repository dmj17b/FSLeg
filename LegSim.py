import mujoco
from mujoco import viewer
import LegSpec
import numpy as np
import os
import time

# Generate and load leg model from LegSpec
leg_spec = LegSpec.LegSpec()
m = leg_spec.model
d = mujoco.MjData(m)

# Main Simulation Loop:
with mujoco.viewer.launch_passive(m, d) as viewer:
    while viewer.is_running():
        step_start = time.time()
        mujoco.mj_step(m, d)

        d.ctrl[0] = 500.0 * np.sin(2.0 * time.time())  # Hip motor control
        hip_angle = d.qpos[m.joint("hip").qposadr]
        print(hip_angle)



        viewer.sync()  # Sync the viewer with the simulation state
        time_until_next_step = (m.opt.timestep - (time.time() - step_start))
        if time_until_next_step > 0:
            time.sleep(time_until_next_step)