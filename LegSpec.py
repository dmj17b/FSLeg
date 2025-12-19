import mujoco
from mujoco import MjModel, MjData, MjSpec
import numpy as np
import os

class LegSpec:
    def __init__(self):
        self.spec = mujoco.MjSpec()

        color = np.array([177/255, 166/255, 136/255, 1.0])

        thigh_length = 0.2
        shin_length = 0.2
        joint_width = 0.075
        wheel_radius = 0.05

        # Define the torso body:
        torso_body = self.spec.worldbody.add_body(name="torso",
                                                  pos=[0, 0, 0.5])
        
        torso_geom = torso_body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,
                                        size=[0.1, 0.1, 0.1],
                                        mass = 15.0,
                                        rgba=color)
        
        # Thigh body and hip joint:
        thigh_body = torso_body.add_body(name="thigh",
                                         pos=[0, joint_width*2, 0])
        
        thigh_geom = thigh_body.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                                         size = [joint_width, thigh_length/2, 0],
                                         pos = [0, 0, -thigh_length/2],
                                         mass = 5.0,
                                         rgba=color)
        
        hip_joint = thigh_body.add_joint(name="hip",
                                         type=mujoco.mjtJoint.mjJNT_HINGE,
                                         axis=[0, 1, 0],
                                         pos=[0, 0, 0])
        
        # Shin body and knee joint:
        shin_body = thigh_body.add_body(name="shin",
                                        pos=[0, joint_width*2, -thigh_length])
        
        shin_geom = shin_body.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                                       size = [joint_width, shin_length, 0],
                                       pos = [0, 0, 0],
                                       quat = [1, 0, 1, 0],
                                       mass = 5.0,
                                       rgba=color)
        
        knee_joint = shin_body.add_joint(name="knee",
                                         type=mujoco.mjtJoint.mjJNT_HINGE,
                                         axis=[0, 1, 0],
                                         pos=[0, 0, 0])
        
        # Hip Actuator:
        self.spec.add_actuator(name="hip_motor",
                              target="hip",
                              trntype = mujoco.mjtTrn.mjTRN_JOINT)
        
        # Knee Actuator:
        self.spec.add_actuator(name="knee_motor",
                              target="knee",
                              trntype = mujoco.mjtTrn.mjTRN_JOINT)
        

        # Compile model and data
        self.model = self.spec.compile()        
        
    def save_xml(self):
        file_name = os.path.join(os.path.dirname(__file__), 'leg.xml')
        self.xml_string = self.spec.to_xml()
        with open(file_name, 'w') as f:
            f.write(self.xml_string)

def main():
    leg_spec = LegSpec()
    leg_spec.save_xml()
    print("Leg XML specification saved to 'leg.xml'.")

if __name__ == "__main__":
    main()