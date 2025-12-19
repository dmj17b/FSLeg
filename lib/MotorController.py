import mujoco
from mujoco import MjModel, MjData
import numpy as np
import os

class MotorController:
    def __init__(self, model: MjModel, data: MjData, joint_name: str, motor_index: int):
        self.model = model
        self.data = data
        self.joint_name = joint_name
        self.motor_index = motor_index
        self.pos_setpoint = 0.0

    def get_shaft_pos(self) -> float:
        shaft_pos = self.data.jnt(self.joint_name).qpos
        return shaft_pos

    def mit_cmd(self, pos_delta: float, vel_setpoint: float, torque_ff: float, kp: float, kd: float):
        self.pos_setpoint += pos_delta
        current_pos = self.get_shaft_pos()
        pos_error = self.pos_setpoint - current_pos
        vel_error = vel_setpoint - self.data.jnt(self.joint_name).qvel

        control_signal = (kp * pos_error) + (kd * vel_error) + torque_ff
        self.data.ctrl[self.motor_index] = control_signal