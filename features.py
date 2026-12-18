import numpy as np

def add_features(X):
    X = X.copy()
    X["temp_diff"] = X["process_temp"] - X["air_temp"]
    X["power"] = X["torque"] * X["rot_speed"] * 2 * np.pi / 60
    X["wear_torque"] = X["tool_wear"] * X["torque"]
    return X
