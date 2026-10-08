import sys
import os
import time

# --------------------------------------------------------- 
# 1. Install this library first: pip install keyboard
# --------------------------------------------------------- 
import keyboard 

current_dir = os.path.dirname(os.path.abspath(__file__)) 
bin_dir = os.path.join(current_dir, 'bin') 

# Add 'bin' to the system path
sys.path.append(bin_dir) 

if hasattr(os, 'add_dll_directory'): 
    os.add_dll_directory(bin_dir) 

# Change working directory to bin
os.chdir(bin_dir) 

import DianaApi

# --- Configuration --- 
ipAddress = '192.168.11.60' 
pi = 3.141592653

# Initial Target Pose
poses = [0.0] * 6 



# Important: Speed Control
# Original was 0.02 (2 m/s). We reduce this for manual control safety. 
# 0.0005 m per 10ms = 0.05 m/s (5 cm/s) 
step_size = 0.0005 

print("System Initializing...") 
DianaApi.initSrv((ipAddress, 0, 0, 0, 0, 0))


print(f"Connected to {ipAddress}") 
print("Controls:") 
print("  [W] X Increase  |  [S] X Decrease") 
print("  [A] Y Increase  |  [D] Y Decrease") 
print("  [G] Z Increase  |  [B] Z Decrease") 
print("  [ESC] Quit") 
DianaApi.getTcpPos(poses, ipAddress=ipAddress) 

from scipy.spatial.transform import Rotation as R
import numpy as np

# Inputs
rpy = [1.0409, -0.71191, -2.7761]      # Roll, Pitch, Yaw
     # Location of the Derived frame
r_offset = R.from_quat([1, 0, 0, 1])
u_qx, u_qy, u_qz, u_qw = [0 ,0, 0, 1]
r_quat_mapped = [-u_qz, u_qx, -u_qy, u_qw]
r = R.from_euler('xyz', rpy)
r_input = R.from_quat(r_quat_mapped)

def apply_change(p_base):
       # 2. Subtract Offset and Un-Rotate
    # We take the base point, subtract the frame position, then apply inverse rotation
    p_derived =  r.inv().apply(np.array(p_base))
    poses[0] += p_derived[0]
    poses[1] += p_derived[1]
    poses[2] += p_derived[2]


print(poses[3:6])
poses[3:6] = ( r.inv() *  r_input * r_offset).as_rotvec()

print((r.inv() * r_offset * r_input).as_rotvec())

DianaApi.servoL_ex(poses, ipAddress=ipAddress)

try: 
    while True: 
        # Check inputs and modify target coordinates
        # X Axis
        pressd = False
        if keyboard.is_pressed('w'): 
            pressd = True
            apply_change([step_size, 0, 0])
        elif keyboard.is_pressed('s'): 
            pressd = True
            apply_change([-step_size, 0, 0])

        # Y Axis
        if keyboard.is_pressed('a'): 
            apply_change([0, step_size, 0])
            pressd = True
        elif keyboard.is_pressed('d'): 
            apply_change([0,-step_size, 0])
            pressd = True

        # Z Axis
        if keyboard.is_pressed('g'): 
            apply_change([ 0, 0, step_size])
            pressd = True
        elif keyboard.is_pressed('b'): 
            apply_change([ 0, 0, -step_size])
            pressd = True
            
        # Exit condition
        if keyboard.is_pressed('esc'): 
            print("Stopping...") 
            break

        ret = True
        if pressd:
            ret = DianaApi.servoL_ex(poses, ipAddress=ipAddress) 
            print(poses)
        
        # Safety check: If robot reports error or singularity, stop
        if ret == False: 
            print("Servo Error or Limit reached.") 
            break
        #print(poses) 
        # Maintain frequency (approx 100Hz) 
        time.sleep(0.01) 

except KeyboardInterrupt: 
    pass

finally: 
    # Cleanup
    DianaApi.stop(ipAddress) 
    DianaApi.destroySrv(ipAddress) 
    print("Disconnected.") 