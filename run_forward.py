"""
Run the forward problem 
Solves and saves data for plotting
"""

import sys
import os
import numpy as np
import pickle
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from framework.forward_solver import ForwardSolver

# Paths 
SAVE_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'results')   # Set the name of the folder where you want to save the results 
STEP_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'Step_file') # Set the name of the folder where you keep your STEP-files


# ------------ CONFIGURATION ------------

config = {
    'step_filename': os.path.join(STEP_PATH, 'Paper_Iorio_rotonlike_dispersion_relation'),  # Name of your STEP-file
    'mesh_name': 'mesh_rod',                                                                # Name of the created mesh
    'lc': 2,                                                                                # Maximum characteristic mesh length in [mm]               
    'periodic_direction': 'x',                                                              # Set periodicity direction in either x, y, z
    'material_properties': {                                                                # If you have a single material - add in this format: 'material_properties': {'E': 2.10e14, 'rho': 7850, 'nu': 0.3, 'name': 'steel'}
    101: {'E': 210e9, 'rho': 7800, 'nu': 0.23, 'name': 'steel'},                            # For multi-material - add a tag and new dictionary for each new material and make sure to have the same tags in the MeshGenerator
    201: {'E': 150e9, 'rho': 8000, 'nu': 0.3, 'name': 'magnet'}
},
    'k_values': np.linspace(0, 1, 10),                                                      # Specify number of k-values to sweep over in the range [0,1]                                                    
    'k_values_in_pi_over_a': True,                                                          # Keep this as it is
    'nev': 5                                                                                # Set minimum number of frequencies you want to obtain per k-value
}


# ------------ SOLVE ------------

print("\n" + "-"*60)
print("FORWARD SOLVER ")
print("-"*60)

# ------------ START TIMER ------------
start_time = time.time()


solver = ForwardSolver(config)
results = solver.solve()

# ------------ END TIMER ------------
elapsed_time = time.time() - start_time
avg_time_per_k = elapsed_time / len(config['k_values'])

# Convert to readable format
if elapsed_time < 60:
    total_str = f"{elapsed_time:.2f} seconds"
elif elapsed_time < 3600:
    total_str = f"{elapsed_time/60:.2f} minutes ({elapsed_time:.2f} seconds)"
else:
    hours = int(elapsed_time // 3600)
    minutes = int((elapsed_time % 3600) // 60)
    secs = int(elapsed_time % 60)
    total_str = f"{elapsed_time/3600:.2f} hours ({hours}h {minutes}m {secs}s)"

if avg_time_per_k < 60:
    avg_str = f"{avg_time_per_k:.2f} seconds"
else:
    avg_str = f"{avg_time_per_k/60:.2f} minutes"

print(f"\n{'-'*60}")
print(f"Total computation time: {total_str}")
print(f"Average time per k-value: {avg_str}")
print(f"{'-'*60}")

# Save results
with open(os.path.join(SAVE_PATH, 'fenicsx_dump_v100.pkl'), 'wb') as f:
    pickle.dump([
        'k',
        len(results['k_values']),
        results['k_values'],
        results['frequencies'],
        results['polarizations'] + results['curls'],
        results['mode_shapes']
    ], f)
print(f"\nResults saved to {SAVE_PATH}")

