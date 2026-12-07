"""
Run the inverse problem 
Solves and saves data for plotting
"""

import sys
import os
import numpy as np
import pickle
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from framework.inverse_solver import InverseSolver

# Paths
SAVE_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'results')   # Set the name of the folder where you want to save the results 
STEP_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'Step_file') # Set the name of the folder where you keep your STEP-files
os.makedirs(SAVE_PATH, exist_ok=True)



# Configuration for inverse problem
config = {
    'step_filename': os.path.join(STEP_PATH, 'Paper_Iorio_rotonlike_dispersion_relation'), # Name of your STEP-file
    'mesh_name': 'mesh_iorio',                                              # Name of the mesh that will be created
    'lc': 2,                                                               # Maximum characteristic mesh length in [mm]
    'periodic_direction': 'x',                                              # Set periodicity direction in either x, y, z
    'material_properties': {                                                # If you have a single material - add in this format: 'material_properties': {'E': 2.10e14, 'rho': 7850, 'nu': 0.3, 'name': 'steel'}
    101: {'E': 210e9, 'rho': 7800, 'nu': 0.23, 'name': 'steel'},            # For multi-material - add a tag and new dictionary for each new material and make sure to have the same tags in the MeshGenerator
    201: {'E': 150e9, 'rho': 8000, 'nu': 0.3, 'name': 'magnet'}
},
    'frequencies': np.linspace(0, 20000, 30),                               # Specify number and range of frequencies to sweep over
    'nev': 20                                                               # Set minimum number of k-values you want to obtain per frequency
}


# ------------ SOLVE ------------


print("\n" + "-"*60)
print("INVERSE SOLVER ")
print("-"*60)
print(f"Periodic direction: {config['periodic_direction']}")
print(f"Mesh size (lc): {config['lc']}")
print(f"Materials: {list(config['material_properties'].keys())}")
print(f"Frequency range: {config['frequencies'][0]:.1f} - {config['frequencies'][-1]:.1f} Hz")
print(f"Number of frequencies: {len(config['frequencies'])}")
print(f"NEV (eigenvalues per frequency): {config['nev']}")
print("-"*60)

# ------------ START TIMER ------------
start_time = time.time()

# Run solver
solver = InverseSolver(config)
results = solver.solve()

# ------------ END TIMER ------------
elapsed_time = time.time() - start_time
avg_time_per_freq = elapsed_time / len(config['frequencies'])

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

if avg_time_per_freq < 60:
    avg_str = f"{avg_time_per_freq:.2f} seconds"
else:
    avg_str = f"{avg_time_per_freq/60:.2f} minutes"

print(f"\n{'-'*60}")
print(f"Total computation time: {total_str}")
print(f"Average time per frequency: {avg_str}")
print(f"{'-'*60}")

# Save results 
filename = 'fenicsx_dump_inverse_iorio_v100.pkl'
full_path = os.path.join(SAVE_PATH, filename)

with open(full_path, 'wb') as f:
    pickle.dump([
        'f',                                    # f_name
        len(results['frequencies']),            # num_f
        results['frequencies'],                 # f_values
        results['k_real'],                      # dispersion_k_real
        results['k_imag'],                      # dispersion_k_imag
        results['polarizations'] + results['curls'],  
        results['mode_shapes']                  # all_modes_displacements
    ], f)

print(f"\nResults saved to: {full_path}")
print(f"File size: {os.path.getsize(full_path) / 1e6:.2f} MB")
print("-"*60)