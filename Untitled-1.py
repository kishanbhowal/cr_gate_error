# # %%
# %load_ext autoreload
# %autoreload 2

# %%
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 14})
import pickle as pickle
from joblib import Parallel, delayed
import sys
from CR import *
import os

# %%
# Use the cosine rise/fall function already written in the library
# If need be, you can define your own pulse function, and pass arguments using a dictionary, as shown below
pulse_function = pulse_coeff

# Configure Pulse Parameters
args = {}
# Max pulse amplitude in Grad/s
args['Emax'] = 1e-3*39*2*np.pi
# Pulse time in ns
args['tp'] = 140
# Fraction of total pulse time occupied by rise time
args['rf'] = 0.3
# Discretization of the pulse
args['t_step'] = 0.5

# List of time points
t_list = np.arange(0,args['tp'],args['t_step'])

# %% [markdown]
# # 6 Qubits

# %% [markdown]
# ## Configuration
# 

# %%
# Configure Processor
# Number of Qubits
N = 6

# Number of Levels per qubit
N_l = 4

# %%
# Frequencies of qubits, in Grad/s
param_set = "gpu_v1"
# Frequencies of qubits, in Grad/s
w = np.array([5.03104,4.94172,5.04048,
              4.96960,4.8578,4.92466])*2*np.pi

# Anharmonicities of qubits in Grad/s
anh_array = np.array([0.29,0.29,0.29,0.28,0.28,0.28])*2*np.pi
# Coupling between qubits in Grad/s
J = np.array([[0, 3, 0, 3, 0, 3],
              [3, 0, 3, 0, 3, 0],
              [0, 3, 0, 3, 0, 3],
              [3, 0, 3, 0, 3, 0],
              [0, 3, 0, 3, 0, 3],
              [3, 0, 3, 0, 3, 0]])*1e-3*2*np.pi*0.5

# Specification of which qubit is control and which is target
control_target = np.array([[0,1,0,1,0,1],
                  [0,0,0,0,1,0],
                  [0,1,0,1,0,1],
                  [0,0,0,0,1,0],
                  [0,0,0,0,0,0],
                  [0,0,0,0,1,0]])

# Note: Other variables to enable progress bars/saving of propagators can be enabled.
# Look at the __init__ function of the processor class

save_dir = f"./Simulation Output/ParameterSet_{param_set}"
os.makedirs(save_dir, exist_ok=True)
np.save(os.path.join(save_dir, f"w_array_set{param_set}.npy"), w,  allow_pickle=True)
np.save(os.path.join(save_dir, f"anh_array_set{param_set}.npy"), anh_array,  allow_pickle=True)
np.save(os.path.join(save_dir, f"J_array_set{param_set}.npy"), J,  allow_pickle=True)
np.save(os.path.join(save_dir, f"ct_array_set{param_set}.npy"), control_target,  allow_pickle=True)

# %% [markdown]
# ## CR Gates Error Check

# %%
from itertools import combinations

def generate_sublists(ctrl, tgt):
    
    input_list = range(6)

    matching_sublists = []
    for size in range(2,5):
        sublists = list(combinations(input_list, size))
        matching_sublists+=[sublist for sublist in sublists if ctrl in sublist and tgt in sublist]
        
    return matching_sublists

def check_error_on_bond(ctrl, tgt, q_sub, N_l,
                        w_sub,anh_sub,J_sub,control_target_sub, 
                        verbose=False, N_sub=None):
    
    # Define the main class object
    pr = processor(N_sub,N_l,w_sub,anh_sub,J_sub,control_target_sub)
    
    # Run processor diagnostics to check for proximity to poles
    # See thesis page 14, 15, 16
    # Set tolerance for proximity to poles, in this case 30 MHz
    tol = 25*1e-3*2*np.pi
    check_resonance(pr,tol)

    # Prints a table of control target pairs
    # And indicates which region of the frequency landscape their detuning lies
    # See plots on thesis page 14
    region_classifier(pr)

    # Use mean kerr frequency of target
    drive_frequency = pr.qubits[tgt]['w_mean_kerr']
    # List of drive strengths to calibrate for, in MHz
    E_list = np.arange(3,90,1)
    # Trial times to use for extrapolation and calibration (see thesis)
    t_list = np.arange(50,150,25)
    ts,phi0,phi1 = pr.calibrate_cnot_t_parallel(ctrl,tgt,drive_frequency,pulse_function,args, 
                                                E_list=E_list, 
                                                use_optimizer= True, use_zero_initial_values = False)
    
    if verbose:
        
        # Plot
        plt.plot(E_list,ts,'.-', label = '3 qubit')
        plt.grid()
        plt.xlabel("Drive Strength (MHz)")
        plt.ylabel(r"CR Gate Time (ns)")
        plt.ylim(0,500)
        plt.legend()
        plt.show()
        
    # Save the list of times
    CR_times_5_qubit_path = f"./pickle/cr_pulse_times_5_qubit_c{q_sub[ctrl]}t{q_sub[tgt]}_set{param_set}_Q{q_sub}_N{N_sub}.pkl"

    # Create a dictionary of dict[E_list[i]] = ts[i]
    # This is the standard format for saving pulse times
    tdict = dict(zip(E_list, ts))

    # Save
    with open(CR_times_5_qubit_path,'wb') as f:
        pickle.dump(tdict,f)
    
    # Compute Error budget using calibrated times
    calib_path = CR_times_5_qubit_path
    # no_CP = False # Use this to also get E_CP, pass it as an argument to the below function
    E, E_T, E_C, E_specs, E_leak = pr.E_vs_F_new_error_budget_parallel(ctrl,tgt,drive_frequency, 
                                                                       calib_path, pulse_function, args = args)
    
    E = np.array(E)
    E_T = np.array(E_T)
    E_C = np.array(E_C)
    E_leak = np.array(E_leak)
    
    n_spec = len(E_specs[0])
    if n_spec:
        
        E_specs_mod = []
        for i in range(n_spec):
            
            E_spec = np.array([x[i] for x in E_specs])
            E_specs_mod.append(E_spec)
        E_specs_mod = np.array(E_specs_mod)
    
    save_dir = f"./Simulation Output/ParameterSet_{param_set}"
    os.makedirs(save_dir, exist_ok=True)
    
    # Save each array to a .npy file inside the directory
    np.save(os.path.join(save_dir, f"E_c{q_sub[ctrl]}t{q_sub[tgt]}_set{param_set}_Q{q_sub}_N{N_sub}.npy"), E,  allow_pickle=True)
    np.save(os.path.join(save_dir, f"E_T_c{q_sub[ctrl]}t{q_sub[tgt]}_set{param_set}_Q{q_sub}_N{N_sub}.npy"), E_T,  allow_pickle=True)
    np.save(os.path.join(save_dir, f"E_C_c{q_sub[ctrl]}t{q_sub[tgt]}_set{param_set}_Q{q_sub}_N{N_sub}.npy"), E_C,  allow_pickle=True)
    np.save(os.path.join(save_dir, f"E_leak_c{q_sub[ctrl]}t{q_sub[tgt]}_set{param_set}_Q{q_sub}_N{N_sub}.npy"), E_leak,  allow_pickle=True)
    
    if n_spec:
        for i, E_specs_i in enumerate(E_specs_mod):
            np.save(os.path.join(save_dir, f"E_specs_{i}_c{q_sub[ctrl]}t{q_sub[tgt]}_set{param_set}_Q{q_sub}_N{N_sub}.npy"), E_specs_i,  allow_pickle=True)
    
    print("Arrays saved successfully in 'saved_arrays' directory!")
    
    
    
    if verbose:
        # Plot
        plt.semilogy(E_list,E, '.-', label = r'$E_{{CR}}$')
        # plt.semilogy(E_list,np.array(E_CP), '.-', label = r'$E_{{CP}}$')
        plt.semilogy(E_list, E_T, '.-', label = r'$E_{{T (rot)}}$')
        plt.semilogy(E_list, E_C, '.-', label = r'$E_{{C (rot)}}$')
        plt.semilogy(E_list, E_leak, '.-', label = r'$E_{{leak}}$')
        if n_spec:
            for i, E_specs_i in enumerate(E_specs_mod):
                plt.semilogy(E_list, E_specs_i, '.-', label = r'$E_{{spec}}$' + f"_{i}")
        
    

        plt.grid()
        plt.xlabel("Drive Amplitude (MHz)", fontsize = 14)
        plt.ylabel("CNOT Gate Error", fontsize = 14)
        plt.ylim(1e-4,0.1)
        plt.legend(bbox_to_anchor = (1.01,1.0), fontsize = 14)
        plt.show()
    

# %%
import time
start_time = time.time()

c_t_dict_full = {}
for i, control in enumerate(control_target):
    
    if np.count_nonzero(control):
    
        c_t_dict_full[i] = np.nonzero(control)[0]
# c_t_dict
c_t_list = []
for c in c_t_dict_full:
    for t in c_t_dict_full[c]:
        c_t_list.append([c,t])

for ctrl_bond, tgt_bond in c_t_list:
    
    q_sub_list = generate_sublists(ctrl_bond, tgt_bond)

    for q_sub in q_sub_list:
        N_sub = len(q_sub)
        w_sub = w[np.ix_(q_sub)]
        anh_sub = anh_array[np.ix_(q_sub)]
        J_sub = J[np.ix_(q_sub, q_sub)]
        control_target_sub = control_target[np.ix_(q_sub, q_sub)]

        c_t_dict = {}
        for i, control in enumerate(control_target_sub):

            if np.count_nonzero(control):

                c_t_dict[i] = np.nonzero(control)[0]


        for ctrl in c_t_dict:

            for tgt in c_t_dict[ctrl]:

                if q_sub[ctrl]==ctrl_bond and q_sub[tgt]==tgt_bond:

        #             check_error_on_bond(ctrl, tgt, verbose=True, N_sub=N_sub)
                    try:
                        check_error_on_bond(ctrl, tgt, q_sub, N_l,
                                        w_sub, anh_sub, J_sub, control_target_sub, 
                                        verbose=True, N_sub=N_sub)

                        end_time = time.time()
                        print(f"Total execution time in seconds : {end_time - start_time}")

                    except Exception as e:
                        print(f"Error occurred for ctrl={ctrl}, tgt={tgt}, qsub={q_sub}: {e}")

# %%



