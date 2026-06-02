# %% [markdown]
# Result Graph Format for N dimentions:
# 
#  NxN_{String}
# 
#  {String}:
# 
#  SSSM => Single State Single Model
# 
#  SSMM => Single State Multi Model
# 
#  MMMM => Multi State Multi Model (input initial qubit state as argument i.e., 0 or 1)

# %%
import numpy as np
import matplotlib.pyplot as plt
#import math
#import qutip as qt
from scipy.linalg import null_space
from tqdm import tqdm
#import sys
#from qucat import Network, GUI, L, J, C, R, Qcircuit
import scipy
#import numba
import pandas as pd

# %%
import torch
print(torch.__version__)
print(torch.version.cuda)
print(torch.backends.cudnn.version())

# %%
device = torch.device("cpu" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# %%
def destroy(N):
    
    return np.diag(np.sqrt(np.arange(1, N)), 1)

# %%
def matmul(x, y, device=device):
    # Convert numpy → torch, preserving complex dtype
    x_t = torch.from_numpy(x).to(device)
    y_t = torch.from_numpy(y).to(device)

    # Ensure they are complex tensors
    x_t = x_t.to(torch.cdouble)
    y_t = y_t.to(torch.cdouble)

    # Perform complex matmul
    z_t = torch.matmul(x_t, y_t)

    # Convert back to CPU NumPy array
    z = z_t.cpu().numpy()
    return z

# %%
def mesolve_multi(H, rho0, tlist, c_ops, exp_ops):

    Nt = len(tlist)
    dt = tlist[1]-tlist[0]

    exp_vals = np.empty((len(exp_ops), Nt))

    if (dt > 0.005):
        raise ValueError("rk timestep is too large, use maximum dt of 0.005")
    
    # def rhs(rho, H, c_ops):

    #     comm = -1j * (H @ rho - rho @ H)
    #     diss = np.zeros_like(rho, dtype=complex)
    #     for c in c_ops:
    #         diss += c @ rho @ c.conj().T - 0.5 * (c.conj().T @ c @ rho + rho @ c.conj().T @ c)
    #     return comm + diss

    def rhs(rho, H, c_ops):

        comm = -1j * (matmul(H ,rho) - matmul(rho , H))
        diss = np.zeros_like(rho, dtype=complex)
        for c in c_ops:
            diss += matmul(c , matmul(rho , c.conj().T)) - 0.5 * (matmul(c.conj().T , matmul(c , rho)) + matmul(rho , matmul(c.conj().T , c)))
        return comm + diss


    def rk4(rho, H, c_ops, dt):
        
        k1 = rhs(rho, H, c_ops)
        k2 = rhs(rho + dt/2 * k1, H, c_ops)
        k3 = rhs(rho + dt/2 * k2, H, c_ops)
        k4 = rhs(rho + dt * k3, H, c_ops)
        return rho + (dt/6) * (k1 + 2*k2 + 2*k3 + k4)

    for i in range(len(exp_vals)):
        exp_vals[i,0] = np.real(np.trace(matmul(rho0 , exp_ops[i])))

    rho = rho0

    for i in tqdm(range(Nt-1)):

        t = i*dt
        Heff = H + Hd(t)
        
        rho = rk4(rho, Heff, c_ops, dt)
        
        for j in range(len(exp_vals)):
            exp_vals[j,i+1] = np.real(np.trace(matmul(rho , exp_ops[j])))

            
    return exp_vals

# %%
def globalizing(Nq_, Nr_):

    global Nq,Nr, aq,ar,nq,nr,Eye, LJ,CJ,LR,CR,Cc,b, e,h,h_bar,phi0, t_kappa,T1,Tphi,c_op_list, dJ, LR_T,LJ_T,CR_T,CJ_T,CC_T


    Nq = Nq_
    Nr = Nr_
    
    aq = np.kron(destroy(Nq), np.identity(Nr))
    ar = np.kron(np.identity(Nq), destroy(Nr))
    
    nq = aq.conj().T @ aq
    nr = ar.conj().T @ ar
    Eye = np.kron(np.identity(Nq), np.identity(Nr))

    LJ = 28.8 * 10**-9
    CJ = 41.175 * 10**-15
    LR = 0.546 * 10**-9
    CR = 775.5 * 10**-15
    #LR = 0.9 * 10**-9
    #CR = 462.75 * 10**-15
    b = 0.405

    e = 1.602 * 10**-19
    h = 6.626 * 10**-34
    h_bar = h / (2 * np.pi)
    phi0 = h_bar / (2 * e)

    t_kappa = 0.5
    T1 = 10**4#10*10**3
    Tphi = 0.1*10**3

    c_op_list = [np.sqrt(1/t_kappa)*ar, np.sqrt(1/T1)*aq]

    dJ = 0.0


# %%
def init_state(init_q, init_r):

    global rho0

    Heff = Quantromon_Quad()
    evals, ekets = scipy.linalg.eigh(Heff)

    psi0 = np.zeros(ekets[0].shape, dtype=complex).reshape(-1,1)
    psi0[init_q*Nq + init_r]=1

    rho0 = psi0 @ psi0.conj().T

    
    return rho0

# %%
def Quantromon_Quad():

    EJ = phi0**2 / LJ                          / (h_bar * 10**9)
    ELR = phi0**2 / LR                         / (h_bar * 10**9)
    Ec3 = e**2 / (CR + CJ/2) * 2               / (h_bar * 10**9)
    Ec4 = e**2 / (2 * CJ)    * 2               / (h_bar * 10**9)

    EJQ = 2 * EJ
    EJR = b**2/4*EJ + ELR/2

    Z3 = np.sqrt(Ec3 / EJR)
    Z4 = np.sqrt(Ec4 / EJ)

    p3 = -1j * np.sqrt(1/(2*Z3)) * (ar - ar.conj().T)
    p4 = -1j * np.sqrt(1/(2*Z4)) * (aq - aq.conj().T)

    x3 = np.sqrt(Z3/2) * (ar + ar.conj().T)
    x4 = np.sqrt(Z4/2) * (aq + aq.conj().T)

    Hcons = (-2*EJ) * Eye

    Hcap1 = Ec3 * (p3 @ p3)
    Hcap2 = Ec4 * (p4 @ p4)

    Hind1 = EJR * (x3 @ x3) - (b**4/192*EJ) * (x3 @ x3 @ x3 @ x3)
    Hind2 = EJ * (x4 @ x4) - (EJ/12) * (x4 @ x4 @ x4 @ x4)

    Hqr = (-b**2/8*EJ) * (x3 @ x3 @ x4 @ x4) - (dJ*b*EJ) * (x3 @ x4)

    H = Hcons + Hcap1 + Hcap2 + Hind1 + Hind2 + Hqr

    wr = 7.57743602 * 2 * np.pi

    wq = 5.26539067 * 2 * np.pi

    return H


# %%
def Transmon_Quad():

    EJ = phi0**2 / LJ                          / (h_bar * 10**9)
    ELR = phi0**2 / LR                         / (h_bar * 10**9)
    Ec2 = e**2 / (CR + CJ/2) * 2               / (h_bar * 10**9)
    Ec1 = e**2 / (2 * CJ)    * 2               / (h_bar * 10**9)

    EJQ = 2 * EJ
    EJR = b**2/4*EJ + ELR/2

    delta = 2 * (np.sqrt(Ec2*EJR) - np.sqrt(Ec1*EJ))
    alphaq = Ec1 / 4
    z0 = (alphaq / (delta * (delta + alphaq)))**-1

    Ecc = b * np.sqrt(z0 * EJ / 2)
    #print(phi0**2/Ecc / (h_bar))

    Z2 = np.sqrt(Ec2 / EJR)
    Z1 = np.sqrt(Ec1 / EJ)

    p2 = -1j * np.sqrt(1/(2*Z2)) * (ar - ar.conj().T)
    p1 = -1j * np.sqrt(1/(2*Z1)) * (aq - aq.conj().T)

    x2 = np.sqrt(Z2/2) * (ar + ar.conj().T)
    x1 = np.sqrt(Z1/2) * (aq + aq.conj().T)

    Hcons = -2* EJ * Eye

    Hcap1 = Ec1 * (p1 @ p1)
    Hcap2 = Ec2 * (p2 @ p2)

    Hind1 = (EJ) * (x1 @ x1) - (EJ / 12) * (x1 @ x1 @ x1 @ x1)
    Hind2 = (EJR) * (x2 @ x2)

    Hqr = Ecc * (x1 @ x2)

    H = Hcons + Hcap1 + Hcap2 + Hind1 + Hind2 + Hqr

    return H

# %%
def Hd(t):
    return (-1.0*args['A1']*np.cos(args['wd']*t + args['phi']))*(ar + ar.conj().T)

# %%
def Multi_State_Quant(A1, wd, phi, tf, nt):

    global args
    args = {'A1':A1, 'wd':wd, 'phi':phi}

    H = Quantromon_Quad()

    En = []
    for i in range(3):
        
        q = np.zeros((Nq), dtype=complex).reshape(-1,1)
        
        q[i]=1
        idn = np.identity(Nr)
        
        En.append(np.kron((q @ q.conj().T), idn))

    global tlist
    tlist = np.linspace(0, tf, nt+1)

    En.append(nr)

    exp_ops = En

    exp_vals = np.abs(mesolve_multi(H, rho0, tlist, c_op_list, exp_ops))

    return exp_vals

# %%
def Multi_State_Trans(A1, wd, phi, tf, nt):

    global args
    args = {'A1':A1, 'wd':wd, 'phi':phi}

    H = Transmon_Quad()
    
    En = []
    for i in range(3):
        
        q = np.zeros((Nq), dtype=complex).reshape(-1,1)
        
        q[i]=1
        idn = np.identity(Nr)
        
        En.append(np.kron((q @ q.conj().T), idn))

    global tlist
    tlist = np.linspace(0, tf, nt+1)

    En.append(nr)

    exp_ops = En

    exp_vals = np.abs(mesolve_multi(H, rho0, tlist, c_op_list, exp_ops))

    return exp_vals

# %%
def plot_arrays_single(tlist,f1,f2,f3,f4,title,label1):

    fig, axs = plt.subplots(1, 4, figsize=(30, 12))  # 1 rows x 2 cols

    plt.suptitle(title, fontsize=14)
    plt.subplots_adjust(top=0.92)

    axs[1].plot(tlist, f1, color='blue', label=label1)
    axs[1].set_title("Probability of |0⟩⟨0| State")
    axs[1].legend()
    axs[1].grid(True)
    axs[1].set_xlabel("Time(ns)")
    

    axs[2].plot(tlist, f2, color='blue', label=label1)
    axs[2].set_title("Probability of |1⟩⟨1| State")
    axs[2].legend()
    axs[2].grid(True)
    axs[2].set_xlabel("Time(ns)")


    axs[3].plot(tlist, f3, color='blue', label=label1)
    axs[3].set_title("Probability of |2⟩⟨2| State")
    axs[3].legend()
    axs[3].grid(True)
    axs[3].set_xlabel("Time(ns)")

    axs[0].plot(tlist, f4, color='blue', label=label1)
    axs[0].set_title("No. of Photons in Readout")
    axs[0].legend()
    axs[0].grid(True)
    axs[0].set_xlabel("Time(ns)")

    plt.savefig("10x60_SSMM")

# %%
def plot_arrays_overlap(tlist,f1,f2,f3,f4,f5,f6,f7,f8,title,label1,label2):

    fig, axs = plt.subplots(1, 4, figsize=(30, 12))  # 1 rows x 2 cols

    plt.suptitle(title, fontsize=14)
    plt.subplots_adjust(top=0.92)

    axs[1].plot(tlist, f1, color='blue', label=label1)
    axs[1].plot(tlist, f5, color='orange', label=label2, linestyle=':')
    axs[1].set_title("Probability of |0⟩⟨0| State")
    axs[1].legend()
    axs[1].grid(True)
    axs[1].set_xlabel("Time(ns)")
    

    axs[2].plot(tlist, f2, color='blue', label=label1)
    axs[2].plot(tlist, f6, color='orange', label=label2, linestyle=':')
    axs[2].set_title("Probability of |1⟩⟨1| State")
    axs[2].legend()
    axs[2].grid(True)
    axs[2].set_xlabel("Time(ns)")


    axs[3].plot(tlist, f3, color='blue', label=label1)
    axs[3].plot(tlist, f7, color='orange', label=label2, linestyle=':')
    axs[3].set_title("Probability of |2⟩⟨2| State")
    axs[3].legend()
    axs[3].grid(True)
    axs[3].set_xlabel("Time(ns)")

    axs[0].plot(tlist, f4, color='blue', label=label1)
    axs[0].plot(tlist, f8, color='orange', label=label2, linestyle=':')
    axs[0].set_title("No. of Photons in Readout")
    axs[0].legend()
    axs[0].grid(True)
    axs[0].set_xlabel("Time(ns)")

    plt.savefig("10x10_SSMM")

# %%
def run_SSSM():

    globalizing(10,10)
    init_state(0,0)

    tf = 10
    nt = int(0.4*10**4)
    A = 2.0


    Q = Quantromon_Quad()
    evals2, ekets2 = scipy.linalg.eigh(Q)
    wd = ((evals2 - evals2[0])/(2*np.pi))[2] * 2 * np.pi



    exp_vals_Quant = Multi_State_Quant(0.0,wd,0,tf,nt)

    Q_00 = np.abs(exp_vals_Quant[0,:] - 1)
    Q_10 = exp_vals_Quant[1,:]
    Q_20 = exp_vals_Quant[2,:]

    Q_30 = exp_vals_Quant[3,:]



    exp_vals_Quant = Multi_State_Quant(A,wd,0,tf,nt)

    Quant_0 = exp_vals_Quant[0,:]
    Quant_1 = exp_vals_Quant[1,:]
    Quant_2 = exp_vals_Quant[2,:]

    Quant_3 = exp_vals_Quant[3,:]

    Quant_0 = np.abs(Quant_0 - Q_00)
    Quant_1 = np.abs(Quant_1 - Q_10)
    Quant_2 = np.abs(Quant_2 - Q_20)

    Quant_3 = np.abs(Quant_3 - Q_30)

    
    tot_arr = np.array([Quant_0, Quant_1, Quant_2, Quant_3])
    tot_arr = np.transpose(tot_arr)
    labels = np.array(['Quantromon 0', 'Quantromon 1', 'Quantromon 2', 'Quantromon Readout'])

    data = pd.DataFrame(tot_arr, columns=labels)

    data.to_csv('Run_Data.csv', index=True)


    A1_val = args['A1']
    plot_arrays_single(tlist, Quant_0, Quant_1, Quant_2, Quant_3,
                        f'Quantromon and Transmon Models\nQuantromon Asymmetry = {dJ}, $A_{{drive}} = {A1_val}$ GHz, $T_1$ = {t_kappa} ns, (Nq, Nr) = ({Nq}, {Nr})', 
                        'Quantromon')
    
    return data

# %%
def run_SSMM():

    globalizing(10,10)
    init_state(0,0)

    tf = 10
    nt = int(0.4*10**4)
    A = 2.0 #8.94427191
    

    Q = Quantromon_Quad()
    evals2, ekets2 = scipy.linalg.eigh(Q)
    wd = ((evals2 - evals2[0])/(2*np.pi))[2] * 2 * np.pi


    exp_vals_Quant = Multi_State_Quant(0.0,wd,0,tf,nt)

    Q_00 = np.abs(exp_vals_Quant[0,:] - 1)
    Q_10 = exp_vals_Quant[1,:]
    Q_20 = exp_vals_Quant[2,:]

    Q_30 = exp_vals_Quant[3,:]



    exp_vals_Quant = Multi_State_Quant(A,wd,0,tf,nt)

    Quant_0 = exp_vals_Quant[0,:]
    Quant_1 = exp_vals_Quant[1,:]
    Quant_2 = exp_vals_Quant[2,:]

    Quant_3 = exp_vals_Quant[3,:]

    Quant_0 = np.abs(Quant_0 - Q_00)
    Quant_1 = np.abs(Quant_1 - Q_10)
    Quant_2 = np.abs(Quant_2 - Q_20)

    Quant_3 = np.abs(Quant_3 - Q_30)



    T = Transmon_Quad()
    evals1, ekets1 = scipy.linalg.eigh(Q)
    wd_T = ((evals1 - evals1[0])/(2*np.pi))[2] * 2 * np.pi

    exp_vals_Trans = Multi_State_Trans(0.0,wd_T,0,tf,nt)

    T_00 = np.abs(exp_vals_Trans[0,:] - 1)
    T_10 = exp_vals_Trans[1,:]
    T_20 = exp_vals_Trans[2,:]

    T_30 = exp_vals_Trans[3,:]



    exp_vals_Trans = Multi_State_Trans(A,wd,0,tf,nt)

    Trans_0 = exp_vals_Trans[0,:]
    Trans_1 = exp_vals_Trans[1,:]
    Trans_2 = exp_vals_Trans[2,:]

    Trans_3 = exp_vals_Trans[3,:]

    Trans_0 = np.abs(Trans_0 - T_00)
    Trans_1 = np.abs(Trans_1 - T_10)
    Trans_2 = np.abs(Trans_2 - T_20)
    
    Trans_3 = np.abs(Trans_3 - T_30)


    tot_arr = np.array([Quant_0, Quant_1, Quant_2, Quant_3, Trans_0, Trans_1, Trans_2, Trans_3])
    tot_arr = np.transpose(tot_arr)
    labels = np.array(['Quantromon 0', 'Quantromon 1', 'Quantromon 2', 'Quantromon Readout', 
                       'Transmon 0', 'Transmon 1', 'Transmon 2', 'Transmon Readout'])

    data = pd.DataFrame(tot_arr, columns=labels)

    data.to_csv('Run_Data_DT08_C.csv', index=True)



    A1_val = args['A1']
    plot_arrays_overlap(tlist, Quant_0, Quant_1, Quant_2, Quant_3, Trans_0, Trans_1, Trans_2, Trans_3,
                        f'Quantromon and Transmon Models\nQuantromon Asymmetry = {dJ}, $A_{{drive}} = {A1_val}$ GHz, $T_1$ = {t_kappa} ns, (Nq, Nr) = ({Nq}, {Nr})', 
                        'Quantromon','Transmon')

    return data

# %%
data = run_SSMM()
data.head()

# %%



