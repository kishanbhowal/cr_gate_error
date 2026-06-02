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
import torch
import torchdiffeq
import torch
from torchdiffeq import odeint

# %%
def rhs(rho, H, c_ops):

    comm = -1j * (matmul(H, rho) - matmul(rho ,H))
    diss = np.zeros_like(rho, dtype=complex)
    for c in c_ops:
        diss += matmul(c , matmul(rho , c.conj().T)) - 0.5 * (matmul(c.conj().T , matmul(c ,rho)) + matmul(rho , matmul(c.conj().T , c)))
    return comm + diss

class MasterEquation(torch.nn.Module):
    def __init__(self, H, c_ops):
        super().__init__()
        self.H = H
        self.c_ops = c_ops

    def forward(self, t, rho):
        # rhs must return drho/dt
        return rhs(rho, self.H, self.c_ops)


# %%
device = torch.device("mps" if torch.cuda.is_available() else "cuda")
print(f"Using device: {device}")


# %%
def destroy(N):
    
    return np.diag(np.sqrt(np.arange(1, N)), 1)

# %%
# def matmul( x, y):
#     x = torch.from_numpy(x)
#     y = torch.from_numpy(y)

#     x = torch.complex(x)
#     y = torch.complex(y)

#     # print(x.shape)
#     # print(y.shape)

#     z = torch.matmul(x,y).to(device)
#     # z = real_to_complex(z)
#     z = z.numpy()
#     return z

# %%
def matmul(x, y, device='cpu'):
    # Convert numpy → torch, preserving complex dtype
    x_t = torch.from_numpy(x).to(device)
    y_t = torch.from_numpy(y).to(device)

    # Ensure they are complex tensors
    x_t = x_t.to(torch.cdouble )
    y_t = y_t.to(torch.cdouble)

    # Perform complex matmul
    z_t = torch.matmul(x_t, y_t)

    # Convert back to CPU NumPy array
    z = z_t.cpu().numpy()
    return z

# %%
def mesolve(H, rho0, tlist, c_ops, exp_ops):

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

        comm = -1j * (matmul(H, rho) - matmul(rho ,H))
        diss = np.zeros_like(rho, dtype=complex)
        for c in c_ops:
            diss += matmul(c , matmul(rho , c.conj().T)) - 0.5 * (matmul(c.conj().T , matmul(c ,rho)) + matmul(rho , matmul(c.conj().T , c)))
        return comm + diss

#TRY TORCHDIFFEQ
    def rk4(rho, H, c_ops, dt):
        
        k1 = rhs(rho, H, c_ops)
        k2 = rhs(rho + dt/2 * k1, H, c_ops)
        k3 = rhs(rho + dt/2 * k2, H, c_ops)
        k4 = rhs(rho + dt * k3, H, c_ops)
        return rho + (dt/6) * (k1 + 2*k2 + 2*k3 + k4)
    
       # rho at t = dt


    for i in range(len(exp_vals)):
        exp_vals[i,0] = np.real(np.trace(matmul(rho0 , exp_ops[i])))

    rho = rho0

    for i in tqdm(range(Nt-1)):

        t = i*dt
        Heff = H + Hd(t)
        
        rho = rk4(rho, Heff, c_ops, dt)
        
        for j in range(len(exp_vals)):
            exp_vals[j,i+1] = np.real(np.trace(matmul(rho ,exp_ops[j])))

            
    return exp_vals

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

    for i in range(Nt-1):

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

    LJ = 15.0 * 10**-9
    CJ = 56.88 * 10**-15
    LR = 0.546 * 10**-9
    CR = 781.8 * 10**-15
    Cc = 1 * 10**-15
    b = 0.405

    e = 1.602 * 10**-19
    h = 6.626 * 10**-34
    h_bar = h / (2 * np.pi)
    phi0 = h_bar / (2 * e)

    t_kappa = 0.5
    T1 = 10**4
    Tphi = 0.1*10**3

    c_op_list = [np.sqrt(1/t_kappa)*ar, np.sqrt(1/T1)*aq]

    dJ = 0.0

    #Faithful Transmon Parameters

    LR_T = 0.5443749021016266 * 1e-9 #nH
    LJ_T = 7.5              * 1e-9 #nH

    CJ_T = 31.50641339021600 * 1e-15 #fF
    CR_T = 786.7801899722380  * 1e-15 #fF
    CC_T = 91.85670518313977  * 1e-15 #fF

# %%
def init_state(init_q, init_r):

    global rho0

    Heff = Quantromon_Quad()[0]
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

    return (H, wr, wq)


# %%
def Transmon_Quad():

    wr = 7.57817827 * 2 * np.pi
    wq = 5.26539067 * 2 * np.pi

    A = CJ_T + CC_T
    B = CR_T + CC_T
    C = CC_T

    D = A*B - C**2

    Ec1 = 2*e**2 * B/D                /(h_bar * 10**9)
    Ec2 = 2*e**2 * A/D                /(h_bar * 10**9)

    Ecc = 4*e**2 * C/D                /(h_bar * 10**9)

    EJ = (phi0)**2 / LJ_T             /(h_bar * 10**9)
    ELR = (phi0)**2 / (2*LR_T)            /(h_bar * 10**9)

    p1 = -1j * np.sqrt(np.sqrt(EJ/(8*Ec1))) * (aq - aq.conj().T)
    p2 = -1j * np.sqrt(np.sqrt(ELR/(4*Ec2))) * (ar - ar.conj().T)

    x1 = np.sqrt(np.sqrt(Ec1/(2*EJ))) * (aq + aq.conj().T)
    x2 = np.sqrt(np.sqrt(Ec2/(4*ELR))) * (ar + ar.conj().T)

    Hcons = -EJ * Eye

    Hcap1 = Ec1 * (p1 @ p1)
    Hcap2 = Ec2 * (p2 @ p2)

    Hind1 = (EJ/2) * (x1 @ x1) - (EJ / 24) * (x1 @ x1 @ x1 @ x1)
    Hind2 = (ELR) * (x2 @ x2)

    Hqr = Ecc * (x1 @ x2)

    H = Hcons + Hcap1 + Hcap2 + Hind1 + Hind2 + Hqr

    return (H, wr, wq)

# %%
def Hd(t):
    return (-1.0*args['A1']*np.cos(args['wd']*t + args['phi']))*(ar + ar.conj().T)

# %%
def Single_State_Quant(A1, wd, phi, tf, nt):

    global args
    args = {'A1':A1, 'wd':wd, 'phi':phi}

    H = Quantromon_Quad()[0]
    
    q = np.zeros((Nq), dtype=complex).reshape(-1,1)
    q[1]=1
    idn = np.identity(Nr)
    E = np.kron((q @ q.conj().T), idn)

    global tlist
    tlist = np.linspace(0, tf, nt+1)

    exp_ops = [E, nr]

    exp_vals = mesolve(H, rho0, tlist, c_op_list, exp_ops)

    return exp_vals

# %%
def Single_State_Trans(A1, wd, phi, tf, nt):

    global args
    args = {'A1':A1, 'wd':wd, 'phi':phi}

    H = Transmon_Quad()[0]
    
    q = np.zeros((Nq), dtype=complex).reshape(-1,1)
    q[1]=1
    idn = np.identity(Nr)
    E = np.kron((q @ q.conj().T), idn)

    global tlist
    tlist = np.linspace(0, tf, nt+1)

    exp_ops = [E, nr]

    exp_vals = mesolve(H, rho0, tlist, c_op_list, exp_ops)

    return exp_vals

# %%
def Multi_State_Quant(A1, wd, phi, tf, nt):

    global args
    args = {'A1':A1, 'wd':wd, 'phi':phi}

    H = Quantromon_Quad()[0]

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

    exp_vals = mesolve_multi(H, rho0, tlist, c_op_list, exp_ops)

    return exp_vals

# %%
def Multi_State_Trans(A1, wd, phi, tf, nt):

    global args
    args = {'A1':A1, 'wd':wd, 'phi':phi}

    H = Transmon_Quad()[0]
    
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

    exp_vals = mesolve_multi(H, rho0, tlist, c_op_list, exp_ops)

    return exp_vals

# %%
def plot_arrays_single(tlist,f1,f2,title):

    fig, axs = plt.subplots(1, 2, figsize=(18, 12))  # 1 rows x 2 cols

    plt.suptitle(title, fontsize=14)
    plt.subplots_adjust(top=0.92)

    axs[0].plot(tlist, f1, color='blue')
    axs[0].set_title("Number of Photons in Readout")
    axs[0].grid(True)
    axs[0].set_xlabel("Time(ns)")
    

    axs[1].plot(tlist, f2, color='orange')
    axs[1].set_title("State Overlap |1⟩⟨1|")
    axs[1].grid(True)
    axs[1].set_xlabel("Time(ns)")

    plt.savefig("10x10_SSSM")

# %%
def plot_arrays_overlap(tlist,f1,f2,f3,f4,title,label1,label2,label3,label4):

    fig, axs = plt.subplots(1, 2, figsize=(18, 12))  # 1 rows x 2 cols

    plt.suptitle(title, fontsize=14)
    plt.subplots_adjust(top=0.92)

    axs[0].plot(tlist, f1, color='blue', label=label1)
    axs[0].plot(tlist, f3, color='orange', label=label3, linestyle=':')
    axs[0].set_title("Number of Photons in Readout")
    axs[0].legend()
    axs[0].grid(True)
    axs[0].set_xlabel("Time(ns)")
    

    axs[1].plot(tlist, f2, color='blue', label=label2)
    axs[1].plot(tlist, f4, color='orange', label=label4, linestyle=':')
    axs[1].set_title("State Overlap |1⟩⟨1|")
    axs[1].legend()
    axs[1].grid(True)
    axs[1].set_xlabel("Time(ns)")

    plt.savefig("10x10_SSMM")

# %%
def plot_arrays_multi(tlist,f1,f2,f3,f4,f5,f6,title,label1,label2,label3,label4,label5,label6):

    fig, axs = plt.subplots(1, 3, figsize=(20, 12))  # 3 rows x 2 cols

    plt.suptitle(title, fontsize=14)
    plt.subplots_adjust(top=0.92)

    axs[0].plot(tlist, f1, color='blue', label=label1)
    axs[0].plot(tlist, f2, color='orange', linestyle='-', label=label2)
    axs[0].set_title("State Overlap |0⟩⟨0|")
    axs[0].legend()
    axs[0].grid(True)
    axs[0].set_xlabel("Photon_Number")
    
    axs[1].plot(tlist, f3, color='blue', label=label3)
    axs[1].plot(tlist, f4, color='orange', linestyle='-', label=label4)
    axs[1].set_title("State Overlap |1⟩⟨1|")
    axs[1].legend()
    axs[1].grid(True)
    axs[1].set_xlabel("Photon_Number")

    axs[2].plot(tlist, f5, color='blue', label=label5)
    axs[2].plot(tlist, f6, color='orange', linestyle='-', label=label6)
    axs[2].set_title("State Overlap |2⟩⟨2|")
    axs[2].legend()
    axs[2].grid(True)
    axs[2].set_xlabel("Readout Photon Number")

    plt.savefig("7x40_MMMM_1")

# %%
def run_SSSM():

    globalizing(7,40)
    init_state(0,0)

    tf = 10
    nt = int(8*10**3)
    A = 10.0
    wd = Quantromon_Quad()[1]



    exp_vals_Quant = Single_State_Quant(0.0,wd,0,tf,nt)

    Q_nq0 = exp_vals_Quant[0,:]
    Q_nr0 = exp_vals_Quant[1,:]



    exp_vals_Quant = Single_State_Quant(A,wd,0,tf,nt)

    Quant_NPQ = exp_vals_Quant[0,:]
    Quant_NPR = exp_vals_Quant[1,:]

    Quant_NPQ = Quant_NPQ - Q_nq0
    Quant_NPR = Quant_NPR - Q_nr0



    A1_val = args['A1']
    plot_arrays_single(tlist, Quant_NPR, Quant_NPQ, 
                        f'Quantromon Model\nQuantromon Asymmetry = {dJ}, $A_{{drive}} = {A1_val}$ GHz, $T_1$ = {t_kappa} ns, (Nq, Nr) = ({Nq}, {Nr})')

# %%
def run_SSMM():

    globalizing(10,10)
    init_state(0,0)

    tf = 10
    nt = int(4*10**3)
    A = 3.0
    wd = Quantromon_Quad()[1]



    exp_vals_Quant = Single_State_Quant(0.0,wd,0,tf,nt)

    Q_nq0 = exp_vals_Quant[0,:]
    Q_nr0 = exp_vals_Quant[1,:]



    exp_vals_Quant = Single_State_Quant(A,wd,0,tf,nt)

    Quant_NPQ = exp_vals_Quant[0,:]
    Quant_NPR = exp_vals_Quant[1,:]

    Quant_NPQ = Quant_NPQ - Q_nq0
    Quant_NPR = Quant_NPR - Q_nr0



    wd_T = Transmon_Quad()[1]

    exp_vals_Trans = Single_State_Trans(0.0,wd_T,0,tf,nt)

    T_nq0 = exp_vals_Trans[0,:]
    T_nr0 = exp_vals_Trans[1,:]

    exp_vals_Trans = Single_State_Trans(A,wd,0,tf,nt)

    Trans_NPQ = exp_vals_Trans[0,:]
    Trans_NPR = exp_vals_Trans[1,:]

    Trans_NPQ = Trans_NPQ - T_nq0
    Trans_NPR = Trans_NPR - T_nr0

    A1_val = args['A1']
    plot_arrays_overlap(tlist, Quant_NPR, Quant_NPQ, Trans_NPR, Trans_NPQ, 
                        f'Quantromon and Transmon Models\nQuantromon Asymmetry = {dJ}, $A_{{drive}} = {A1_val}$ GHz, $T_1$ = {t_kappa} ns, (Nq, Nr) = ({Nq}, {Nr})', 
                        'Quantromon','Quantromon','Transmon','Transmon')

# %%
def run_MMMM_0():

    globalizing(10,40)
    init_state(0,0)

    wd1 = Quantromon_Quad()[1]

    wd2 = Transmon_Quad()[1]

    nA = 20
    A_arr = np.linspace(0.0,10.0,nA+1)

    state_exps_Quant = np.empty((3,nA+1))
    state_exps_Trans = np.empty((3,nA+1))
    photon_number = np.empty((nA+1))

    tf = 5
    nt = int(20*10**3)
    phi=0

    exp_vals_Quant = Multi_State_Quant(A_arr[0],wd1,phi,tf,nt)

    vaccum_00_Quant = exp_vals_Quant[0,:] 
    vaccum_11_Quant = exp_vals_Quant[1,:]
    vaccum_22_Quant = exp_vals_Quant[2,:]

    state_exps_Quant[0,0] = np.mean((exp_vals_Quant + 1 - vaccum_00_Quant)[0,int(0.9*nt):])
    state_exps_Quant[1,0] = np.mean((exp_vals_Quant - vaccum_11_Quant)[1,int(0.9*nt):])
    state_exps_Quant[2,0] = np.mean((exp_vals_Quant - vaccum_22_Quant)[2,int(0.9*nt):])
    photon_number[0] = np.mean(exp_vals_Quant[3,int(0.9*nt):])


    for i in tqdm(range(1,nA+1)):
        
        exp_vals_Quant = Multi_State_Quant(A_arr[i],wd1,phi,tf,nt)

        exp_vals_Quant[0,:] = exp_vals_Quant[0,:] + 1 - vaccum_00_Quant
        exp_vals_Quant[1,:] = exp_vals_Quant[1,:] - vaccum_11_Quant
        exp_vals_Quant[2,:] = exp_vals_Quant[2,:] - vaccum_22_Quant

        state_exps_Quant[0,i] = np.mean(exp_vals_Quant[0,int(0.9*nt):])
        state_exps_Quant[1,i] = np.mean(exp_vals_Quant[1,int(0.9*nt):])
        state_exps_Quant[2,i] = np.mean(exp_vals_Quant[2,int(0.9*nt):])
        photon_number[i] = np.mean(exp_vals_Quant[3,int(0.9*nt):])


    exp_vals_Trans = Multi_State_Trans(A_arr[0],wd2,phi,tf,nt)

    vaccum_00_Trans = exp_vals_Trans[0,:] 
    vaccum_11_Trans = exp_vals_Trans[1,:]
    vaccum_22_Trans = exp_vals_Trans[2,:]

    state_exps_Trans[0,0] = np.mean((exp_vals_Trans + 1 - vaccum_00_Trans)[0,int(0.9*nt):])
    state_exps_Trans[1,0] = np.mean((exp_vals_Trans - vaccum_11_Trans)[1,int(0.9*nt):])
    state_exps_Trans[2,0] = np.mean((exp_vals_Trans - vaccum_22_Trans)[2,int(0.9*nt):])


    for i in tqdm(range(1,nA+1)):
        
        exp_vals_Trans = Multi_State_Trans(A_arr[i],wd2,phi,tf,nt)

        exp_vals_Trans[0,:] = exp_vals_Trans[0,:] + 1 - vaccum_00_Trans
        exp_vals_Trans[1,:] = exp_vals_Trans[1,:] - vaccum_11_Trans
        exp_vals_Trans[2,:] = exp_vals_Trans[2,:] - vaccum_22_Trans

        state_exps_Trans[0,i] = np.abs(np.mean(exp_vals_Trans[0,int(0.9*nt):]))
        state_exps_Trans[1,i] = np.abs(np.mean(exp_vals_Trans[1,int(0.9*nt):]))
        state_exps_Trans[2,i] = np.abs(np.mean(exp_vals_Trans[2,int(0.9*nt):]))

    return (photon_number, state_exps_Quant, state_exps_Trans)

    

# %%
def run_MMMM_1():

    globalizing(10,40)
    init_state(1,0)

    wd1 = Quantromon_Quad()[1]

    wd2 = Transmon_Quad()[1]

    nA = 10
    A_arr = np.linspace(0.0,10.0,nA+1)

    state_exps_Quant = np.empty((3,nA+1))
    state_exps_Trans = np.empty((3,nA+1))
    photon_number = np.empty((nA+1))

    tf = 5
    nt = int(8*10**3)
    phi=0

    exp_vals_Quant = Multi_State_Quant(A_arr[0],wd1,phi,tf,nt)

    vaccum_00_Quant = exp_vals_Quant[0,:] 
    vaccum_11_Quant = exp_vals_Quant[1,:]
    vaccum_22_Quant = exp_vals_Quant[2,:]

    state_exps_Quant[0,0] = np.mean((exp_vals_Quant - vaccum_00_Quant)[0,int(0.9*nt):])
    state_exps_Quant[1,0] = np.mean((exp_vals_Quant + 1 - vaccum_11_Quant)[1,int(0.9*nt):])
    state_exps_Quant[2,0] = np.mean((exp_vals_Quant - vaccum_22_Quant)[2,int(0.9*nt):])
    photon_number[0] = np.mean(exp_vals_Quant[3,int(0.9*nt):])


    for i in tqdm(range(1,nA+1)):
        
        exp_vals_Quant = Multi_State_Quant(A_arr[i],wd1,phi,tf,nt)

        exp_vals_Quant[0,:] = exp_vals_Quant[0,:] - vaccum_00_Quant
        exp_vals_Quant[1,:] = exp_vals_Quant[1,:] + 1 - vaccum_11_Quant
        exp_vals_Quant[2,:] = exp_vals_Quant[2,:] - vaccum_22_Quant

        state_exps_Quant[0,i] = np.mean(exp_vals_Quant[0,int(0.9*nt):])
        state_exps_Quant[1,i] = np.mean(exp_vals_Quant[1,int(0.9*nt):])
        state_exps_Quant[2,i] = np.mean(exp_vals_Quant[2,int(0.9*nt):])
        photon_number[i] = np.mean(exp_vals_Quant[3,int(0.9*nt):])


    exp_vals_Trans = Multi_State_Trans(A_arr[0],wd2,phi,tf,nt)

    vaccum_00_Trans = exp_vals_Trans[0,:] 
    vaccum_11_Trans = exp_vals_Trans[1,:]
    vaccum_22_Trans = exp_vals_Trans[2,:]

    state_exps_Trans[0,0] = np.mean((exp_vals_Trans - vaccum_00_Trans)[0,int(0.9*nt):])
    state_exps_Trans[1,0] = np.mean((exp_vals_Trans + 1 - vaccum_11_Trans)[1,int(0.9*nt):])
    state_exps_Trans[2,0] = np.mean((exp_vals_Trans - vaccum_22_Trans)[2,int(0.9*nt):])


    for i in tqdm(range(1,nA+1)):
        
        exp_vals_Trans = Multi_State_Trans(A_arr[i],wd2,phi,tf,nt)

        exp_vals_Trans[0,:] = exp_vals_Trans[0,:] - vaccum_00_Trans
        exp_vals_Trans[1,:] = exp_vals_Trans[1,:] + 1 - vaccum_11_Trans
        exp_vals_Trans[2,:] = exp_vals_Trans[2,:] - vaccum_22_Trans

        state_exps_Trans[0,i] = np.abs(np.mean(exp_vals_Trans[0,int(0.9*nt):]))
        state_exps_Trans[1,i] = np.abs(np.mean(exp_vals_Trans[1,int(0.9*nt):]))
        state_exps_Trans[2,i] = np.abs(np.mean(exp_vals_Trans[2,int(0.9*nt):]))


    return (photon_number, state_exps_Quant, state_exps_Trans)


# %%
def run_MMMM(init):

    if (init == 0):

        result = run_MMMM_0()

        photon_number = result[0]
        state_exps_Quant = result[1]
        state_exps_Trans = result[2]
        
        A1_val = args['A1']
        plot_arrays_multi(photon_number, state_exps_Quant[0,:], state_exps_Trans[0,:], state_exps_Quant[1,:], state_exps_Trans[1,:], state_exps_Quant[2,:], state_exps_Trans[2,:],
                f'Quantromon and Transmon Model Readout Photon Number Sweep\nQuantromon Asymmetry = {dJ}, $A_{{max drive}} = {A1_val}$ GHz, $T_1$ = {t_kappa*10} ns, (Nq, Nr) = ({Nq}, {Nr})', 
                'Quantromon','Transmon','Quantromon','Transmon','Quantromon','Transmon')
    
    elif (init == 1):

        result = run_MMMM_1()

        photon_number = result[0]
        state_exps_Quant = result[1]
        state_exps_Trans = result[2]

        A1_val = args['A1']
        plot_arrays_multi(photon_number, state_exps_Quant[0,:], state_exps_Trans[0,:], state_exps_Quant[1,:], state_exps_Trans[1,:], state_exps_Quant[2,:], state_exps_Trans[2,:],
                f'Quantromon and Transmon Model Readout Photon Number Sweep\nQuantromon Asymmetry = {dJ}, $A_{{max drive}} = {A1_val}$ GHz, $T_1$ = {t_kappa*10} ns, (Nq, Nr) = ({Nq}, {Nr})', 
                'Quantromon','Transmon','Quantromon','Transmon','Quantromon','Transmon')
    

# %%
run_SSMM()

# %%


# %%



