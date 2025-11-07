import sympy as sp
import numpy as np
from scipy.optimize import fsolve
import matplotlib.cm as cm
from matplotlib import colors
from matplotlib import rc
import matplotlib.pyplot as plt 


# Symbols for Yukawas (up and down)
yt, yb, ys, yc = sp.symbols('yt yb ys yc', real=True, positive=True)

# CKM mixing matrix squared abs. elements (X,Y,Z,W)
W = sp.symbols('W', real=True)

# Gauge couplings (SM-like)
g1, g2, g3 = sp.symbols('g1 g2 g3', real=True, positive=True)

# Constants
pi = np.pi

def beta_yt_func(yt_, yb_, ys_, yc_, W_, g1_, g2_, g3_):
    beta_yt = (yt_/(16*pi**2)) * (
        9/2*yt_**2+ 3/2*yb_**2*(2-W_)+3/2*ys_**2*(1+W_)+3*yc_**2-9/4*g2_**2-8*g3_**2-17/12*g1_**2
    )
    return beta_yt

def beta_yc_func(yt_, yb_, ys_, yc_, W_, g1_, g2_, g3_):
    beta_yc = (yc_/(16*pi**2)) * (
        9/2*yc_**2+ 3/2*ys_**2*(2-W_)+3/2*yb_**2*(1+W_)+3*yt_**2-9/4*g2_**2-8*g3_**2-17/12*g1_**2
    )
    return beta_yc

def beta_yb_func(yt_, yb_, ys_, yc_, W_, g1_, g2_, g3_):
    beta_yb = (yb_/(16*pi**2)) * (
        9/2*yb_**2+3/2*yt_**2*(2-W_)+3*ys_**2+3/2*yc_**2*(1+W_)-9/4*g2_**2-8*g3_**2-5/12*g1_**2
    )
    return beta_yb

def beta_ys_func(yt_, yb_, ys_, yc_, W_, g1_, g2_, g3_):
    beta_ys = (ys_/(16*pi**2)) * (
        9/2*ys_**2+ 3/2*yc_**2*(2-W_)+3*yb_**2+3/2*yt_**2*(1+W_)-9/4*g2_**2-8*g3_**2-5/12*g1_**2
    )
    return beta_ys


# Now the CKM beta functions (dXdt, dYdt, dZdt, dWdt)
# I'll define them using the formulas you provided:

def beta_W(yt_, yb_, ys_, yc_, W_):
    betaW = (3/(16*pi**2))*W_*(W_-1)*((yt_**2+yc_**2)*(yb_**2-ys_**2)/(yt_**2-yc_**2)+(yb_**2+ys_**2)*(yt_**2-yc_**2)/(yb_**2-ys_**2))
    return betaW

# Wrap all beta functions into a vector function for root finding

def beta_system(vars):
    yt_, yb_, ys_, yc_, W_= vars
    
    # For gauge couplings, pick some fixed values (example: SM at MZ scale)
    
    betas = [
        beta_yc_func(yt_, yb_, ys_, yc_, W_, g1_, g2_, g3_),
        beta_yt_func(yt_, yb_, ys_, yc_, W_, g1_, g2_, g3_),
        beta_ys_func(yt_, yb_, ys_, yc_, W_, g1_, g2_, g3_),
        beta_yb_func(yt_, yb_, ys_, yc_, W_, g1_, g2_, g3_),
        beta_W(yt_, yb_, ys_, yc_, W_)
    ]
    return betas

def beta_system_simp(vars):
    yt_, yb_, W_= vars
    
    # For gauge couplings, pick some fixed values (example: SM at MZ scale)
    
    betas = [
        beta_yt_func(yt_, yb_, ys_, yc_, W_, g1_, g2_, g3_),
        beta_yb_func(yt_, yb_, ys_, yc_, W_, g1_, g2_, g3_),
        beta_W(yt_, yb_, ys_, yc_, W_)
    ]
    return betas

W0 = 0.9 #(0.97320)**2
g1_ = 0.357
g2_ = 0.652
g3_ = 1.221

# Initial guess for the variables (example)
#initial_guess = [1.0, 0.9, 2e-1, 1e-1, W0]
initial_guess = [1.0, 1e-3, W0]


g1_list=np.linspace(0,1,10)

'''
# Solve the system where all betas vanish (fixed points)
sol = fsolve(beta_system, initial_guess)

print("Fixed point solution:")
print(f"yt={sol[0]:.5e}, yb={sol[1]:.5e}, yc={sol[2]:.5e}, ys={sol[3]:.5e}")
'''

ys_ = 1e-5
yc_ = 1e-3

W_list = []
yt_list=[]
yb_list=[]

i=0
for g1_ in g1_list:
    W0 = W
    sol = fsolve(beta_system_simp, initial_guess)
    yt_list.append(sol[0])
    yb_list.append(sol[1])
    W_list.append(sol[2])
    i+=1
    print(i)

cmap = cm.viridis
norm = colors.Normalize(vmin=min(g1_list), vmax=max(g1_list))
color = cmap(norm(g1_list))
plt.scatter(yb_list,yt_list,color=color)
plt.xscale('log')
plt.yscale('log')
sm = cm.ScalarMappable(norm=norm, cmap=cmap)
cbar = plt.colorbar(sm)
#cbar.ax.set_ylabel(r'$\log_{10}(g_{h\phi})$',fontsize=18)
cbar.ax.tick_params(labelsize=16)
plt.show()    
