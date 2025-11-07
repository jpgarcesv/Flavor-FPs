import sympy as sp
import numpy as np
from scipy.optimize import fsolve
import matplotlib.cm as cm
from matplotlib import colors
from matplotlib import rc
import matplotlib.pyplot as plt 


# Symbols for Yukawas (up and down)
yu, yc, yt = sp.symbols('yu yc yt', real=True, positive=True)
yd, ys, yb = sp.symbols('yd ys yb', real=True, positive=True)

# CKM mixing matrix squared abs. elements (X,Y,Z,W)
X, Y, Z, W = sp.symbols('X Y Z W', real=True)

# Gauge couplings (SM-like)
g1, g2, g3 = sp.symbols('g1 g2 g3', real=True, positive=True)

# Constants
pi = sp.pi

# Beta functions for up-type Yukawas
def beta_yu_func(yu_, yc_, yt_, yd_, ys_, yb_, X_, Y_, Z_, W_, g1_, g2_, g3_):
    # Yukawa sums
    sum_yu2 = yu_**2 + yc_**2 + yt_**2
    sum_yd2 = yd_**2 + ys_**2 + yb_**2
    
    beta_yu = (yu_/(16*pi**2)) * (
        3*sum_yu2 + 3*sum_yd2 + (3/2)*yu_**2
        - (17/20)*g1_**2 - (9/4)*g2_**2 - 8*g3_**2
        - (3/2)*(yd_**2 * X_ + ys_**2 * Y_)  # example mixing terms
    )
    return beta_yu

# Similarly define beta_yc, beta_yt, beta_yd, beta_ys, beta_yb
# For brevity, I'll define all 6 together with placeholders for mixing terms

def beta_yc_func(yu_, yc_, yt_, yd_, ys_, yb_, X_, Y_, Z_, W_, g1_, g2_, g3_):
    sum_yu2 = yu_**2 + yc_**2 + yt_**2
    sum_yd2 = yd_**2 + ys_**2 + yb_**2
    beta_yc = (yc_/(16*pi**2)) * (
        3*sum_yu2 + 3*sum_yd2 + (3/2)*yc_**2
        - (17/20)*g1_**2 - (9/4)*g2_**2 - 8*g3_**2
        - (3/2)*(yd_**2 * Z_ + yb_**2 * W_)
    )
    return beta_yc

def beta_yt_func(yu_, yc_, yt_, yd_, ys_, yb_, X_, Y_, Z_, W_, g1_, g2_, g3_):
    sum_yu2 = yu_**2 + yc_**2 + yt_**2
    sum_yd2 = yd_**2 + ys_**2 + yb_**2
    beta_yt = (yt_/(16*pi**2)) * (
        3*sum_yu2 + 3*sum_yd2 + (3/2)*yt_**2
        - (17/20)*g1_**2 - (9/4)*g2_**2 - 8*g3_**2
        - (3/2)*(ys_**2 * (1 - X_ - Y_) + yb_**2 * (1 - Z_ - W_))
    )
    return beta_yt

def beta_yd_func(yu_, yc_, yt_, yd_, ys_, yb_, X_, Y_, Z_, W_, g1_, g2_, g3_):
    sum_yu2 = yu_**2 + yc_**2 + yt_**2
    sum_yd2 = yd_**2 + ys_**2 + yb_**2
    beta_yd = (yd_/(16*pi**2)) * (
        3*sum_yu2 + 3*sum_yd2 + (3/2)*yd_**2
        - (1/4)*g1_**2 - (9/4)*g2_**2 - 8*g3_**2
        - (3/2)*(yu_**2 * X_ + yc_**2 * Z_)
    )
    return beta_yd

def beta_ys_func(yu_, yc_, yt_, yd_, ys_, yb_, X_, Y_, Z_, W_, g1_, g2_, g3_):
    sum_yu2 = yu_**2 + yc_**2 + yt_**2
    sum_yd2 = yd_**2 + ys_**2 + yb_**2
    beta_ys = (ys_/(16*pi**2)) * (
        3*sum_yu2 + 3*sum_yd2 + (3/2)*ys_**2
        - (1/4)*g1_**2 - (9/4)*g2_**2 - 8*g3_**2
        - (3/2)*(yt_**2 * (1 - X_ - Y_) + yb_**2 * (1 - Z_ - W_))
    )
    return beta_ys

def beta_yb_func(yu_, yc_, yt_, yd_, ys_, yb_, X_, Y_, Z_, W_, g1_, g2_, g3_):
    sum_yu2 = yu_**2 + yc_**2 + yt_**2
    sum_yd2 = yd_**2 + ys_**2 + yb_**2
    beta_yb = (yb_/(16*pi**2)) * (
        3*sum_yu2 + 3*sum_yd2 + (3/2)*yb_**2
        - (1/4)*g1_**2 - (9/4)*g2_**2 - 8*g3_**2
        - (3/2)*(yc_**2 * Z_ + ys_**2 * W_)
    )
    return beta_yb


# Now the CKM beta functions (dXdt, dYdt, dZdt, dWdt)
# I'll define them using the formulas you provided:

def beta_X(yu_, yc_, yt_, yd_, ys_, yb_, X_, Y_, Z_, W_):
    term1 = 0 #term1 = ((yu_**2 + yc_**2)/(yu_**2 - yc_**2)) * ((yd_**2 - yb_**2)*X_*Z_ + ((yb_**2 - ys_**2)/2)*(W_*(1 - X_) + X_ - (1 - Y_)*(1 - Z_)))
    term2 = ((yu_**2 + yt_**2)/(yu_**2 - yt_**2)) * ((yd_**2 - yb_**2)*X_*(1 - X_ - Z_) + (yb_**2 - ys_**2)/2 * ((1 - Y_)*(1 - Z_) - X_*(1 - 2*Y_) - W_*(1 - X_)))
    term3 = 0 #term3 = ((yd_**2 + ys_**2)/(yd_**2 - ys_**2)) * ((yu_**2 - yt_**2)*X_*Y_ + (yt_**2 - yc_**2)/2*(W_*(1 - X_) + X_ - (1 - Y_)*(1 - Z_)))
    term4 = ((yd_**2 + yb_**2)/(yd_**2 - yb_**2)) * ((yu_**2 - yt_**2)*X_*(1 - X_ - Z_) + (yt_**2 - yc_**2)/2*((1 - Y_)*(1 - Z_) - X_*(1 - 2*Z_) - W_*(1 - X_)))
    
    return -(3/(4*pi)**2) * (term1 + term2 + term3 + term4)

def beta_Y(yu_, yc_, yt_, yd_, ys_, yb_, X_, Y_, Z_, W_):
    term1 = 0 #term1 = ((yu_**2 + yc_**2)/(yu_**2 - yc_**2)) * ((yb_**2 - yd_**2)/2 * (W_*(1 - X_) + X_ - (1 - Y_*(1 - Z_))) + ((ys_**2 - yb_**2)*Y_*W_))
    term2 = ((yu_**2 + yt_**2)/(yu_**2 - yt_**2)) * ((yb_**2 - yd_**2)/2 * ((1 - Y_)*(1 - Z_) - W_*(1 - X_) - X_*(1 - 2*Y_)) + (ys_**2 - yb_**2)*Y_*(1 - Y_ - W_))
    term3 = 0 #term3 = ((ys_**2 + yd_**2)/(ys_**2 - yd_**2)) * ((yu_**2 - yt_**2)*X_*Y_ + (yt_**2 - yc_**2)/2*(W_*(1 - X_) + X_ - (1 - Y_)*(1 - Z_)))
    term4 = ((ys_**2 + yb_**2)/(ys_**2 - yb_**2)) * ((yu_**2 - yt_**2)*Y_*(1 - X_ - Y_) + (yc_**2 - yt_**2)/2*(W_*(1 - X_ - 2*Y_) + X_ - (1 - Z_)*(1 - Y_)))
    return -(3/(4*pi)**2) * (term1 + term2 + term3 + term4)

def beta_Z(yu_, yc_, yt_, yd_, ys_, yb_, X_, Y_, Z_, W_):
    term1 = 0 #term1 = ((yc_**2 + yu_**2)/(yc_**2 - yu_**2)) * ((yd_**2 - yb_**2)*X_*Z_ + (yb_**2 - ys_**2)/2 * (W_*(1 - X_) + X_ - (1 - Z_)*(1 - Y_)))
    term2 = ((yc_**2 + yt_**2)/(yc_**2 - yt_**2)) * ((yd_**2 - yb_**2)*Z_*(1 - X_ - Z_) + (ys_**2 - yb_**2)/2 * (W_*(1 - X_ - 2*Z_) + X_ - (1 - Y_)*(1 - Z_)))
    term3 = 0 #term3 = ((yd_**2 + ys_**2)/(yd_**2 - ys_**2)) * ((yu_**2 - yt_**2)/2 * ((1 - Y_)*(1 - Z_) - X_ - W_*(1 - X_)) + (yc_**2 - yt_**2)*Z_*W_)
    term4 = ((yd_**2 + yb_**2)/(yd_**2 - yb_**2)) * ((yt_**2 - yu_**2)/2 * ((1 - Z_)*(1 - Y_) - W_*(1 - X_) - X_*(1 - 2*Z_)) + (yc_**2 - yt_**2)*Z_*(1 - Z_ - W_))
    return -(3/(4*pi)**2) * (term1 + term2 + term3 + term4)

def beta_W(yu_, yc_, yt_, yd_, ys_, yb_, X_, Y_, Z_, W_):
    term1 = 0 #term1 = ((yc_**2 + yu_**2)/(yc_**2 - yu_**2)) * ((ys_**2 - yb_**2)*Y_*W_ + (yb_**2 - yd_**2)/2 * (W_*(1 - X_) + X_ - (1 - Y_)*(1 - Z_)))
    term2 = ((yc_**2 + yt_**2)/(yc_**2 - yt_**2)) * ((ys_**2 - yb_**2)*W_*(1 - Y_ - W_) + (yb_**2 - yd_**2)/2 * ((1 - Y_)*(1 - Z_) - X_ - W_*(1 - X_ - 2*Z_)))
    term3 = 0 #term3 = ((ys_**2 + yd_**2)/(ys_**2 - yd_**2)) * ((yc_**2 - yt_**2)*W_*Z_ + (yt_**2 - yu_**2)/2 * Z_*((1 - X_)*W_ + X_ - (1 - Y_)*(1 - Z_)))
    term4 = ((ys_**2 + yb_**2)/(ys_**2 - yb_**2)) * ((yc_**2 - yt_**2)*W_*(1 - Z_ - W_) + (yt_**2 - yu_**2)/2 * ((1 - Y_)*(1 - Z_) - X_ - W_*(1 - X_ - 2*Y_)))
    return -(3/(4*pi)**2) * (term1 + term2 + term3 + term4)

# Wrap all beta functions into a vector function for root finding

def beta_system(vars):
    yu_, yc_, yt_, yd_, ys_, yb_, X_, Y_, Z_, W_ = vars
    
    # For gauge couplings, pick some fixed values (example: SM at MZ scale)
    
    betas = [
        beta_yu_func(yu_, yc_, yt_, yd_, ys_, yb_, X_, Y_, Z_, W_, g1_, g2_, g3_),
        beta_yc_func(yu_, yc_, yt_, yd_, ys_, yb_, X_, Y_, Z_, W_, g1_, g2_, g3_),
        beta_yt_func(yu_, yc_, yt_, yd_, ys_, yb_, X_, Y_, Z_, W_, g1_, g2_, g3_),
        beta_yd_func(yu_, yc_, yt_, yd_, ys_, yb_, X_, Y_, Z_, W_, g1_, g2_, g3_),
        beta_ys_func(yu_, yc_, yt_, yd_, ys_, yb_, X_, Y_, Z_, W_, g1_, g2_, g3_),
        beta_yb_func(yu_, yc_, yt_, yd_, ys_, yb_, X_, Y_, Z_, W_, g1_, g2_, g3_),
        beta_X(yu_, yc_, yt_, yd_, ys_, yb_, X_, Y_, Z_, W_),
        beta_Y(yu_, yc_, yt_, yd_, ys_, yb_, X_, Y_, Z_, W_),
        beta_Z(yu_, yc_, yt_, yd_, ys_, yb_, X_, Y_, Z_, W_),
        beta_W(yu_, yc_, yt_, yd_, ys_, yb_, X_, Y_, Z_, W_)
    ]
    
    return betas

def beta_system_simp(vars):
    yt_,yb_, X_, Y_, Z_, W_ = vars
    
    # For gauge couplings, pick some fixed values (example: SM at MZ scale)

    betas = [
        beta_yt_func(0, 0, yt_, 0, 0, yb_, X_, Y_, Z_, W_, g1_, g2_, g3_),
        beta_yb_func(0, 0, yt_, 0, 0, yb_, X_, Y_, Z_, W_, g1_, g2_, g3_),
        beta_X(0, 0, yt_, 0, 0, yb_, X_, Y_, Z_, W_),
        beta_Y(0, 0, yt_, 0, 0, yb_, X_, Y_, Z_, W_),
        beta_Z(0, 0, yt_, 0, 0, yb_, X_, Y_, Z_, W_),
        beta_W(0, 0, yt_, 0, 0, yb_, X_, Y_, Z_, W_)
    ]
    
    return betas

X0 = (0.97401)**2 #Abs(V[0,0])**2
Y0 = 0 #(0.22650)**2
Z0 = 0 #(0.22636)**2
W0 = (0.97320)**2
g1_ = 0.357
g2_ = 0.652
g3_ = 1.221

# Initial guess for the variables (example)
#initial_guess = [1e-5, 1e-3, 1, 1e-5, 1e-3, 1e-1, X0, Y0, Z0, W0]
#initial_guess = [0, 0, 1, 0, 0, 1e-1, X0, Y0, Z0, W0]
initial_guess = [1, 1, X0, Y0, Z0, W0]

g1_list=np.linspace(0,1,10)

# Solve the system where all betas vanish (fixed points)
#sol = fsolve(beta_system_simp, initial_guess)


'''
yt_list=[]
yb_list=[]
yb_yt_ratio=[]
for g1_ in g1_list:
    sol = fsolve(beta_system_simp, initial_guess)
    yt_list.append(sol[0])
    yb_list.append(sol[1])
    yb_yt_ratio.append(sol[1]/sol[0])
'''
'''
print("Fixed point solution:")
print(f"yu={sol[0]:.5e}, yc={sol[1]:.5e}, yt={sol[2]:.5e}")
print(f"yd={sol[3]:.5e}, ys={sol[4]:.5e}, yb={sol[5]:.5e}")
print(f"X={sol[6]:.5e}, Y={sol[7]:.5e}, Z={sol[8]:.5e}, W={sol[9]:.5e}")
'''

'''
print("Fixed point solution:")
print(f"yt={sol[0]:.5e}")
print(f"yb={sol[1]:.5e}")
print(f"X={sol[2]:.5e}, Y={sol[3]:.5e}, Z={sol[4]:.5e}, W={sol[5]:.5e}")
'''

'''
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
'''
'''
#cmap = cm.viridis
#norm = colors.Normalize(vmin=min(g1_list), vmax=max(g1_list))
#color = cmap(norm(g1_list))
plt.plot(g1_list,yb_yt_ratio)
plt.xscale('log')
plt.yscale('log')
#sm = cm.ScalarMappable(norm=norm, cmap=cmap)
#cbar = plt.colorbar(sm)
#cbar.ax.set_ylabel(r'$\log_{10}(g_{h\phi})$',fontsize=18)
#cbar.ax.tick_params(labelsize=16)
plt.show()
'''



X_list = []
W_list = []
yb_yt_ratio=[]

i=0
for X in np.logspace(-5,0,5):
    for W in np.logspace(-5,0,5):
        for g1_ in g1_list:
            X0 = X #Abs(V[0,0])**2
            Y0 = 0
            Z0 = 0
            W0 = W
            sol = fsolve(beta_system_simp, initial_guess)
            yb_yt_ratio.append(sol[1]/sol[0])
            X_list.append(X)
            W_list.append(W)
            i+=1
            print(i)

cmap = cm.viridis
norm = colors.Normalize(vmin=min(yb_yt_ratio), vmax=max(yb_yt_ratio))
color = cmap(norm(yb_yt_ratio))
plt.scatter(X_list,W_list,color=color)
plt.xscale('log')
plt.yscale('log')
sm = cm.ScalarMappable(norm=norm, cmap=cmap)
cbar = plt.colorbar(sm)
#cbar.ax.set_ylabel(r'$\log_{10}(g_{h\phi})$',fontsize=18)
cbar.ax.tick_params(labelsize=16)
plt.show()    
