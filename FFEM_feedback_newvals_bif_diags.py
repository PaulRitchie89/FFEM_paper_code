# -*- coding: utf-8 -*-
"""
Created on Thu May 21 11:18:37 2026

@author: paulr
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import rc

fontsize = 12
rc('font', **{'size' : fontsize})
rc('text', usetex=True)

def log_var_trans(Deltavar, var_min, var_max):
    var = 10**( (np.log10(var_max)-np.log10(var_min))*Deltavar + np.log10(var_min) )
    return (var)

def base_model_x(x,y,I,b,d,K,gamma,m):
    dx_dt = I - b*x - d*x*y/(K+x) + gamma*m*y
    return (dx_dt)

def base_model_y(x,y,E,d,K,m):
    dy_dt = E*d*x*y/(K+x) - m*y
    return (dy_dt)

def feedback_model_x(x,y,I,b,d,K,gamma,m,Ki):
    dx_dt = I*x/(Ki+x) - b*x - d*x*y/(K+x) + gamma*m*y
    return (dx_dt)


I_min = 2E-4
I_max = 3E-2
m_min = 1E-3
m_max = 3E-1

Transcritical_coex_data = np.genfromtxt('C:/Users/paulr/Downloads/FFEM_base_Erik_newvals_Transcritical_coex_I_m.dat', dtype=float, delimiter=' ')
DeltaI_base_Transcritical_coex=Transcritical_coex_data[:,0]
Deltam_base_Transcritical_coex=Transcritical_coex_data[:,1]

# Shade region between Hopf and Transcritical coexistence
I_base_trans = log_var_trans(DeltaI_base_Transcritical_coex, I_min, I_max)
m_base_trans = log_var_trans(Deltam_base_Transcritical_coex, m_min, m_max)

DeltaI_Transcritical_ext = 0.6424081

Hopf_data = np.genfromtxt('C:/Users/paulr/Downloads/FFEM_feedback_Erik_newvals_Hopf_I_m_v2.dat', dtype=float, delimiter=' ')
DeltaI_Hopf=Hopf_data[:,0]
Deltam_Hopf=Hopf_data[:,1]
Transcritical_coex_data = np.genfromtxt('C:/Users/paulr/Downloads/FFEM_feedback_Erik_newvals_Transcritical_coex_I_m.dat', dtype=float, delimiter=' ')
DeltaI_Transcritical_coex=Transcritical_coex_data[:,0]
Deltam_Transcritical_coex=Transcritical_coex_data[:,1]

# Shade region between Hopf and Transcritical coexistence
I_hopf = log_var_trans(DeltaI_Hopf, I_min, I_max)
m_hopf = log_var_trans(Deltam_Hopf, m_min, m_max)

I_tc = log_var_trans(DeltaI_Transcritical_coex, I_min, I_max)
m_tc = log_var_trans(Deltam_Transcritical_coex, m_min, m_max)


# Determine overlapping m-range
m_overlap_min = max(m_hopf.min(), m_tc.min())
m_overlap_max = min(m_hopf.max(), m_tc.max())

# Define common m-grid
m_common = np.logspace(np.log10(m_overlap_min),np.log10(m_overlap_max),400)

# Interpolate I-values at these m-values
I_hopf_interp = np.interp(m_common, m_hopf, I_hopf)
I_tc_interp   = np.interp(m_common, m_tc, I_tc)


I_min_plot = 1E-3
I_max_plot = 3E-2
m_min_plot = 1E-2
m_max_plot = 1

fig, ax = plt.subplots(1,2,sharex=True,sharey=True)

ax[0].plot(I_base_trans,m_base_trans,'k')
ax[0].fill_between(I_base_trans,m_min_plot,m_base_trans,alpha=0.3,color='tab:green',edgecolor='none')
ax[0].fill_between(I_base_trans,m_base_trans,m_max_plot,alpha=0.3,color='tab:blue',edgecolor='none')
ax[0].set_xlim(I_min_plot,I_max_plot)
ax[0].set_ylim(m_min_plot,m_max_plot)
ax[0].set_xscale('log')
ax[0].set_yscale('log')
ax[0].set_xlabel('External input rate, I')
ax[0].set_ylabel('Mortality rate coefficient, m')
ax[0].set_title('Base model')
sns.despine()
fig.tight_layout()

ax[1].plot([log_var_trans(DeltaI_Transcritical_ext,I_min,I_max),log_var_trans(DeltaI_Transcritical_ext,I_min,I_max)],[m_min_plot,m_max_plot],'k')
ax[1].plot(log_var_trans(DeltaI_Hopf,I_min,I_max),log_var_trans(Deltam_Hopf,m_min,m_max),'k')
ax[1].plot(log_var_trans(DeltaI_Transcritical_coex,I_min,I_max),log_var_trans(Deltam_Transcritical_coex,m_min,m_max),'k')
ax[1].fill_between([I_min_plot,log_var_trans(DeltaI_Transcritical_ext,I_min,I_max)],m_min_plot,m_max_plot,alpha=0.3,color='tab:red',edgecolor='none')
ax[1].fill_between(log_var_trans(DeltaI_Transcritical_coex,I_min,I_max),log_var_trans(Deltam_Transcritical_coex,m_min,m_max),m_max_plot*np.ones(len(Deltam_Transcritical_coex)),alpha=0.3,color='tab:blue',edgecolor='none')
ax[1].fill_between(log_var_trans(DeltaI_Hopf,I_min,I_max),m_min_plot*np.ones(len(Deltam_Hopf)),log_var_trans(Deltam_Hopf,m_min,m_max),alpha=0.3,color='tab:orange',edgecolor='none')
ax[1].fill_betweenx(m_common,I_hopf_interp,I_tc_interp,alpha=0.3,color='tab:green',edgecolor='none')
ax[1].fill_between(I_tc,m_min_plot,m_common[0],alpha=0.3,color='tab:green',edgecolor='none')
ax[1].set_xlim(I_min_plot,I_max_plot)
ax[1].set_ylim(m_min_plot,m_max_plot)
ax[1].set_xscale('log')
ax[1].set_yscale('log')
ax[1].set_xlabel('External input rate, I')
ax[1].set_title('Modified model')
sns.despine()
fig.tight_layout()

fig.text(0.02,0.95,'\\textbf{(a)}')
fig.text(0.51,0.95,'\\textbf{(d)}')

# Simulations

b = 5E-4#4.2894E-4
Ki = 10#7.8527
K = 0.5#0.6118
d = 0.5#0.4126
E = 0.5#0.0519
gamma = 0.5#0.4198

base_I1 = 2e-3
base_m1 = 3e-1
base_I2 = 1e-2
base_m2 = 1e-1

ax[0].plot(base_I1,base_m1,marker='X',ms=12)
ax[0].plot(base_I2,base_m2,marker='X',ms=12,c='tab:green')

feedback_I1 = 6e-3
feedback_m1 = 4e-1
feedback_I2 = 2e-2
feedback_m2 = 8e-2
feedback_I3 = 2e-2
feedback_m3 = 3e-2
feedback_I4 = 2e-3
feedback_m4 = 1e-1

ax[1].plot(feedback_I1,feedback_m1,marker='X',ms=12)
ax[1].plot(feedback_I2,feedback_m2,marker='X',ms=12)
ax[1].plot(feedback_I3,feedback_m3,marker='X',ms=12)
ax[1].plot(feedback_I4,feedback_m4,marker='X',ms=12)

nt = 200000
tstart = -100000
tend = 100000
t = np.linspace(tstart,tend,nt+1)
dt = (tend-tstart)/nt

base_x1 = np.zeros(nt+1)
base_y1 = np.zeros(nt+1)
base_x2 = np.zeros(nt+1)
base_y2 = np.zeros(nt+1) 

feedback_x1 = np.zeros(nt+1)
feedback_y1 = np.zeros(nt+1)
feedback_x2 = np.zeros(nt+1)
feedback_y2 = np.zeros(nt+1)
feedback_x3 = np.zeros(nt+1)
feedback_y3 = np.zeros(nt+1)
feedback_x4 = np.zeros(nt+1)
feedback_y4 = np.zeros(nt+1)

xinit = 0.25
yinit = 0.02

base_x1[0] = xinit
base_y1[0] = yinit
base_x2[0] = xinit
base_y2[0] = yinit

feedback_xinit = 0.1
feedback_yinit = 0.1

feedback_x1[0] = feedback_xinit
feedback_y1[0] = feedback_yinit
feedback_x2[0] = feedback_xinit
feedback_y2[0] = feedback_yinit
feedback_x3[0] = feedback_xinit
feedback_y3[0] = feedback_yinit
feedback_x4[0] = feedback_xinit
feedback_y4[0] = feedback_yinit



for i in range(nt):
    base_x1[i+1] = base_x1[i] + dt*base_model_x(base_x1[i],base_y1[i],base_I1,b,d,K,gamma,base_m1)
    base_y1[i+1] = base_y1[i] + dt*base_model_y(base_x1[i],base_y1[i],E,d,K,base_m1)
    base_x2[i+1] = base_x2[i] + dt*base_model_x(base_x2[i],base_y2[i],base_I2,b,d,K,gamma,base_m2)
    base_y2[i+1] = base_y2[i] + dt*base_model_y(base_x2[i],base_y2[i],E,d,K,base_m2)

    feedback_x1[i+1] = feedback_x1[i] + dt*feedback_model_x(feedback_x1[i],feedback_y1[i],feedback_I1,b,d,K,gamma,feedback_m1,Ki)
    feedback_y1[i+1] = feedback_y1[i] + dt*base_model_y(feedback_x1[i],feedback_y1[i],E,d,K,feedback_m1)
    feedback_x2[i+1] = feedback_x2[i] + dt*feedback_model_x(feedback_x2[i],feedback_y2[i],feedback_I2,b,d,K,gamma,feedback_m2,Ki)
    feedback_y2[i+1] = feedback_y2[i] + dt*base_model_y(feedback_x2[i],feedback_y2[i],E,d,K,feedback_m2)
    feedback_x3[i+1] = feedback_x3[i] + dt*feedback_model_x(feedback_x3[i],feedback_y3[i],feedback_I3,b,d,K,gamma,feedback_m3,Ki)
    feedback_y3[i+1] = feedback_y3[i] + dt*base_model_y(feedback_x3[i],feedback_y3[i],E,d,K,feedback_m3)
    feedback_x4[i+1] = feedback_x4[i] + dt*feedback_model_x(feedback_x4[i],feedback_y4[i],feedback_I4,b,d,K,gamma,feedback_m4,Ki)
    feedback_y4[i+1] = feedback_y4[i] + dt*base_model_y(feedback_x4[i],feedback_y4[i],E,d,K,feedback_m4)
    
# plt.figure()
# plt.plot(base_x1[t>=0],base_y1[t>=0])
# plt.plot(base_x2[t>=0],base_y2[t>=0])

# plt.figure()
# plt.plot(feedback_x1[t>=0],feedback_y1[t>=0])
# plt.plot(feedback_x2[t>=0],feedback_y2[t>=0])
# plt.plot(feedback_x3[t>=0],feedback_y3[t>=0])
# plt.plot(feedback_x4[t>=0],feedback_y4[t>=0])



fig,ax = plt.subplots(2,2,sharex=True)
ax[0,0].plot(t[t>=0],base_x1[t>=0])
ax[0,0].plot(t[t>=0],base_x2[t>=0],c='tab:green')
ax[1,0].plot(t[t>=0],base_y1[t>=0])
ax[1,0].plot(t[t>=0],base_y2[t>=0],c='tab:green')

# fig,ax = plt.subplots(2,1,sharex=True)
ax[0,1].plot(t[t>=0],feedback_x1[t>=0])
ax[0,1].plot(t[t>=0],feedback_x2[t>=0])
ax[0,1].plot(t[t>=0],feedback_x3[t>=0])
ax[0,1].plot(t[t>=0],feedback_x4[t>=0])
ax[1,1].plot(t[t>=0],feedback_y1[t>=0])
ax[1,1].plot(t[t>=0],feedback_y2[t>=0])
ax[1,1].plot(t[t>=0],feedback_y3[t>=0])
ax[1,1].plot(t[t>=0],feedback_y4[t>=0])
ax[0,1].set_xlim(0,10000)

ax[1,0].set_xlabel('Time, $t$')
ax[1,1].set_xlabel('Time, $t$')
ax[0,0].set_ylabel('Resource, $X$')
ax[1,0].set_ylabel('Consumer, $Y$')

sns.despine()

fig.text(0.02,0.95,'\\textbf{(b)}')
fig.text(0.51,0.95,'\\textbf{(e)}')
fig.text(0.02,0.53,'\\textbf{(c)}')
fig.text(0.51,0.53,'\\textbf{(f)}')
