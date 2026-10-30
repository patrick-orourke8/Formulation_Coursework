import numpy as np
import matplotlib.pyplot as plt
import pandas
from scipy.integrate import solve_ivp

################### Constants ###########################

# Initial Conditions
c_initial = 8 # gkg-1 (Intitial concentration of reactor)
T_initial = 15 # °C (Intial temperature of reactor)

# Seed Paramaters
Lavg_seed = 100 # µm (Average length of seeds)
Sdev_seed = 10 # µm (Standard deviation of seed lengths)
Seed_mass = 1 # g (Mass of seeds)

# Particle Properties
ρ_crystal = 1.11e-12 # gµm-3 (Density of crystal)
Shape_factor = np.pi/4 # (Shape factor of crystal)

# Numerical Paramaters
L_max = 500 # µm (Maximum length of crystal)
L_Bin = 1 # µm (Length of bin for crystal length distribution)
T_max = 86400 # s (Maximum time for simulation)

# Experimental Kinetic Data
data = pandas.read_csv(r"C:/Users/paddy/Documents/GitHub/Formulation_Coursework/SoF-Coursework-26-27-KineticData.csv")

Supersaturation_exp = data["Supersaturation [-]"]
GrowthRate_exp = data["Growth rate [μm s^{-1}]"]
NucleationRate_exp = data["Nucleation rate [s^{-1} kg^{-1}]"]

print(Supersaturation_exp)

################### Required Functions #####################

def Growth_rate(S, T):
    ''' Function to calucalte the growth rate of the Optimus crystal

    S = Supersaturation of liquid phase solution,  c_solution / c*
    T = Temperature, K

    '''
    return k1*(S-1)^k2

def Nucleation_rate(S):
    ''' Function to calucalte the nucleation rate of the Optimus crystal

    S = Supersaturation of liquid phase solution,  c_solution / c*

    '''
    return A*np.exp(-B/(np.ln(S)^2))

def Solubility(T):
    ''' Function to calucalte the solubility of the Optimus crystal in the liquid phase

    T = Temperature, K

    '''
    return a*np.exp(b*T)
