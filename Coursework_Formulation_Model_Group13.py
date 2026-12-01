import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

################### Constants ###########################

# Initial Conditions
c_initial = 8 # gkg-1 (Intitial concentration in reactor)
Temp_initial = 15 # °C (Intial temperature of reactor)

# Seed Paramaters
Lavg_seed = 100 # µm (Average length of seeds)
Sdev_seed = 10 # µm (Standard deviation of seed lengths)
Seed_mass = 1 # g (Mass of seeds)

# Particle Properties
ρ_crystal = 1.11e-12 # gµm-3 (Density of crystal)
Shape_factor = np.pi/4 # (Shape factor of crystal)
a = 3.37 # gkg-1
b = 0.0359 # °C-1

# Numerical Paramaters
Length_max = 500 # µm (Maximum length of crystal)
Length_Bin = 1 # µm (Length of bin for crystal length distribution)
Time_max = 50 # s (Maximum time for simulation)
N = int(Length_max/Length_Bin)

# Calculated kinetic paramaters
k1 = 25.41
k2 = 1.319
A = 139613300.012135
B = 9.99666338281287

################### Required Functions #####################

def Growth_rate(S):
    ''' Function to calucalte the growth rate of the Optimus crystal

    S = Supersaturation of liquid phase solution,  c_solution / c*
    T = Temperature, 

    '''
    return k1*(max(S-1, 0))**k2

def Nucleation_rate(S):
    ''' Function to calucalte the nucleation rate of the Optimus crystal

    S = Supersaturation of liquid phase solution,  c_solution / c*

    '''
    if S > 1:
        Nuc_Rate = A*np.exp(-B/(np.log(S)**2))
    else:
        Nuc_Rate = 0
    return Nuc_Rate

def Solubility(T):
    ''' Function to calucalte the solubility of the Optimus crystal in the liquid phase

    T = Temperature, K

    '''
    return a*np.exp(b*T)

# Particle size distribution & Grid Definition

Length_array = np.arange(Length_Bin, Length_max+Length_Bin, Length_Bin)
f0 = np.exp(-0.5 * (((Length_array - Lavg_seed)/ Sdev_seed)**2))
m3_initial = Seed_mass/(Shape_factor*ρ_crystal)
scale_factor = m3_initial/np.trapezoid((Length_array**3)*f0, Length_array) # Caluclating scaling factor for PSD
f0 = f0*scale_factor

# Calculating equilibrium solute concentration 

c_star = Solubility(Temp_initial)

###### Finite Difference Model (semi-Discrete) #######
def Fin_diff_solver(
    t, 
    Z, 
    c_star: float,
    LengthArray: np.ndarray,
    grid_spacing: float):

    # Extracting 

    f = Z[0:-1]; concentration = Z[-1]

    Supersaturation = concentration/c_star
    
    J = Nucleation_rate(Supersaturation)
    G = Growth_rate(Supersaturation)
    if G > 0:
    # ghost cells (boundary conditions) to current state
        particle_distribution = np.insert(f, 0, [2*J/G - f[0], J/G])
    else:
        particle_distribution = np.insert(f, 0, [0, 0])

    df_dt = -G * (3*particle_distribution[2:]- 4*particle_distribution[1:-1]+ particle_distribution[:-2]) / (2*grid_spacing)
    f_timestep = f + df_dt
    dc_dt = -Shape_factor*ρ_crystal*(np.trapezoid(LengthArray**3*f_timestep, Length_array)-np.trapezoid(LengthArray**3*f, Length_array))

    return np.append(df_dt, dc_dt)

############ MoM Solver ###########

def MoM_Solver(t, Z):

    # unpacking state variables
    zero_moment, first_moment, second_moment, third_moment, forth_moment, concentration = Z

    # Supersaturation of liquid solute in solution
    Supersaturation = concentration/c_star

    # Growth and Nucleation rate caluclaiton 
    J = Nucleation_rate(Supersaturation) # Nucleation Rate
    G = Growth_rate(Supersaturation) # Growth Rate

    dm0_dt = J
    dm1_dt = G*zero_moment
    dm2_dt = 2*G*first_moment
    dm3_dt = 3*G*second_moment
    dm4_dt = 4*G*third_moment
    dc_dt = -ρ_crystal*Shape_factor*(dm3_dt)

    return [dm0_dt, dm1_dt, dm2_dt, dm3_dt, dm4_dt, dc_dt]

################# This is for the Finite Difference Solver ###############################

initial_state = np.append(f0, c_initial)
time_array = np.linspace(0, Time_max, 200)

sol = solve_ivp(Fin_diff_solver, (0, Time_max), initial_state, t_eval=time_array, args=(c_star, Length_array, Length_Bin))

# Unpacking solution 

f_array = sol.y[0:-1, :]    
conc_array = sol.y[-1, :]

################# This is for the Method of Moments Solver ###############################
# Initial Conditions

m0_initial = np.trapezoid((f0), Length_array)
m1_initial = np.trapezoid((Length_array*f0), Length_array)
m2_initial = np.trapezoid((Length_array**2)*f0, Length_array)
m4_initial = np.trapezoid((Length_array**4)*f0, Length_array)
concentration_initial = c_initial

initial_state = [m0_initial, m1_initial, m2_initial, m3_initial, m4_initial, concentration_initial]

time_array = np.linspace(0, Time_max, 200)

sol = solve_ivp(MoM_Solver, (0, Time_max), initial_state, t_eval=time_array)

# Unpacking solution 

m0_array = sol.y[0, :]
m1_array = sol.y[1, :]
m2_array = sol.y[2, :]
m3_array = sol.y[3, :]
m4_array = sol.y[4, :]
conc_array = sol.y[5, :]

# Calculating quantities of interest

Number_weighted_average_Length = m1_array/m0_array
Volume_weighted_average_Length = m4_array/m3_array

# Plotting solid phase

plt.plot(Length_array, f_array)
plt.axvline(x=Number_weighted_average_Length[-1])
plt.plot(Length_array, f0)
plt.show()

plt.plot(time_array, Number_weighted_average_Length)
plt.xlabel("Time (s)")
plt.ylabel("Number Weighted Average Length (um)")
plt.show()

# Plotting Liquid phase
equilibrium_conc = np.full(len(time_array), Solubility(Temp_initial))
plt.plot(time_array, conc_array)
plt.plot(time_array, equilibrium_conc)
plt.xlabel("Time (s)")
plt.ylabel("Liquid phase concentration of Optimus (gkg-1)")
plt.show()

Summed_error = 0
for i in range(f_array.shape[1]):
    m3_finiteiff = (np.trapezoid(f_array[:, i]*Length_array**3, Length_array))
    Normalised_error = (m3_array[i]-m3_finiteiff)/m3_array[i]
    Summed_error += abs(Normalised_error)

print("Summed error  = ", Summed_error)
print("Average Normalised Error = ", Summed_error/f_array.shape[1])
fines_fraction = (m0_array[-1] - m0_initial) / m0_array[-1]
print("Fines fraction = ", fines_fraction)