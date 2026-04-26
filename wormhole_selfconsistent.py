import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

# Constants
G = 6.67430e-11
c = 299792458
hbar = 1.0545718e-34

# Parameters
r0 = 1e-6           # throat radius (m)
alpha = 0.5
beta = 0.01
Psi0 = 1.0
xi = 1e4
eta = 0.1
mPsi2 = 1e-6        # m^2
lambda_param = 0.01
Phi = 0.0           # redshift function constant

def resonance_function(Psi):
    return 1 - 1/(1 + xi*(Psi - Psi0)**2)

def kretschmann(r, b, dbdr):
    """Approximate Kretschmann scalar for Morris-Thorne metric."""
    # For zero redshift function, the dominant term is from b(r)
    # Simplified: R^2 ~ (b'/r^2)^2 * (some factor)
    factor = 12.0  # approximate for wormhole
    return factor * (dbdr / r**2)**2

def shape_function(r, Psi):
    if r < r0:
        return r0 * (1 - np.exp(-alpha*(r - r0)))
    else:
        return r0 * (1 - np.exp(-alpha*(r - r0))) + beta * Psi**2

def metric_derivatives(r, b, dbdr):
    # For constant Phi, the metric is fully determined by b
    # Compute d2bdr2 for later use
    return 0.0  # placeholder

# Self-consistent iteration
Rmax = 10 * r0
N = 500
r = np.linspace(r0, Rmax, N)
Psi_old = Psi0 * np.exp(-(r - r0)/r0)

for iteration in range(20):
    # Compute b and dbdr from current Psi
    b_arr = np.zeros(N)
    for i, ri in enumerate(r):
        b_arr[i] = shape_function(ri, Psi_old[i])
    dbdr = np.gradient(b_arr, r)
    R2 = kretschmann(r, b_arr, dbdr)

    # Solve for new Psi using boundary value problem
    # Equation: d2Psi/dr2 + (2/r) dPsi/dr - mPsi2 Psi - 2 eta Psi * R2 = 0
    # We use shooting method: guess Psi'(r0) and integrate to Rmax, enforce Psi'(Rmax)=0
    def ode_system(r, y):
        Psi, dPsidr = y
        R2_interp = np.interp(r, r, R2)
        d2Psidr2 = - (2/r) * dPsidr + mPsi2 * Psi + 2 * eta * Psi * R2_interp
        return [dPsidr, d2Psidr2]

    def shoot(guess_dPsi_r0):
        sol = solve_ivp(ode_system, (r0, Rmax), [Psi0, guess_dPsi_r0], t_eval=r, method='RK45')
        return sol.y[1, -1]  # dPsi/dr at Rmax

    # Find derivative that gives Psi'(Rmax)=0
    try:
        dPsi_r0 = brentq(shoot, -1e6, 1e6)
    except ValueError:
        dPsi_r0 = 0.0
    sol = solve_ivp(ode_system, (r0, Rmax), [Psi0, dPsi_r0], t_eval=r, method='RK45')
    Psi_new = sol.y[0]

    # Check convergence
    diff = np.max(np.abs(Psi_new - Psi_old))
    print(f"Iteration {iteration+1}, max diff = {diff:.2e}")
    if diff < 1e-6:
        break
    Psi_old = Psi_new

Psi_final = Psi_old
# Compute final b and densities
b_final = np.array([shape_function(ri, Psi_final[i]) for i, ri in enumerate(r)])
dbdr_final = np.gradient(b_final, r)
rho_geom = dbdr_final / (8 * np.pi * r**2)
rho_coh = (hbar / r0**4) * resonance_function(Psi_final)
rho_total = rho_geom + rho_coh

plt.figure(figsize=(10,6))
plt.subplot(2,1,1)
plt.plot(r, Psi_final, label=r'$\Psi(r)$')
plt.axhline(Psi0, color='r', linestyle='--', label=r'$\Psi_0$')
plt.xlabel('r (m)')
plt.ylabel(r'$\Psi$')
plt.legend()
plt.title('Coherence field profile (self-consistent)')

plt.subplot(2,1,2)
plt.plot(r, rho_coh, label=r'$\rho_{\mathrm{coh}}$')
plt.plot(r, rho_geom, label=r'$\rho_{\mathrm{geom}}$')
plt.plot(r, rho_total, label=r'$\rho_{\mathrm{total}}$')
plt.yscale('log')
plt.xlabel('r (m)')
plt.ylabel(r'Energy density (J/m$^3$)')
plt.legend()
plt.title('Energy density components')
plt.tight_layout()
plt.savefig('fig1.png', dpi=150)
plt.show()

# Stability phase diagram using R2 at throat
R2_throat = kretschmann(r0, b_final[0], dbdr_final[0])
xi_vals = np.logspace(0, 6, 100)
eta_vals = np.logspace(-2, 1, 100)
stable = np.zeros((len(xi_vals), len(eta_vals)))
A = mPsi2 + 3*lambda_param*Psi0**2
for i, xi_val in enumerate(xi_vals):
    for j, eta_val in enumerate(eta_vals):
        B = 2 * eta_val * R2_throat
        condition = 2*B*xi_val*Psi0**2 - (B - A)
        stable[i, j] = condition > 0

plt.figure(figsize=(8,6))
plt.imshow(stable.T, extent=[xi_vals.min(), xi_vals.max(), eta_vals.min(), eta_vals.max()],
           origin='lower', aspect='auto', cmap='coolwarm')
plt.xlabel(r'$\xi$ (resonance width)')
plt.ylabel(r'$\eta$ (coupling)')
plt.xscale('log')
plt.yscale('log')
plt.colorbar(label='Stable (red) / Unstable (blue)')
plt.title('Stability phase diagram from actual $R^2$')
plt.savefig('fig2.png', dpi=150)
plt.show()
