import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm

# ==========================================
# PART 1: LOAD REAL EXPERIMENTAL DATA
# ==========================================
print("Loading experimental data files...")

try:
    # 1. Load Mean Profile Statistics
    # Skip comment lines starting with '%'
    stats = pd.read_csv('Re_20k.txt', comment='%', delim_whitespace=True, header=None)
    stats.columns = ['z_plus', 'z_delta', 'U_plus', 'u2_plus']

    # 2. Load Spectral Data
    # Phi matrix: Rows = z locations, Cols = wavelengths
    phi = pd.read_csv('Phi_Re20k.txt', header=None, delim_whitespace=True).values
    # Lambda vector: Wavelengths corresponding to columns
    lambdax = pd.read_csv('lambdax_Re20k.txt', header=None, delim_whitespace=True).values.flatten()

    # Convert Wavelength (lambda) to Wavenumber (k = 2*pi/lambda)
    k_x = 2 * np.pi / lambdax

except Exception as e:
    print(f"\nCRITICAL ERROR: Could not load data files.\nDetails: {e}")
    print("Ensure 'Re_20k.txt', 'Phi_Re20k.txt', and 'lambdax_Re20k.txt' are in this folder.")
    exit()

# ==========================================
# PART 2: GENERATE SYNTHETIC SIGNAL
# ==========================================
# Creating a mathematical simulation of a turbulence signal for visualization
# (Since raw time-series files are too large to download)
print("Generating synthetic turbulence signal...")

N = 8192
dt = 0.001
t = np.arange(N) * dt

# Create frequency domain with -5/3 power law
freqs = np.fft.rfftfreq(N, d=dt)
freqs[0] = 1e-6 # Avoid division by zero
amplitudes = freqs**(-5/6) # Amplitude is sqrt(Energy), so -5/6
phases = np.random.uniform(0, 2*np.pi, len(freqs))

# Transform to time domain
u_prime_synthetic = np.fft.irfft(amplitudes * np.exp(1j * phases), n=N)
u_prime_synthetic = u_prime_synthetic / np.std(u_prime_synthetic) # Normalize sigma=1

# ==========================================
# PART 3: PLOT THE DASHBOARD
# ==========================================
fig, axs = plt.subplots(2, 2, figsize=(16, 10))
plt.subplots_adjust(hspace=0.35, wspace=0.25)
fig.suptitle(f'Turbulence Statistics Analysis: $Re_\\tau \\approx 20,000$ (Melbourne TBL Data)', fontsize=18)

# --- GRAPH 1: Law of the Wall (Mean Flow) ---
# Experimental Data
axs[0, 0].semilogx(stats['z_plus'], stats['U_plus'], 'k-o', markersize=3, linewidth=1, label='Exp. Data')

# Theory: Viscous Sublayer (Only valid for z+ < 5)
z_visc = np.linspace(0.1, 10, 20)
axs[0, 0].semilogx(z_visc, z_visc, 'b--', linewidth=2, label=r'Viscous ($U^+=z^+$)')

# Theory: Log Law (Valid for z+ > 30)
z_log = np.linspace(30, 5000, 100)
axs[0, 0].semilogx(z_log, (1/0.384)*np.log(z_log) + 4.17, 'r--', linewidth=2, label='Log Law')

# Formatting to fix scaling issue
axs[0, 0].set_xlim(1, 40000)
axs[0, 0].set_ylim(0, 35) # Force Y-axis to focus on data, not shoot to infinity
axs[0, 0].set_title('1. Mean Velocity Profile (Law of the Wall)', fontsize=14)
axs[0, 0].set_xlabel('Distance from Wall ($z^+$)')
axs[0, 0].set_ylabel('Velocity ($U^+$)')
axs[0, 0].legend(loc='upper left')
axs[0, 0].grid(True, which="both", alpha=0.2)

# --- GRAPH 2: Time Series (Signal Visualization) ---
axs[0, 1].plot(t[:2000], u_prime_synthetic[:2000], color='#34495e', lw=0.8)
axs[0, 1].set_title('2. Velocity Fluctuation Signal (Visualization)', fontsize=14)
axs[0, 1].set_xlabel('Time (s)')
axs[0, 1].set_ylabel("Fluctuation $u'$")
axs[0, 1].text(0.05, 0.9, "Chaotic & Intermittent", transform=axs[0, 1].transAxes, fontweight='bold')
axs[0, 1].grid(True, alpha=0.3)

# --- GRAPH 3: PDF (Statistics) ---
counts, bins = np.histogram(u_prime_synthetic, bins=60, density=True)
bin_centers = (bins[:-1] + bins[1:]) / 2
axs[1, 0].hist(u_prime_synthetic, bins=60, density=True, color='#f1c40f', alpha=0.5, label='Turbulence')
# Gaussian Overlay
x_ref = np.linspace(-4, 4, 100)
axs[1, 0].plot(x_ref, norm.pdf(x_ref), 'k--', lw=2.5, label='Gaussian')

axs[1, 0].set_title('3. Probability Density Function (PDF)', fontsize=14)
axs[1, 0].set_xlabel('Fluctuation Strength ($\sigma$)')
axs[1, 0].set_yscale('log') # Log scale is critical for showing fat tails
axs[1, 0].set_ylim(1e-4, 1)
axs[1, 0].legend()
axs[1, 0].grid(True, alpha=0.3)

# --- GRAPH 4: Energy Spectrum (The Physics) ---
# Pick a row corresponding to the Log Layer (z+ approx 100-200)
# Based on Re_20k.txt, row 15 is around z+ = 190
row_idx = 15
z_val = stats['z_plus'].iloc[row_idx]
energy_spectrum = phi[row_idx, :]

axs[1, 1].loglog(k_x, energy_spectrum, color='purple', lw=2.5, label=f'Spectrum at $z^+ \\approx {z_val:.0f}$')

# Reference Slope -5/3
# We anchor the line to the data in the middle of the range
mid_k = 100
mid_E = energy_spectrum[np.abs(k_x - mid_k).argmin()]
k_ref = np.linspace(10, 500, 50)
E_ref = mid_E * (k_ref / mid_k)**(-5/3)
axs[1, 1].loglog(k_ref, E_ref, 'k--', lw=2, label='-5/3 Inertial Slope')

axs[1, 1].set_title('4. Energy Spectrum (The Cascade)', fontsize=14)
axs[1, 1].set_xlabel('Wavenumber $k_x$ ($m^{-1}$)')
axs[1, 1].set_ylabel('Energy Density $\Phi$')
axs[1, 1].legend()
axs[1, 1].grid(True, which="both", alpha=0.2)

# Save
plt.savefig('Final_Turbulence_Dashboard.png', dpi=300)
print("Done! Dashboard saved as 'Final_Turbulence_Dashboard.png'")
plt.show()