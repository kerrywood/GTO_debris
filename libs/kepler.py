import numpy as np

def kepler_propagation(r0, v0, dt, mu=398600.44):
    """
    Propagates position and velocity vectors using Universal Variables.
    
    Parameters:
    r0 (list/ndarray): Initial position vector [x, y, z] in km.
    v0 (list/ndarray): Initial velocity vector [vx, vy, vz] in km/s.
    dt (float): Propagation time step in seconds.
    mu (float): Standard gravitational parameter (default is Earth, km^3/s^2).
    
    Returns:
    r (ndarray): Final position vector [x, y, z] in km.
    v (ndarray): Final velocity vector [vx, vy, vz] in km/s.
    """
    r0 = np.array(r0, dtype=float)
    v0 = np.array(v0, dtype=float)
    
    # 1. Calculate initial magnitudes and invariants
    r0_mag = np.linalg.norm(r0)
    v0_mag = np.linalg.norm(v0)
    
    # Reciprocal of semi-major axis (alpha)
    alpha = (2.0 / r0_mag) - (v0_mag**2 / mu)
    
    # Radial velocity component (r0 * v0 dot product)
    sigma0 = np.dot(r0, v0) / np.sqrt(mu)
    
    # 2. Universal Kepler Solver (Newton-Raphson method)
    # Initial guess for universal anomaly (chi)
    chi = np.sqrt(mu) * alpha * dt if abs(alpha) > 1e-6 else np.sqrt(mu) * dt / r0_mag
    
    tolerance = 1e-12
    max_iterations = 200
    
    for _ in range(max_iterations):
        z = alpha * chi**2
        
        # Evaluate Stumpff functions C(z) and S(z)
        if z > 1e-5:
            c = (1.0 - np.cos(np.sqrt(z))) / z
            s = (np.sqrt(z) - np.sin(np.sqrt(z))) / np.sqrt(z**3)
        elif z < -1e-5:
            c = (np.cosh(np.sqrt(-z)) - 1.0) / (-z)
            s = (np.sinh(np.sqrt(-z)) - np.sqrt(-z)) / np.sqrt((-z)**3)
        else:
            c = 1.0 / 2.0 - z / 24.0 + z**2 / 720.0
            s = 1.0 / 6.0 - z / 120.0 + z**2 / 5040.0
            
        # Kepler's equation in universal variables
        f_chi = (r0_mag * chi * (1.0 - z * s) + 
                 sigma0 * chi**2 * c + 
                 chi**3 * s - np.sqrt(mu) * dt)
        
        # Derivative of Kepler's equation
        f_dot_chi = chi**2 * c + sigma0 * chi * (1.0 - z * s) + r0_mag * (1.0 - z * c)
        
        # Update chi
        dx = f_chi / f_dot_chi
        chi -= dx
        
        if abs(dx) < tolerance:
            break
            
    # 3. Compute f and g functions (and their derivatives)
    f = 1.0 - (chi**2 / r0_mag) * c
    g = dt - (chi**3 / np.sqrt(mu)) * s
    
    # Compute final position
    r = f * r0 + g * v0
    r_mag = np.linalg.norm(r)
    
    f_dot = (np.sqrt(mu) / (r_mag * r0_mag)) * (alpha * chi**3 * s - chi)
    g_dot = 1.0 - (chi**2 / r_mag) * c
    
    # Compute final velocity
    v = f_dot * r0 + g_dot * v0
    
    return r, v

# ==========================================
# Example Usage (Low Earth Orbit Satellite)
# ==========================================
if __name__ == "__main__":
    # Initial State (approx. 7000 km altitude/orbit radius)
    r_start = [7000.0, 0.0, 0.0]        # meters
    v_start = [0.0, 7.5460, 0.0]           # meters/second
    time_delta = 60.0                    # 1 minute
    
    r_end, v_end = kepler_propagation(r_start, v_start, time_delta)
    
    print(f"Initial Position: {r_start} m")
    print(f"Initial Velocity: {v_start} m/s\n")
    print(f"Propagated Position (after {time_delta}s):")
    print(f"  X: {r_end[0]:.3f} km")
    print(f"  Y: {r_end[1]:.3f} km")
    print(f"  Z: {r_end[2]:.3f} km")
    print(f"Propagated Velocity:")
    print(f"  Vx: {v_end[0]:.3f} km/s")
    print(f"  Vy: {v_end[1]:.3f} km/s")
    print(f"  Vz: {v_end[2]:.3f} km/s")