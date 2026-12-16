import numpy as np
import time

def save_array(filename, arr):
    with open(filename, "wb") as f:
        np.save(f, arr)

def emulate_market(p, eta, K, N, E=1, max_steps=1000):
    f = np.zeros(N)
    H = round(N*eta)  
    I = N-H

    # Init the prediction array
    f[-H:] = np.random.choice([-1, 1], size=H)
    f[:I] = np.random.choice([-1, 1], p=[1-p, p], size=I)
    
    for step in range(max_steps):
        random_idxs = np.random.choice(range(I, N), size=H)
        f_old = f.copy()
        
        for idx in random_idxs:
            adjusted_range = [n for n in range(N) if n != idx]
            group = np.random.choice(adjusted_range, size=K, replace=False)
            f[idx] = np.sign(np.sum(f[group]))

        if np.array_equal(f_old, f):
            break

    return np.round(1/H * np.sum(f[-H:] == E), 6)

def run_simul(N, p, K, reps, eta_reps, E=1, max_steps=500):
    q_simul = np.zeros((reps, eta_steps))
    eta_simul = np.linspace(0.1, 1, eta_steps)

    for i in range(reps):
        q_simul[i,:] = np.array([emulate_market(p, eta, K, N, E, max_steps) for eta in eta_simul])

    run_filename = f"simul/q_simulated_{N}_{p}_{K}_{reps}.npy"
    save_array(run_filename, q_simul)


if __name__ == "__main__":
    N_list = [200, 1000, 10_000]
    p = 0.55
    K = 11
    reps = 150
    eta_steps = 100

    for N in N_list: 
        print(f"[...] Running market simulation with: N={N}, p={p}, K={K}, reps={reps}")
        ti = time.time()
        run_simul(N, p, K, reps, eta_steps)
        print(f"[+] Simulation completed in {time.strftime('%H:%M:%S', time.gmtime(time.time()-ti))}")
