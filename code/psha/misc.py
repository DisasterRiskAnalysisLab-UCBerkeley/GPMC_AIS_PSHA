import numpy as np
def xyz2dist(site, xyz):
    xyz = np.array(xyz)
    site = np.array(site)
    
    x,y,z = xyz.T
    x0, y0, z0 = site.T

    r = ((x-x0)**2 + (y-y0)**2 + (z-z0)**2)**0.5
    return r



import numpy as np
def generalized_sobol_first_order(X, Y, i, n_bins=20):
    xi = X[:, i]
    y = Y
    total_var = np.var(y, ddof=1)
    
    # Bin xi into intervals
    bin_edges = np.linspace(np.min(xi), np.max(xi), n_bins + 1)
    bin_indices = np.digitize(xi, bin_edges) - 1

    conditional_means = np.zeros(n_bins)
    bin_counts = np.zeros(n_bins)
    
    for j in range(n_bins):
        bin_mask = bin_indices == j
        if np.any(bin_mask):
            conditional_means[j] = np.mean(y[bin_mask])
            bin_counts[j] = np.sum(bin_mask)
    
    weights = bin_counts / np.sum(bin_counts)
    
    # Weighted variance
    mean_total = np.sum(weights * conditional_means)
    var_conditional = np.sum(weights * (conditional_means - mean_total) ** 2)
    
    return var_conditional / total_var


def compute_first_order_sobol(f_model, X):
    N = X.shape[0]
    d = X.shape[1]

    Y = np.array([f_model(x) for x in X])
    VY = np.var(Y, ddof=1)

    Si = np.zeros(d)
    for i in range(d):
        A = X.copy()
        B = X.copy()

        # Random shuffle column i in B
        np.random.shuffle(B[:, i])

        # Create C_i matrix: replace column i of A with column i of B
        C_i = A.copy()
        C_i[:, i] = B[:, i]

        # Evaluate model
        fA = np.array([f_model(x) for x in A])
        fC_i = np.array([f_model(x) for x in C_i])

        # Compute estimator of first-order Sobol index
        Si[i] = np.mean(fA * (fC_i - fA)) / VY

    return Si