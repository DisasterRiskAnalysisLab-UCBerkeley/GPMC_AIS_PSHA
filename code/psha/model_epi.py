import numpy as np
import scipy.stats as stats

class PSHAepi:
    def __init__(self, dist_type, **kwargs):
        """
        Initialize the distribution.
        
        Parameters:
        - dist_type: 'normal', 'truncnorm', 'uniform', 'expon', or 'custom'
        - kwargs: Parameters required for each distribution.
            - Normal: mean (loc), std (scale)
            - Truncated Normal: mean (loc), std (scale), lower (a), upper (b)
            - Uniform: lower (low), upper (high)
            - Exponential: location (loc), scale (scale)
            - Custom: bin_edges (bin_edges), probabilities (prob)
        """
        self.dist_type = dist_type.lower()
        
        if self.dist_type == "normal":
            self.mean = kwargs.get("loc", 0)
            self.std = kwargs.get("scale", 1)
            self.dist = stats.norm(self.mean, self.std)
        
        elif self.dist_type == "truncnorm":
            self.mean = kwargs.get("loc", 0)
            self.std = kwargs.get("scale", 1)
            self.lower = kwargs.get("low", -np.inf)
            self.upper = kwargs.get("high", np.inf)
            self.a, self.b = (self.lower - self.mean) / self.std, (self.upper - self.mean) / self.std
            self.dist = stats.truncnorm(self.a, self.b, loc=self.mean, scale=self.std)
        
        elif self.dist_type == "uniform":
            self.low = kwargs.get("low", 0)
            self.high = kwargs.get("high", 1)
            self.dist = stats.uniform(self.low, self.high - self.low)

        elif self.dist_type == "expon":
            self.loc = kwargs.get("loc", 0)
            self.scale = kwargs.get("scale", 1)
            self.dist = stats.expon(loc=self.loc, scale=self.scale)

        elif self.dist_type == "custom":
            self.bin_edges = kwargs.get("bin_edges")
            self.probabilities = kwargs.get("prob")
            self.dist = custom_prob(self.bin_edges, self.probabilities)
            
        
        else:
            raise ValueError("Unsupported distribution type. Choose from 'normal', 'truncnorm', 'uniform', or 'expon'.")

    def pdf(self, x):
        """Returns the probability density function (PDF) at x."""
        return self.dist.pdf(x)

    def sample(self, size=1):
        """Generates n random samples from the distribution."""
        return self.dist.rvs(size=size)
    
    def ppf(self, p):
        return self.dist.ppf(p)
    

class custom_prob:
    def __init__(self, bin_edges, prob):
        self.bin_edges = bin_edges
        self.prob = prob
        self.cum_prob = np.cumsum(prob)
        self.cum_prob /= self.cum_prob[-1]  # Normalize to ensure sum to 1
    def pdf(self, x):
        idx = np.searchsorted(self.bin_edges, x, side='right') - 1
        idx = np.clip(idx, 0, len(self.prob) - 1)
        return self.prob[idx] / np.diff(self.bin_edges)[idx]
    
    def rvs(self, size=1):
        random_values = np.random.rand(size)
        bin_indices = np.searchsorted(self.cum_prob, random_values)
        bin_indices = np.clip(bin_indices, 0, len(self.bin_edges) - 2)
        bin_widths = np.diff(self.bin_edges)[bin_indices]
        bin_starts = self.bin_edges[bin_indices]
        samples = bin_starts + np.random.rand(size) * bin_widths
        return samples
    
    def ppf(self, p):
        p = np.atleast_1d(p).astype(float)
        bin_indices = np.searchsorted(self.cum_prob, p)
        bin_indices = np.clip(bin_indices, 0, len(self.bin_edges) - 2)
        bin_widths = np.diff(self.bin_edges)[bin_indices]
        bin_starts = self.bin_edges[bin_indices]

        prev_cum = np.zeros_like(p)
        mask = bin_indices > 0
        prev_cum[mask] = self.cum_prob[bin_indices[mask] - 1]

        denom = self.cum_prob[bin_indices] - prev_cum
        frac = np.zeros_like(p)
        nonzero = denom > 0
        frac[nonzero] = (p[nonzero] - prev_cum[nonzero]) / denom[nonzero]

        samples = bin_starts + frac * bin_widths
        return samples if samples.shape != () else samples.item()

