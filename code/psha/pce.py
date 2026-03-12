import numpy as np
from scipy.stats import norm
from ais_psha.SHpmc import Run_pmc_normal_integ3
import chaospy as cp

class PCE_medianGMM():
    def __init__(self, GMi=0.1, lnmed=[0], lnsigma=0.5, sigma_mu=0.2, max_order = 6):

        self.GMi = GMi
        self.lnGMi = np.log(GMi)
        self.lnmed = lnmed
        self.lnsigma = lnsigma
        self.sigma_mu = sigma_mu
        self.max_order = max_order
        self.Nmarginal = len(lnmed)

        self.a = -self.sigma_mu**2 / (2*self.lnsigma**2) - 1/2
        self.b = (self.lnGMi-self.lnmed) * self.sigma_mu / self.lnsigma**2
        self.c = -(self.lnGMi-self.lnmed)**2 / (2 * self.lnsigma**2)

        self.alpha = self.sigma_mu / (2*self.lnsigma*np.sqrt(np.pi)) * np.exp( self.c - self.b**2/(4*self.a)  )


    def coeff_exceed_prob(self, order):

        match order:
            case 0:
                Ck = 1 - norm.cdf( (self.lnGMi - self.lnmed) / np.sqrt(self.sigma_mu**2 + self.lnsigma**2) )
                return Ck
            case 1:
                const = self.alpha
                numer = 1
                denom = (-self.a)**(1/2)
            case 2:
                const = (self.alpha / 2) 
                numer = self.b
                denom = 2*(-self.a)**(3/2)
            case 3:
                const = (self.alpha / 6) 
                numer = -2*self.a*(1+2*self.a) + self.b**2
                denom = 4 * (-self.a)**(5/2)
            case 4:
                const = (self.alpha / 24) 
                numer = -self.b * ( 6*self.a*(1+2*self.a) - self.b**2 )
                denom = 8 * (-self.a)**(7/2)
            case 5:
                const = (self.alpha / 120) 
                numer = 12 * self.a**2 * (1+2*self.a)**2 -12*self.a*(1+2*self.a)*self.b**2 + self.b**4
                denom = 16 * (-self.a)**(9/2)
            case 6:
                const = (self.alpha / 720) 
                numer = self.b * 60*self.a**2 * (1+2*self.a)**2 - 20*self.a*(1+2*self.a)*self.b**2 + self.b**4
                denom = 32 * (-self.a)**(11/2)
            case _:
                raise ValueError("order should be 1, 2, ..., 6")
            
        
        
        Ck = const * numer / denom 

        return Ck
    
    ############# modify this ###################
    def coeff_exceed_prob_projection(self, order, func, **f_kwarg):
        theta_dist = cp.Normal(0, self. sigma_mu)
        poly = cp.stieltjes(order, theta_dist)

        # Sample from the distribution
        samples = theta_dist.sample(20)
        lambda_vals = func(samples, **f_kwarg) ####################

        # Fit PCE surrogate
        coeffs = cp.fit_regression(poly, samples, lambda_vals)

        print(coeffs)
    

        match order:
            case 0:
                Ck = 1 - norm.cdf( (self.lnGMi - self.lnmed) / np.sqrt(self.sigma_mu**2 + self.lnsigma**2) )
                return Ck
            case 1:
                const = self.alpha
                numer = 1
                denom = (-self.a)**(1/2)
            case 2:
                const = (self.alpha / 2) 
                numer = self.b
                denom = 2*(-self.a)**(3/2)
            case 3:
                const = (self.alpha / 6) 
                numer = -2*self.a*(1+2*self.a) + self.b**2
                denom = 4 * (-self.a)**(5/2)
            case 4:
                const = (self.alpha / 24) 
                numer = -self.b * ( 6*self.a*(1+2*self.a) - self.b**2 )
                denom = 8 * (-self.a)**(7/2)
            case 5:
                const = (self.alpha / 120) 
                numer = 12 * self.a**2 * (1+2*self.a)**2 -12*self.a*(1+2*self.a)*self.b**2 + self.b**4
                denom = 16 * (-self.a)**(9/2)
            case 6:
                const = (self.alpha / 720) 
                numer = self.b * 60*self.a**2 * (1+2*self.a)**2 - 20*self.a*(1+2*self.a)*self.b**2 + self.b**4
                denom = 32 * (-self.a)**(11/2)
            case _:
                raise ValueError("order should be 1, 2, ..., 6")
                
            
            
        Ck = const * numer / denom 

        return Ck
    ########################################################
    

    def run_PCE(self, Nxi):
        """
        x = standard normal random variable
        """
        y_hat = np.zeros((self.Nmarginal, Nxi))
        x = np.sort(np.random.normal(size=Nxi))
        
        for order in range(0,self.max_order+1):
            c = self.coeff_exceed_prob(order)
            
            psi = self.hermite_poly(x, order = order)
            
            y_hat += c[:,np.newaxis] * psi
            #print("yhat", y_hat_order)
            #y_hat+=c*psi
        print(y_hat)
            
        return y_hat
    
def hermite_poly(x, order=0):
        if np.isscalar(x):  # Check if the input is a float
            x=np.array([x])

        Nsmpl = len(x)
        match order:
            case 0:
                return np.full(Nsmpl, 1)
            case 1:
                return x
            case 2:
                return x**2 - 1
            case 3:
                return x**3 - 3*x
            case 4:
                return x**4 - 6*x**2 + 3
            case 5:
                return x**5 - 10*x**3 + 15*x
            case 6:
                return x**6 - 15*x**4 + 45*x**2 - 15
            case _:
                raise ValueError("order should be 0, 1, 2, ..., 6")
            

