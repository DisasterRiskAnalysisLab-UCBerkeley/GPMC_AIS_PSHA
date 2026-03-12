import numpy as np
def ask14_array(M, R, Vs30=760.0, T="PGA"):
    """
    Calculates the median and standard deviation of ground motion for multiple
    magnitude-distance pairs using the ASK14 Ground Motion Model.
    
    Parameters
    ----------
    M : float or array-like
        Moment magnitude(s)
    R : float or array-like
        Rupture distance(s) in km
    Vs30 : float, optional
        Shear wave velocity averaged over top 30 m (in m/s), default is 760.0 m/s
    T : str or float, optional
        Period of interest. Use "PGA" for peak ground acceleration or a float value
        for spectral acceleration at that period. Currently only "PGA" is supported.
        
    Returns
    -------
    tuple
        (median_values, sigma_values)
        - median_values: Array of median ground motion predictions (in g)
        - sigma_values: Array of total standard deviations
    
    Notes
    -----
    This function handles vectorized input by calling ask_2014_pga for each pair
    of M and R values.
    """
    # If T is PGA, use our existing function
    if T == "PGA":
        #print(M,R)
        # Convert inputs to numpy arrays if they aren't already
        M_array = np.atleast_1d(M)
        R_array = np.atleast_1d(R)
        
        # Check that lengths match
        if len(M_array) != len(R_array):
            raise ValueError("M and R must have the same length")
        
        # Initialize arrays for results
        n = len(M_array)
        median_values = np.zeros(n)
        sigma_values = np.zeros(n)
        
        # Compute each value
        for i in range(n):
            median_values[i], sigma_values[i] = ask_2014_pga(M=M_array[i], Rrup=R_array[i], Vs30=Vs30)
        #print(median_values)
        
        # If single value, return scalars instead of length-1 arrays
        if n == 1:
            return median_values[0], sigma_values[0]
        return median_values, sigma_values
    else:
        raise NotImplementedError("Only PGA is currently supported")
    

def ask_2014_pga(M, Rrup, Vs30=1130.0, Rjb=None, Rx=0.0, Ry0=999.0, Ztor=999.0, 
                dip=90.0, lambda_angle=0.0, after_shock=0, HW=0, W=999.0, 
                Z10=999.0, Vs30_code=0, region=1, CRjb=999.9):
    """
    Calculates the median and standard deviation of Peak Ground Acceleration (PGA)
    using the ASK14 Ground Motion Model (GMM).

    This function implements the Abrahamson, Silva, and Kamai (2014) ground motion
    prediction equation for PGA. It's based on the NGA-West2 database and includes 
    terms for magnitude scaling, distance attenuation, hanging wall effects, style of 
    faulting, site response, basin effects, and regional differences.

    Parameters
    ----------
    M : float
        Moment magnitude
    Rjb : float
        Joyner-Boore distance (km) - closest distance to surface projection of rupture plane
    Vs30 : float, optional
        Shear wave velocity averaged over top 30 m (in m/s), default is 1130.0 m/s
    Rrup : float, optional
        Closest distance (km) to the ruptured plane, default equals Rjb
    Rx : float, optional
        Site coordinate (km) perpendicular to fault strike, default is 0.0
    Ry0 : float, optional
        Horizontal distance off the end of rupture measured parallel to strike (km), 
        default is 999.0 (unknown)
    Ztor : float, optional
        Depth (km) to the top of ruptured plane, default is 999.0 (unknown)
    dip : float, optional
        Fault dip angle (in degrees), default is 90.0
    lambda_angle : float, optional
        Rake angle (in degrees), default is 0.0 (strike-slip)
    after_shock : int, optional
        Flag for aftershocks: 0 for Class 1 (mainshock), 1 for Class 2, default is 0
    HW : int, optional
        Flag for hanging wall sites: 1 for sites on hanging wall side, 0 otherwise, default is 0
    W : float, optional
        Down-dip rupture width (km), default is 999.0 (unknown)
    Z10 : float, optional
        Basin depth (km): depth to 1 km/s shear-wave horizon, default is 999.0 (unknown)
    Vs30_code : int, optional
        Code for Vs30 measurement: 0 for measured Vs30, 1 for inferred Vs30, default is 0
    region : int, optional
        Region indicator: 0=global, 1=California, 2=Japan, 3=China, 
        4=Italy, 5=Turkey, 6=Taiwan, default is 1 (California)
    CRjb : float, optional
        Centroid Joyner-Boore distance for aftershock scaling, default is 999.9 (not an aftershock)

    Returns
    -------
    tuple
        (median_pga, total_sigma)
        - median_pga: Median PGA prediction (in g)
        - total_sigma: Logarithmic total standard deviation of PGA prediction
    
    Notes
    -----
    When parameters like Ztor, W, or Z10 are set to 999.0, the function will
    calculate appropriate values based on empirical relationships.
    
    The function handles special cases for magnitude and distance scaling relationships.
    
    Reference: Abrahamson, N.A., Silva, W.J., and Kamai, R. (2014). "Summary of the 
    ASK14 ground motion relation for active crustal regions." Earthquake Spectra, 30(3).
    """
    # If Rrup is not provided, use Rjb
    if Rjb is None:
        Rjb = Rrup
        
    # Index for PGA in the original R code's period array (0-based index for Python)
    ip = 22 # Corresponds to Period T=0

    # Model coefficients (extracted from the R code for all periods)
    period = np.array([0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75,
                       1, 1.5, 2, 3, 4, 5, 6, 7.5, 10, 0, -1])

    Vlin = np.array([660.0000, 680.0000, 770.0000, 915.0000, 960.0000, 910.0000, 740.0000, 590.0000, 495.0000,
                     430.0000, 360.0000, 340.0000, 330.0000, 330.0000, 330.0000, 330.0000, 330.0000, 330.0000,
                     330.0000, 330.0000, 330.0000, 330.0000, 660.0000, 330.0000])

    b = np.array([-1.4700, -1.4590, -1.3900, -1.2190, -1.1520, -1.2300, -1.5870, -2.0120, -2.4110, -2.7570,
                  -3.2780, -3.5990, -3.8000, -3.5000, -2.4000, -1.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000,
                  0.0000, -1.4700, -2.0200])

    n = np.array([1.5000, 1.5000, 1.5000, 1.5000, 1.5000, 1.5000, 1.5000, 1.5000, 1.5000, 1.5000, 1.5000, 1.5000,
                  1.5000, 1.5000, 1.5000, 1.5000, 1.5000, 1.5000, 1.5000, 1.5000, 1.5000, 1.5000, 1.5000, 1.5000])

    M1 = np.array([6.7500, 6.7500, 6.7500, 6.7500, 6.7500, 6.7500, 6.7500, 6.7500, 6.7500, 6.7500, 6.7500, 6.7500,
                   6.7500, 6.7500, 6.7500, 6.7500, 6.8200, 6.9200, 7.0000, 7.0600, 7.1450, 7.2500, 6.7500, 6.7500])

    c = np.array([2.4000, 2.4000, 2.4000, 2.4000, 2.4000, 2.4000, 2.4000, 2.4000, 2.4000, 2.4000, 2.4000, 2.4000,
                  2.4000, 2.4000, 2.4000, 2.4000, 2.4000, 2.4000, 2.4000, 2.4000, 2.4000, 2.4000, 2.4000, 2400.0000])

    c4 = np.array([4.5000, 4.5000, 4.5000, 4.5000, 4.5000, 4.5000, 4.5000, 4.5000, 4.5000, 4.5000, 4.5000, 4.5000,
                   4.5000, 4.5000, 4.5000, 4.5000, 4.5000, 4.5000, 4.5000, 4.5000, 4.5000, 4.5000, 4.5000, 4.5000])

    a1 = np.array([0.5870, 0.5980, 0.6020, 0.7070, 0.9730, 1.1690, 1.4420, 1.6370, 1.7010, 1.7120, 1.6620, 1.5710,
                   1.2990, 1.0430, 0.6650, 0.3290, -0.0600, -0.2990, -0.5620, -0.8750, -1.3030, -1.9280,
                   0.5870, 5.9750])

    a2 = np.array([-0.7900, -0.7900, -0.7900, -0.7900, -0.7900, -0.7900, -0.7900, -0.7900, -0.7900, -0.7900,
                   -0.7900, -0.7900, -0.7900, -0.7900, -0.7900, -0.7900, -0.7900, -0.7900, -0.7650, -0.7110,
                   -0.6340, -0.5290, -0.7900, -0.9190])

    a3 = np.array([0.2750, 0.2750, 0.2750, 0.2750, 0.2750, 0.2750, 0.2750, 0.2750, 0.2750, 0.2750, 0.2750, 0.2750,
                   0.2750, 0.2750, 0.2750, 0.2750, 0.2750, 0.2750, 0.2750, 0.2750, 0.2750, 0.2750, 0.2750, 0.2750])

    a4 = np.array([-0.1000, -0.1000, -0.1000, -0.1000, -0.1000, -0.1000, -0.1000, -0.1000, -0.1000, -0.1000,
                   -0.1000, -0.1000, -0.1000, -0.1000, -0.1000, -0.1000, -0.1000, -0.1000, -0.1000, -0.1000,
                   -0.1000, -0.1000, -0.1000, -0.1000])

    a5 = np.array([-0.4100, -0.4100, -0.4100, -0.4100, -0.4100, -0.4100, -0.4100, -0.4100, -0.4100, -0.4100,
                   -0.4100, -0.4100, -0.4100, -0.4100, -0.4100, -0.4100, -0.4100, -0.4100, -0.4100, -0.4100,
                   -0.4100, -0.4100, -0.4100, -0.4100])

    a6 = np.array([2.1541, 2.1461, 2.1566, 2.0845, 2.0285, 2.0408, 2.1208, 2.2241, 2.3124, 2.3383, 2.4688, 2.5586,
                   2.6821, 2.7630, 2.8355, 2.8973, 2.9061, 2.8888, 2.8984, 2.8955, 2.8700, 2.8431, 2.1541, 2.3657])

    a7 = np.array([0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000,
                   0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000])

    a8 = np.array([-0.0150, -0.0150, -0.0150, -0.0150, -0.0150, -0.0150, -0.0220, -0.0300, -0.0380, -0.0450,
                   -0.0550, -0.0650, -0.0950, -0.1100, -0.1240, -0.1380, -0.1720, -0.1970, -0.2180, -0.2350,
                   -0.2550, -0.2850, -0.0150, -0.0940])

    a10 = np.array([1.7350, 1.7180, 1.6150, 1.3580, 1.2580, 1.3100, 1.6600, 2.2200, 2.7700, 3.2500, 3.9900, 4.4500,
                    4.7500, 4.3000, 2.6000, 0.5500, -0.9500, -0.9500, -0.9300, -0.9100, -0.8700, -0.8000,
                    1.7350, 2.3600])

    a11 = np.array([0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000,
                    0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000])

    a12 = np.array([-0.1000, -0.1000, -0.1000, -0.1000, -0.1000, -0.1000, -0.1000, -0.1000, -0.1000, -0.1000,
                    -0.1000, -0.1000, -0.1000, -0.1000, -0.1000, -0.1000, -0.1000, -0.1000, -0.1000, -0.2000,
                    -0.2000, -0.2000, -0.1000, -0.1000])

    a13 = np.array([0.6000, 0.6000, 0.6000, 0.6000, 0.6000, 0.6000, 0.6000, 0.6000, 0.6000, 0.6000, 0.5800, 0.5600,
                    0.5300, 0.5000, 0.4200, 0.3500, 0.2000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.6000, 0.2500])

    a14 = np.array([-0.3000, -0.3000, -0.3000, -0.3000, -0.3000, -0.3000, -0.3000, -0.3000, -0.2400, -0.1900,
                    -0.1100, -0.0400, 0.0700, 0.1500, 0.2700, 0.3500, 0.4600, 0.5400, 0.6100, 0.6500, 0.7200, 0.8000,
                    -0.3000, 0.2200])

    a15 = np.array([1.1000, 1.1000, 1.1000, 1.1000, 1.1000, 1.1000, 1.1000, 1.1000, 1.1000, 1.0300, 0.9200, 0.8400,
                    0.6800, 0.5700, 0.4200, 0.3100, 0.1600, 0.0500, -0.0400, -0.1100, -0.1900, -0.3000, 1.1000,
                    0.3000])

    a17 = np.array([-0.0072, -0.0073, -0.0075, -0.0080, -0.0089, -0.0095, -0.0095, -0.0086, -0.0074, -0.0064,
                    -0.0043, -0.0032, -0.0025, -0.0025, -0.0022, -0.0019, -0.0015, -0.0010, -0.0010, -0.0010,
                    -0.0010, -0.0010, -0.0072, -0.0005])

    a43 = np.array([0.1000, 0.1000, 0.1000, 0.1000, 0.1000, 0.1000, 0.1000, 0.1000, 0.1000, 0.1000, 0.1000, 0.1000,
                    0.1400, 0.1700, 0.2200, 0.2600, 0.3400, 0.4100, 0.5100, 0.5500, 0.4900, 0.4200, 0.1000, 0.2800])

    a44 = np.array([0.0500, 0.0500, 0.0500, 0.0500, 0.0500, 0.0500, 0.0500, 0.0500, 0.0500, 0.0500, 0.0700, 0.1000,
                    0.1400, 0.1700, 0.2100, 0.2500, 0.3000, 0.3200, 0.3200, 0.3200, 0.2750, 0.2200, 0.0500, 0.1500])

    a45 = np.array([0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0300, 0.0600, 0.1000,
                    0.1400, 0.1700, 0.2000, 0.2200, 0.2300, 0.2300, 0.2200, 0.2000, 0.1700, 0.1400, 0.0000, 0.0900])

    a46 = np.array([-0.0500, -0.0500, -0.0500, -0.0500, -0.0500, -0.0500, -0.0500, -0.0300, 0.0000, 0.0300,
                    0.0600, 0.0900, 0.1300, 0.1400, 0.1600, 0.1600, 0.1600, 0.1400, 0.1300, 0.1000, 0.0900, 0.0800,
                    -0.0500, 0.0700])

    a25 = np.array([-0.0015, -0.0015, -0.0016, -0.0020, -0.0027, -0.0033, -0.0035, -0.0033, -0.0029, -0.0027,
                    -0.0023, -0.0020, -0.0010, -0.0005, -0.0004, -0.0002, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000,
                    0.0000, -0.0015, -0.0001])

    a28 = np.array([0.0025, 0.0024, 0.0023, 0.0027, 0.0032, 0.0036, 0.0033, 0.0027, 0.0024, 0.0020, 0.0010, 0.0008,
                    0.0007, 0.0007, 0.0006, 0.0003, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0025, 0.0005])

    a29 = np.array([-0.0034, -0.0033, -0.0034, -0.0033, -0.0029, -0.0025, -0.0025, -0.0031, -0.0036, -0.0039,
                    -0.0048, -0.0050, -0.0041, -0.0032, -0.0020, -0.0017, -0.0020, -0.0020, -0.0020, -0.0020,
                    -0.0020, -0.0020, -0.0034, -0.0037])

    a31 = np.array([-0.1503, -0.1479, -0.1447, -0.1326, -0.1353, -0.1128, 0.0383, 0.0775, 0.0741, 0.2548, 0.2136,
                    0.1542, 0.0787, 0.0476, -0.0163, -0.1203, -0.2719, -0.2958, -0.2718, -0.2517, -0.1400,
                    -0.0216, -0.1503, -0.1462])

    a36 = np.array([0.2650, 0.2550, 0.2490, 0.2020, 0.1260, 0.0220, -0.1360, -0.0780, 0.0370, -0.0910, 0.1290,
                    0.3100, 0.5050, 0.3580, 0.1310, 0.1230, 0.1090, 0.1350, 0.1890, 0.2150, 0.1500, 0.0920, 0.2650,
                    0.3770])

    a37 = np.array([0.3370, 0.3280, 0.3200, 0.2890, 0.2750, 0.2560, 0.1620, 0.2240, 0.2480, 0.2030, 0.2320, 0.2520,
                    0.2080, 0.2080, 0.1080, 0.0680, -0.0230, 0.0280, 0.0310, 0.0240, -0.0700, -0.1590, 0.3370,
                    0.2120])

    a38 = np.array([0.1880, 0.1840, 0.1800, 0.1670, 0.1730, 0.1890, 0.1080, 0.1150, 0.1220, 0.0960, 0.1230, 0.1340,
                    0.1290, 0.1520, 0.1180, 0.1190, 0.0930, 0.0840, 0.0580, 0.0650, 0.0000, -0.0500, 0.1880, 0.1570])

    a39 = np.array([0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000,
                    0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000])

    a40 = np.array([0.0880, 0.0880, 0.0930, 0.1330, 0.1860, 0.1600, 0.0680, 0.0480, 0.0550, 0.0730, 0.1430, 0.1600,
                    0.1580, 0.1450, 0.1310, 0.0830, 0.0700, 0.1010, 0.0950, 0.1330, 0.1510, 0.1240, 0.0880, 0.0950])

    a41 = np.array([-0.1960, -0.1940, -0.1750, -0.0900, 0.0900, 0.0060, -0.1560, -0.2740, -0.2480, -0.2030,
                    -0.1540, -0.1590, -0.1410, -0.1440, -0.1260, -0.0750, -0.0210, 0.0720, 0.2050, 0.2850,
                    0.3290, 0.3010, -0.1960, -0.0380])

    a42 = np.array([0.0440, 0.0610, 0.1620, 0.4510, 0.5060, 0.3350, -0.0840, -0.1780, -0.1870, -0.1590, -0.0230,
                    -0.0290, 0.0610, 0.0620, 0.0370, -0.1430, -0.0280, -0.0970, 0.0150, 0.1040, 0.2990,
                    0.2430, 0.0440, 0.0650])

    s1 = np.array([0.7540, 0.7600, 0.7810, 0.8100, 0.8100, 0.8100, 0.8010, 0.7890, 0.7700, 0.7400, 0.6990, 0.6760,
                   0.6310, 0.6090, 0.5780, 0.5550, 0.5480, 0.5270, 0.5050, 0.4770, 0.4570, 0.4290, 0.7540, 0.6620])

    s2 = np.array([0.5200, 0.5200, 0.5200, 0.5300, 0.5400, 0.5500, 0.5600, 0.5650, 0.5700, 0.5800, 0.5900, 0.6000,
                   0.6150, 0.6300, 0.6400, 0.6500, 0.6400, 0.6300, 0.6300, 0.6300, 0.6300, 0.6300, 0.5200, 0.5100])

    s3 = np.array([0.4700, 0.4700, 0.4700, 0.4700, 0.4700, 0.4700, 0.4700, 0.4700, 0.4700, 0.4700, 0.4700, 0.4700,
                   0.4700, 0.4700, 0.4700, 0.4700, 0.4700, 0.4700, 0.4700, 0.4700, 0.4700, 0.4700, 0.4700, 0.3800])

    s4 = np.array([0.3600, 0.3600, 0.3600, 0.3600, 0.3600, 0.3600, 0.3600, 0.3600, 0.3600, 0.3600, 0.3600, 0.3600,
                   0.3600, 0.3600, 0.3600, 0.3600, 0.3600, 0.3600, 0.3600, 0.3600, 0.3600, 0.3600, 0.3600, 0.3800])

    s1_m = np.array([0.7410, 0.7470, 0.7690, 0.7980, 0.7980, 0.7950, 0.7730, 0.7530, 0.7290, 0.6930, 0.6440, 0.6160,
                     0.5660, 0.5410, 0.5060, 0.4800, 0.4720, 0.4470, 0.4250, 0.3950, 0.3780, 0.3590, 0.7410, 0.6600])

    s2_m = np.array([0.5010, 0.5010, 0.5010, 0.5120, 0.5220, 0.5270, 0.5190, 0.5140, 0.5130, 0.5190, 0.5240, 0.5320,
                     0.5480, 0.5650, 0.5760, 0.5870, 0.5760, 0.5650, 0.5680, 0.5710, 0.5750, 0.5850, 0.5010, 0.5100])

    s5_JP = np.array([0.5400, 0.5400, 0.5500, 0.5600, 0.5700, 0.5700, 0.5800, 0.5900, 0.6100, 0.6300, 0.6600, 0.6900,
                     0.7300, 0.7700, 0.8000, 0.8000, 0.8000, 0.7600, 0.7200, 0.7000, 0.6700, 0.6400, 0.5400, 0.5800])

    s6_JP = np.array([0.6300, 0.6300, 0.6300, 0.6500, 0.6900, 0.7000, 0.7000, 0.7000, 0.7000, 0.7000, 0.7000, 0.7000,
                     0.6900, 0.6800, 0.6600, 0.6200, 0.5500, 0.5200, 0.5000, 0.5000, 0.5000, 0.5000, 0.6300, 0.5300])


    # Extract coefficients for the specific period (PGA, index 22)
    Vlin_i = Vlin[ip]
    b_i = b[ip]
    n_i = n[ip]
    M1_i = M1[ip]
    c_i = c[ip]
    c4_i = c4[ip]
    a1_i = a1[ip]
    a2_i = a2[ip]
    a3_i = a3[ip]
    a4_i = a4[ip]
    a5_i = a5[ip]
    a6_i = a6[ip]
    a7_i = a7[ip]
    a8_i = a8[ip]
    a10_i = a10[ip]
    a11_i = a11[ip]
    a12_i = a12[ip]
    a13_i = a13[ip]
    a14_i = a14[ip]
    a15_i = a15[ip]
    a17_i = a17[ip]
    a43_i = a43[ip]
    a44_i = a44[ip]
    a45_i = a45[ip]
    a46_i = a46[ip]
    a25_i = a25[ip]
    a28_i = a28[ip]
    a29_i = a29[ip]
    a31_i = a31[ip]
    a36_i = a36[ip]
    a37_i = a37[ip]
    a38_i = a38[ip]
    a39_i = a39[ip]
    a40_i = a40[ip]
    a41_i = a41[ip]
    a42_i = a42[ip]
    s1_i = s1[ip]
    s2_i = s2[ip]
    s3_i = s3[ip]
    s4_i = s4[ip]
    s1_m_i = s1_m[ip]
    s2_m_i = s2_m[ip]
    s5_JP_i = s5_JP[ip]
    s6_JP_i = s6_JP[ip]

    M2 = 5.0

    # Fault type flags
    frv = 1 if (lambda_angle >= 30 and lambda_angle <= 150) else 0
    fnm = 1 if (lambda_angle >= -150 and lambda_angle <= -30) else 0

    # Default Ztor, W, Z10 if unknown (999)
    ztor_calc = Ztor
    if Ztor == 999.0:
        if frv:
            ztor_calc = max(2.704 - 1.226 * max(M - 5.849, 0), 0)**2
        else:
            ztor_calc = max(2.673 - 1.136 * max(M - 4.970, 0), 0)**2

    W_calc = W
    if W == 999.0:
        W_calc = min(18 / np.sin(dip / 180.0 * np.pi), 10**(-1.75 + 0.45 * M))

    Z10_calc = Z10
    if Z10 == 999.0:
        if region == 2: # Japan
             Z10_calc = np.exp(-5.23 / 2 * np.log((Vs30**2 + 412**2) / (1360**2 + 412**2))) / 1000.0
        else:
             Z10_calc = np.exp((-7.67 / 4) * np.log((Vs30**4 + 610**4) / (1360**4 + 610**4))) / 1000.0


    # Term f1 - Basic form
    if M > 5:
        c4m = c4_i
    elif M > 4 and M <= 5:
        c4m = c4_i - (c4_i - 1) * (5 - M)
    else:
        c4m = 1.0

    R = np.sqrt(Rrup**2 + c4m**2)

    if M > M1_i:
        f1 = a1_i + a5_i * (M - M1_i) + a8_i * (8.5 - M)**2 + (a2_i + a3_i * (M - M1_i)) * np.log(R) + a17_i * Rrup
    elif M >= M2 and M <= M1_i:
        f1 = a1_i + a4_i * (M - M1_i) + a8_i * (8.5 - M)**2 + (a2_i + a3_i * (M - M1_i)) * np.log(R) + a17_i * Rrup
    else:
        f1 = a1_i + a4_i * (M2 - M1_i) + a8_i * (8.5 - M2)**2 + a6_i * (M - M2) + a7_i * (M - M2)**2 + \
             (a2_i + a3_i * (M2 - M1_i)) * np.log(R) + a17_i * Rrup

    # Term f4 - Hanging wall model
    R1 = W_calc * np.cos(dip / 180.0 * np.pi)
    R2 = 3 * R1

    Ry1 = Rx * np.tan(20 / 180.0 * np.pi)

    h1 = 0.25
    h2 = 1.5
    h3 = -0.75

    T1 = (90 - dip) / 45.0 if dip > 30 else 60 / 45.0

    a2hw = 0.2
    if M > 6.5:
        T2 = 1 + a2hw * (M - 6.5)
    elif M > 5.5:
        T2 = 1 + a2hw * (M - 6.5) - (1 - a2hw) * (M - 6.5)**2
    else:
        T2 = 0.0

    if Rx <= R1:
        T3 = h1 + h2 * (Rx / R1) + h3 * (Rx / R1)**2
    elif Rx < R2:
        T3 = 1 - (Rx - R1) / (R2 - R1)
    else:
        T3 = 0.0

    T4 = 1 - ztor_calc**2 / 100 if ztor_calc < 10 else 0.0

    if Ry0 == 999.0 or Ry0 == 0:
        if Rjb == 0:
            T5 = 1.0
        elif Rjb < 30:
            T5 = 1 - Rjb / 30.0
        else:
            T5 = 0.0
    else:
        if Ry0 - Ry1 <= 0:
            T5 = 1.0
        elif Ry0 - Ry1 < 5:
            T5 = 1 - (Ry0 - Ry1) / 5.0
        else:
            T5 = 0.0

    f4 = a13_i * T1 * T2 * T3 * T4 * T5 if HW == 1 else 0.0

    # Term f6 - Depth to top rupture model
    f6 = a15_i * ztor_calc / 20.0 if ztor_calc < 20 else a15_i

    # Term: f7 and f8 - Style of Faulting
    if M > 5:
        f7 = a11_i
        f8 = a12_i
    elif M >= 4 and M <= 5:
        f7 = a11_i * (M - 4.0)
        f8 = a12_i * (M - 4.0)
    else:
        f7 = 0.0
        f8 = 0.0

    # Vs30-related parameters for site response
    T_i = period[ip] # Period for PGA is 0
    if T_i <= 0.5:
        V1 = 1500.0
    elif T_i < 3:
        V1 = np.exp(-0.35 * np.log(T_i / 0.5) + np.log(1500))
    else:
        V1 = 800.0

    Vs30s = Vs30 if Vs30 < V1 else V1
    Vs30star1180 = V1 if 1180 >= V1 else 1180.0

    # Term regional
    Ftw = (region == 6)
    Fcn = (region == 3)
    Fjp = (region == 2)

    # Japan Vs30 scaling interpolation
    if Vs30 < 150:
        y1 = a36_i
        y2 = a36_i
        x1 = 50
        x2 = 150
    elif Vs30 < 250:
        y1 = a36_i
        y2 = a37_i
        x1 = 150
        x2 = 250
    elif Vs30 < 350:
        y1 = a37_i
        y2 = a38_i
        x1 = 250
        x2 = 350
    elif Vs30 < 450:
        y1 = a38_i
        y2 = a39_i
        x1 = 350
        x2 = 450
    elif Vs30 < 600:
        y1 = a39_i
        y2 = a40_i
        x1 = 450
        x2 = 600
    elif Vs30 < 850:
        y1 = a40_i
        y2 = a41_i
        x1 = 600
        x2 = 850
    elif Vs30 < 1150:
        y1 = a41_i
        y2 = a42_i
        x1 = 850
        x2 = 1150
    else:
        y1 = a42_i
        y2 = a42_i
        x1 = 1150
        x2 = 3000

    f13Vs30 = y1 + (y2 - y1) / (x2 - x1) * (Vs30 - x1)

    # Taiwan Vs30 scaling
    f12Vs30 = a31_i * np.log(Vs30s / Vlin_i)
    f12Vs30_1180 = a31_i * np.log(Vs30star1180 / Vlin_i)

    Regional = Ftw * (f12Vs30 + a25_i * Rrup) + Fcn * (a28_i * Rrup) + Fjp * (f13Vs30 + a29_i * Rrup)
    Regional_1180 = Ftw * (f12Vs30_1180 + a25_i * Rrup) + Fcn * (a28_i * Rrup) + \
                    Fjp * (f13Vs30 + a29_i * Rrup)

    # Term f5 - site response model

    # Sa 1180
    f5_1180 = (a10_i + b_i * n_i) * np.log(Vs30star1180 / Vlin_i)
    Sa1180 = np.exp(f1 + f6 + frv * f7 + fnm * f8 + HW * f4 + f5_1180 + Regional_1180)

    if Vs30 >= Vlin_i:
        f5 = (a10_i + b_i * n_i) * np.log(Vs30s / Vlin_i)
    else:
        f5 = a10_i * np.log(Vs30s / Vlin_i) - b_i * np.log(Sa1180 + c_i) + \
             b_i * np.log(Sa1180 + c_i * (Vs30s / Vlin_i)**n_i)

    # Term f10 - soil depth model
    if region != 2: # Not Japan
        Z1ref = 1 / 1000.0 * np.exp(-7.67 / 4.0 * np.log((Vs30**4 + 610**4) / (1360**4 + 610**4)))
    else: # Japan
        Z1ref = 1 / 1000.0 * np.exp(-5.23 / 2.0 * np.log((Vs30**2 + 412**2) / (1360**2 + 412**2)))

    # Z10 scaling coefficient based on Vs30 (piecewise linear)
    if Vs30 <= 150:
        y1z = a43_i
        y2z = a43_i
        x1z = 50
        x2z = 150
    elif Vs30 <= 250:
        y1z = a43_i
        y2z = a44_i
        x1z = 150
        x2z = 250
    elif Vs30 <= 400:
        y1z = a44_i
        y2z = a45_i
        x1z = 250
        x2z = 400
    elif Vs30 <= 700:
        y1z = a45_i
        y2z = a46_i
        x1z = 400
        x2z = 700
    else: # Vs30 > 700
        y1z = a46_i
        y2z = a46_i
        x1z = 700
        x2z = 1000

    f10_scaling = y1z + (Vs30 - x1z) * (y2z - y1z) / (x2z - x1z)
    f10 = f10_scaling * np.log((Z10_calc + 0.01) / (Z1ref + 0.01))

    # term f11 - Aftershock scaling
    if after_shock == 0:
        f11 = 0.0
    elif CRjb <= 5:
        f11 = a14_i
    elif CRjb < 15:
        f11 = a14_i * (1 - (CRjb - 5) / 10.0)
    else:
        f11 = 0.0


    # Calculate lnSa (logarithm of spectral acceleration)
    lnSa = f1 + f6 + frv * f7 + fnm * f8 + HW * f4 + after_shock * f11 + f5 + f10 + Regional

    # Median Sa (PGA in this case)
    Sa = np.exp(lnSa)

    # Standard deviation
    if Vs30_code == 0: # Measured Vs30
        s1_std = s1_m_i
        s2_std = s2_m_i
    else: # Inferred Vs30
        s1_std = s1_i
        s2_std = s2_i

    # Within-event standard deviation (phi)
    if M < 4:
        phi_AL = s1_std
    elif M <= 6:
        phi_AL = s1_std + (s2_std - s1_std) / 2.0 * (M - 4.0)
    else:
        phi_AL = s2_std

    # Between-event standard deviation (tau)
    if M < 5:
        tau_AL = s3_i
    elif M <= 7:
        tau_AL = s3_i + (s4_i - s3_i) / 2.0 * (M - 5.0)
    else:
        tau_AL = s4_i

    tau_B = tau_AL

    # Japan-specific phi scaling
    if Fjp == 1:
        if Rrup < 30:
            phi_AL = s5_JP_i
        elif Rrup <= 80:
            phi_AL = s5_JP_i + (s6_JP_i - s5_JP_i) / 50.0 * (Rrup - 30.0)
        else:
            phi_AL = s6_JP_i

    phi_amp = 0.4
    phi_B = np.sqrt(phi_AL**2 - phi_amp**2)

    # dln term for standard deviation
    if Vs30 >= Vlin_i:
        dln = 0.0
    else:
         denominator = Sa1180 + c_i * (Vs30 / Vlin_i)**n_i
         # Handle potential division by zero or very small numbers if needed,
         # although for typical values and coefficients it should be fine.
         if denominator <= 1e-9: # Use a small tolerance
             dln = 0.0 # Or handle as an error/warning
         else:
            dln = -b_i * Sa1180 / (Sa1180 + c_i) + b_i * Sa1180 / denominator


    phi = np.sqrt(phi_B**2 * (1 + dln)**2 + phi_amp**2)
    tau = tau_B * (1 + dln)
    Sigma = np.sqrt(phi**2 + tau**2) # Total standard deviation
    lnSA = np.log(Sa)
    return lnSa, Sigma