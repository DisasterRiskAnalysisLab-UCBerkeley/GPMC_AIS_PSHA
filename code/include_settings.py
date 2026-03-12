import numpy as np
#from psha.model_magitude import MagProb, PolygonSourceModel, GroundMotionModel, PSHAepi, PSHA_singlesource_epi
from psha.model_magnitude import MagProb
from psha.model_sourcelocation import PolygonSourceModel
from psha.model_gmm import GroundMotionModel
from psha.model_epi import PSHAepi



def logictree_approximation(model, method='3_KB83'):
    """
    methods: '3_KB83', '3_Pea24', '5_MR83', '7_MR83'
    """
    match method:
        case '3_KB83':
            ps = [0.05, 0.5, 0.95]
            ws = [0.185, 0.630, 0.185]
        case '3_Pea24':
            ps = [0.16, 0.50, 0.84]
            ws = [0.185, 0.630, 0.185]
        case '5_MR83':
            ps = [0.0349, 0.2117, 0.5000, 0.7883, 0.9651]
            ws = [0.1011, 0.2443, 0.3092, 0.2443, 0.1011]
        case '7_MR83':
            ps = [0.0191, 0.1155, 0.2853, 0.5000, 0.7147, 0.8845, 0.9809]
            ws = [0.0549, 0.1359, 0.1981, 0.2222, 0.1981, 0.1359, 0.0549]
        case _:
            raise ValueError("Possible method list {'3_KB83', '3_Pea24', '5_MR83', '7_MR83'}")
    
    vals = []
    for p in ps:
        val = model.ppf(p)
        vals.append(val)
    return vals, ws



def weighted_empirical_cdf(haz, weights):
    """
    Compute the weighted empirical CDF for a 1D array of hazard values.

    Parameters:
    - haz_values: 1D numpy array of hazard values given ground motion intensity
    - weights: 1D numpy array of weights (same length as haz_values)

    Returns:
    - sorted_haz: hazard values sorted in ascending order
    - cdf: cumulative distribution values (normalized to [0, 1])
    """
    if len(haz) != len(weights):
        raise ValueError("Length of haz_values and weights must be equal")

    # Sort by hazard values
    sorted_indices = np.argsort(haz)
    sorted_haz = haz[sorted_indices]
    sorted_weights = weights[sorted_indices]

    # Compute cumulative weights and normalize
    cum_weights = np.cumsum(sorted_weights)
    cdf = cum_weights / cum_weights[-1]

    return sorted_haz, cdf

def weighted_cdf_to_fractiles(sorted_haz, cdf_vals, percentiles=np.arange(0, 101)):
    """
    Interpolates hazard values at given percentiles from a weighted empirical CDF.

    Parameters:
    - sorted_haz: sorted hazard values (from weighted_empirical_cdf)
    - cdf_vals: corresponding CDF values
    - percentiles: array-like, percentiles to compute (default: 1 to 100)

    Returns:
    - fractile_values: hazard values corresponding to input percentiles
    """
    percentiles = np.array(percentiles) / 100.0  # scale to [0, 1]
    fractile_values = []

    for p in percentiles:
        idx = np.searchsorted(cdf_vals, p, side='left')
        idx = min(idx, len(sorted_haz) - 1)  # Ensure index stays within bounds
        fractile_values.append(sorted_haz[idx])
    return fractile_values, percentiles



def generate_id_list(GMi_list):
    id_list = []
    for gmi in GMi_list:
        # Replace decimal point with underscore, and append "g"
        id_str = f"{str(gmi).replace('.', '_')}g"
        id_list.append(id_str)
    return id_list


############ ID list ################
GMi_list_all = np.array([0.13, 0.32, 0.64, 1.1])
id_list_all = generate_id_list(GMi_list_all)



### Define Source and Ground Motion Models ###
'''
(-10,50)
||
||                      
|| <--10 km---> Site (0,0)
||
||
(-10,-50)
L = 100 km
'''

flt_pts = np.array([[-10.001,50],[-9.999,50],[-9.999,-50],[-10.001,-50]] )
dp_range = [0, 20]
FLT_EXAMPLE = {
    1: {"name": "src1",
        "rate" : 0.01,
        "m": MagProb(model='exp', mmin=5.0, mmax=6.5, b=0.9),
        "loc": PolygonSourceModel(coordinate=flt_pts, depthrange=dp_range),
        "gmm": GroundMotionModel(model='ask2014', sample_eps=False),
        "integ_range": np.array([[5, 8], [-10.001, -9.999], [-50, 50], dp_range]),

        "epi": {
            "add_lnmed": PSHAepi(dist_type='normal', loc=0., scale=0.1),
            "add_lnsigma": PSHAepi(dist_type='truncnorm', loc=0., scale=0.05, low=-0.15, high=0.15),
            "mmax": PSHAepi(dist_type='truncnorm', loc=7.0, scale=0.3, low=6.1, high=7.9),
            "b": PSHAepi(dist_type='truncnorm', loc=1.0, scale=0.1, low=0.7, high=1.3),
        },
        "integ_range_epi": np.array([[-0.5, 0.5], [-0.15, 0.15], [6.1, 7.9], [0.7, 1.3]])
        },
}





################ LOGIC TREE LT3 ######################
import itertools
Dmu_list, Dmu_w = logictree_approximation(FLT_EXAMPLE[1]["epi"]["add_lnmed"], method='3_KB83')
Dsigma_list, Dsigma_w = logictree_approximation(FLT_EXAMPLE[1]["epi"]["add_lnsigma"], method='3_KB83')
mmax_list, mmax_w = logictree_approximation(FLT_EXAMPLE[1]["epi"]["mmax"], method='3_KB83')
b_list, b_w = logictree_approximation(FLT_EXAMPLE[1]["epi"]["b"], method='3_KB83')


epi_var_list = np.array(list(itertools.product(Dmu_list, Dsigma_list, mmax_list, b_list)))
epi_wt_list = np.array(list(itertools.product(Dmu_w, Dsigma_w, mmax_w, b_w)))


EPI_WT_END_LT3_LIST = np.prod(epi_wt_list, axis=1)

#logictree_approximation(model, method='3_KB83')
FLT_EXAMPLE_LT3_LIST  = []
for i, Xepi in enumerate(epi_var_list):
    dmu, dsigma, mmax, b = Xepi.T
    #print(dmu, dsigma, mmax, b, EPI_WT_END_LIST[i])
    FLT_EXAMPLE_LT3= {
        1: {"name": "src1",
            "rate" : 0.01,
            "m": MagProb(model='exp', mmin=5.0, mmax=mmax, b=b),
            "loc": PolygonSourceModel(coordinate=flt_pts, depthrange=dp_range),
            "gmm": GroundMotionModel(model='ask2014', sample_eps=False, add_lnmed=dmu, add_lnsigma=dsigma),
            "integ_range": np.array([[5, 8], [-10.001, -9.999], [-50, 50], dp_range]),
            },
    }

    FLT_EXAMPLE_LT3_LIST.append(FLT_EXAMPLE_LT3)



################ LOGIC TREE LT5######################
import itertools
Dmu_list, Dmu_w = logictree_approximation(FLT_EXAMPLE[1]["epi"]["add_lnmed"], method='5_MR83')
Dsigma_list, Dsigma_w = logictree_approximation(FLT_EXAMPLE[1]["epi"]["add_lnsigma"], method='5_MR83')
mmax_list, mmax_w = logictree_approximation(FLT_EXAMPLE[1]["epi"]["mmax"], method='5_MR83')
b_list, b_w = logictree_approximation(FLT_EXAMPLE[1]["epi"]["b"], method='5_MR83')


epi_var_list = np.array(list(itertools.product(Dmu_list, Dsigma_list, mmax_list, b_list)))
epi_wt_list = np.array(list(itertools.product(Dmu_w, Dsigma_w, mmax_w, b_w)))


EPI_WT_END_LT5_LIST = np.prod(epi_wt_list, axis=1)

#logictree_approximation(model, method='3_KB83')
FLT_EXAMPLE_LT5_LIST  = []
for i, Xepi in enumerate(epi_var_list):
    dmu, dsigma, mmax, b = Xepi.T
    #print(dmu, dsigma, mmax, b, EPI_WT_END_LIST[i])
    FLT_EXAMPLE_LT5= {
        1: {"name": "src1",
            "rate" : 0.01,
            "m": MagProb(model='exp', mmin=5.0, mmax=mmax, b=b),
            "loc": PolygonSourceModel(coordinate=flt_pts, depthrange=dp_range),
            "gmm": GroundMotionModel(model='ask2014', sample_eps=False, add_lnmed=dmu, add_lnsigma=dsigma),
            "integ_range": np.array([[5, 8], [-10.001, -9.999], [-50, 50], dp_range]),
            },
    }

    FLT_EXAMPLE_LT5_LIST.append(FLT_EXAMPLE_LT5)