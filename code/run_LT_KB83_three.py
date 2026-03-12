from psha.calc_psha_singlesource import PSHA_singlesource
import numpy as np
import pandas as pd
from include_settings import EPI_WT_END_LT3_LIST, FLT_EXAMPLE_LT3_LIST, GMi_list_all, generate_id_list, weighted_cdf_to_fractiles, weighted_empirical_cdf


site1 = [0, 0, 0]
site2 = [-50, 0, 0]
site3 = [-100, 0, 0]
site4 = [-125, 0, 0]

###############################################
Nhazsmpl = 10_000

method_epi = "MC"
method_al = "PMC"

haz_list = []
cov_list = []

wt_list = EPI_WT_END_LT3_LIST
for j, model in enumerate(FLT_EXAMPLE_LT3_LIST):
        psha = PSHA_singlesource(model, site = site1, GMi_list = GMi_list_all)
        df_all = pd.DataFrame()

        haz, cov, Nsmpl, Niter = psha.haz_no_eps(Nhazsmpl = Nhazsmpl, method='PMC')

        haz_list.append(haz)
        cov_list.append(cov)

haz_list  = np.array(haz_list)
cov_list  = np.array(cov_list)



### Mean Hazard ###
mean_haz = np.sum(np.array(haz_list).T*np.array(wt_list), axis=1)

### Fractile Hazard ###
cdf_results = []
fractile_results= []
for i in range(haz_list.shape[1]):
    haz_col = haz_list[:, i]  # extract column i
    haz_cdf, cdfs = weighted_empirical_cdf(haz_col, wt_list)
    haz_fractile, fractiles = weighted_cdf_to_fractiles(haz_cdf, cdfs)
    cdf_results.append((haz_cdf, cdfs))
    fractile_results.append((haz_fractile, fractiles))



print(np.shape(GMi_list_all)) # 4 N_GM
print(np.shape(mean_haz)) # 4 N_GM
print(np.shape(fractile_results)) # 4 N_GM * [(haz & fractile) *100]

cov1 = 1
Nsmpl_aleatory1 = Nhazsmpl
Niter_aleatory1 = 1
Nsmpl_epistemic1 = len(wt_list)
Niter_epistemic1 = 1




columns = [
    "GMi", "estimate", "haz", "cov",
    "Nsmpl_aleatory", "Niter_aleatory",
    "Nsmpl_epistemic", "Niter_epistemic"
]

GMid_list = generate_id_list(GMi_list_all)
for i, GMi in enumerate(GMi_list_all):
    df = pd.DataFrame(columns=columns)
    fname = "./out/" + "_".join([GMid_list[i], "out", "LT", "PMC", "KB83","txt" ])
    
    mean1 = mean_haz[i]
    
    haz_dflist = np.array(fractile_results)[i,0,:]
    fractile_dflist = np.array(fractile_results)[i,1,:]

    formatted_fractile_dflist = [f"{int(x * 100):.0f}th" for x in fractile_dflist]
    
    df.loc[len(df)] = [GMi, "mean", mean1, cov1, Nsmpl_aleatory1, Niter_aleatory1, Nsmpl_epistemic1, Niter_epistemic1]
    
    GMi_dflist = np.full_like(haz_dflist, GMi)
    
    cov_dflist = np.full_like(haz_dflist, Nsmpl_aleatory1)
    Nsmpl_aleatory_dflist = np.full_like(haz_dflist, Nsmpl_aleatory1)
    Niter_aleatory_dflist = np.full_like(haz_dflist, Niter_aleatory1)
    Nsmpl_epistemic_dflist = np.full_like(haz_dflist, Nsmpl_epistemic1)
    Niter_epistemic_dflist = np.full_like(haz_dflist, Niter_epistemic1)

    arr_fractile = pd.DataFrame(np.c_[GMi_dflist, formatted_fractile_dflist, haz_dflist, cov_dflist, Nsmpl_aleatory_dflist, Niter_aleatory_dflist, Nsmpl_epistemic_dflist, Niter_epistemic_dflist]
                                , columns=df.columns)
    df = pd.concat([df, arr_fractile], ignore_index=True)
    
    df.to_csv(fname)
    #in array "fractile_result", two size 100 arrays are stacked N_GM times






import matplotlib.pyplot as plt
for i, (haz1, fractile) in enumerate(fractile_results):
    fig, ax = plt.subplots()
    ax.step(haz1, fractile, where='post', label=f'Column {i}')
    ax.set_xscale("log")
    ax.set_xlabel('Hazard Value')
    ax.set_ylabel('fractile')
    ax.legend()
plt.show()





