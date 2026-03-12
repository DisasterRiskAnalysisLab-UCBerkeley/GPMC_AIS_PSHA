from psha.calc_psha_singlesource_epionly import PSHA_singlesource_epi
import numpy as np
import pandas as pd
from include_settings import FLT_EXAMPLE, GMi_list_all, generate_id_list
import os

os.makedirs("./out/", exist_ok=True)

method_epi = "PMC"
method_al = "PMC"

###############################################
#Nhazsmpl = 100_000
Nhazsmpl_mean = 20000
###############################################

method_epi = "PMC"
method_al = "PMC"

#for Nepismpl in Nepismpls:
df_all = pd.DataFrame()
#make this code to produce something like MC case

for i, GMi in enumerate(GMi_list_all):
    GMi_list = np.array([GMi])
    id = generate_id_list(GMi_list)[0]
    psha = PSHA_singlesource_epi(FLT_EXAMPLE, site = [0,0,0], GMi_list = GMi_list)
    df = psha.haz_epi(method_epi = method_epi, method = method_al, Nhazsmpl_mean = Nhazsmpl_mean, targets_haz='meanonly', show_marginal=False, Ngaussian=4,
                        show_fitting_process = False)
    df.to_csv("./out/" + "_".join([id, "out", method_epi, method_al, "meanonly", str(Nhazsmpl_mean),"txt"]))
        
