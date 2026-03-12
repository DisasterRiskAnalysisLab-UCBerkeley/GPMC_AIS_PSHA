from ais_psha.SHpsha import  PSHA_singlesource_epi
import numpy as np
import pandas as pd
from include_settings import FLT_EXAMPLE, GMi_list_all, generate_id_list


site1 = [0, 0, 0]
site2 = [-50, 0, 0]
site3 = [-100, 0, 0]
site4 = [-125, 0, 0]

###############################################
Nhazsmpl = 10_000
Nepismpl = 100
############# Try the integ ####################

method_epi = "MC"
method_al = "PMC"


for i, GMi in enumerate(GMi_list_all):
    GMi_list = np.array([GMi])
    id_GM = generate_id_list(GMi_list)[0]

    psha = PSHA_singlesource_epi(FLT_EXAMPLE, site = site1, GMi_list = GMi_list)
    df_all = pd.DataFrame()
    
    df = psha.haz_epi(Nepismpl = Nepismpl, method_epi = method_epi,
                        method=method_al, Nhazsmpl = Nhazsmpl, targets_haz=None)
    df_all = pd.concat([df_all, df])
    df.to_csv("./out/" + "_".join([id, "out", method_epi, method_al, "meanonly", str(Nhazsmpl*Nepismpl),"txt"]))
