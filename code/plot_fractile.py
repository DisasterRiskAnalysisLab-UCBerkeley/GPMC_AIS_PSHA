import numpy as np
import pandas as pd
import re
import matplotlib.pyplot as plt
from include_settings import *

plt.rcParams['font.size'] = 12
plt.rcParams['font.family'] = "Times New Roman"
plt.rcParams['mathtext.fontset'] = 'stix'  # Closest to Times New Roman
plt.rcParams['font.family'] = 'Times New Roman'

def extract_percentile(df):
    # ,GMi,estimate,haz,cov,Nsmpl_aleatory,Niter_aleatory,Nsmpl_epistemic,Niter_epistemic
    haz = df["haz"].to_numpy()
    est = df["estimate"].to_numpy()
    cov = df["cov"].to_numpy()
    Nal = df["Nsmpl_aleatory"].to_numpy()
    
    Nepi = df["Nsmpl_epistemic"].to_numpy()
    

    arg_perc = np.char.endswith(est.astype(str), "th")

    perc = est[arg_perc]
    perc = np.char.rstrip(perc.astype(str), "th").astype(float)
    
    haz = haz[arg_perc].astype(float)
    cov = cov[arg_perc].astype(float)
    Nal = Nal[arg_perc].astype(float)
    Nepi = Nepi[arg_perc].astype(float)
    


    arg_sort = np.argsort(perc)                
    haz = np.array(haz[arg_sort])
    perc = np.array(perc[arg_sort])
    cov = np.array(cov[arg_sort])
    Nal = np.array(Nal[arg_sort])
    #Nal_Niter = np.array(Nal_Niter[arg_sort])
    Nepi = np.array(Nepi[arg_sort])
    #Nepi_Niter = np.array(Nepi_Niter[arg_sort])

    

    return  haz, perc, cov, Nal,  Nepi


GMi_list = [0.13, 0.32, 0.64, 1.1]
for GMi in GMi_list:

    id_GM = generate_id_list([GMi])[0]
    dirnm="./out/"

    f_gpmcais = dirnm + id_GM + "_out_PMC_PMC_meanonly_20000_txt"
    f_mc = dirnm + id_GM + "_out_MC_PMC_1000000_txt"
    f_lt3 = dirnm + id_GM + "_out_LT_PMC_KB83_txt"
    f_lt5 = dirnm + id_GM + "_out_LT_PMC_MR83_txt"

    fig, axi = plt.subplots(figsize=(8,6)) ### sunplots depending on the number of samples





    #### PMC ###
    df = pd.read_csv(f_gpmcais)
    df_GMi = df[df["GMi"] == GMi]
    haz, perc, cov, Nal, Nepi = extract_percentile(df_GMi)
    Ntot = Nal*Nepi
    axi.plot(haz[1:-1], perc[1:-1], color="#3d5dcc", lw=3, linestyle='--', label='G-PMC AIS')

    ### LT3, KB83 ###
    df = pd.read_csv(f_lt3)
    df_GMi = df[df["GMi"] == GMi]
    haz, perc, cov, Nal, Nepi = extract_percentile(df_GMi)
    Ntot = Nal*Nepi
    axi.plot(haz[1:-1], perc[1:-1], color="#CA85FA", lw=2.5, linestyle="-", label="three-point")


    # ### LT5, MR83 ###
    # df = pd.read_csv(f_lt5)
    # df_GMi = df[df["GMi"] == GMi]
    # haz, perc, cov, Nal, Nepi = extract_percentile(df_GMi)
    # Ntot = Nal*Nepi
    # axi.plot(haz[1:-1], perc[1:-1], color="#9F20FA", lw=2.5, linestyle="-", label="five-point")


    ### MC ###
    df = pd.read_csv(f_mc)
    df_GMi = df[df["GMi"] == GMi]
    haz, perc, cov, Nal, Nepi = extract_percentile(df_GMi)
    Ntot = Nal*Nepi
    axi.plot(haz[1:-1], perc[1:-1], color="#6e2a2a", lw=3.5, label="MC")



    axi.set_xlim(np.min(haz[1:-1]), np.max(haz[1:-1]))
    axi.set_ylim(0, 100)
    axi.legend()
    axi.set_title(f"GMI = {GMi}g")
    axi.set_xlabel("probability of exceedance (/yr)")
    axi.set_ylabel("percentile (%)")

    fig.tight_layout()

    import os
    os.makedirs("./figs/", exist_ok=True)
    fig.savefig(f"./figs/comparison_GMI_{GMi}_.png")

plt.show()