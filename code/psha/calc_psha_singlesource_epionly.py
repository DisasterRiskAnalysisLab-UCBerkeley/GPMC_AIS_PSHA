import copy
import joblib
import pandas as pd
from scipy.stats import percentileofscore, multivariate_normal

from psha.model_gmm import *
from psha.model_sourcelocation import *
from psha.pce import *
from psha.calc_psha_singlesource import *


from pmc_ais.pmc_gaussian_mixture_v1_0 import Run_pmc_normal_integ3, Run_pmc_figure
from vegas_ais.vegas_v2_8_1 import Run_vegas_integ
#from ais_psha.SHpmc import 



class PSHA_singlesource_epi:
    def __init__(self, sources, site = [0,0,0], GMi_list=[0.001, 0.01, 0.1, 1]):
        self.site=site
        self.sources = sources
        self.Nsources = len(self.sources)
        self.rate_tot = self.sources[1]["rate"]

        self.epi_list = ["add_lnmed", "add_lnsigma", "mmax", "b", "rate"]
        self.epi_dic = self.sources[1]["epi"]
        self.epi_dic_valid = {key: value for key, value in self.epi_dic.items() if key is not None and value is not None}
        
        #self.Ndim_epi = len([key for key, value in self.epi_dic_valid.items()])
        self.sources_aleatory = copy.deepcopy(sources)

        self.epi_valid_key = list(self.epi_dic_valid.keys())


        self.GMi_list = GMi_list
        self.N_GMi = len(self.GMi_list)        
        self.sample_eps = self.sources[1]["gmm"].sample_eps

        self.integ_range = sources[1]["integ_range"]
        self.integ_range_epi = sources[1]["integ_range_epi"]
        if self.integ_range_epi is None:
            self.integ_range_whole = self.integ_range
        else:
            self.integ_range_whole = np.vstack((self.integ_range, self.integ_range_epi))

        self.Ndim_al = len(self.integ_range)
        self.Ndim_epi = len(self.integ_range_epi)

        self.sources_aleatory_mode = copy.deepcopy(sources)

    ################################################################################
    ############################## SAMPLING ########################################
    ################################################################################
    def sample_epi(self, size=100):
        Nepismpl = size
        smpl = np.empty((Nepismpl, self.Ndim_epi))
        for i, (key, probmodel) in enumerate(self.epi_dic_valid.items()):
            smpl_key = probmodel.sample(size=Nepismpl)
            smpl[:,i] = smpl_key
        return smpl
    
    def sample_whole(self, size=100):
        Ndim_al = len(self.integ_range)
        Ndim_epi = len(self.integ_range_epi)
        
        X_epi = self.sample_epi(size=size)
        X_al = np.zeros((size, Ndim_al))


        for i, x_epi in enumerate(X_epi):
            sources_al = mod_source_al(self.sources_aleatory_mode, self.epi_valid_key, x_epi)
            psha_al = PSHA_singlesource(sources_al, site=self.site, GMi_list=self.GMi_list)
            X_al[i,:] = psha_al.sample(size=1)
        
        X = np.c_[X_al, X_epi]

        return X
    ################################################################################
    ################################################################################


    ################################################################################
    ############################## PDF CALCULATION #################################
    ################################################################################
    def pdf_epi(self, x):
        fx = np.ones(len(x))
        for i, (key, probmodel) in enumerate(self.epi_dic_valid.items()):
            fx_key = probmodel.pdf(x[:,i])

            fx*=fx_key
        return fx
    
    def pdf_whole(self, x):
        Nal = len(self.integ_range)
        Nepi = len(self.integ_range_epi)
        
        X_al = x[:, :Nal]
        X_epi = x[:, Nal:]
        fX_epi = self.pdf_epi(X_epi)
        
        fX_al = np.zeros_like(fX_epi)
        for i, x_epi in enumerate(X_epi):
            
            sources_al = mod_source_al(self.sources_aleatory, self.epi_valid_key, x_epi)
            psha_al = PSHA_singlesource(sources_al, site=self.site, GMi_list=self.GMi_list)
            fX_al[i] = psha_al.pdf(X_al[i,:])
        
        fX = fX_epi*fX_al

        return fX
    ################################################################################
    ################################################################################
    

    ################################################################################
    ############################## HAZARD MEAN CALCULATION #########################
    ################################################################################
    def haz_wholemean(self, method = "PMC", size=100, Ngaussian=1, Niter=10, show_marginal=False, output_qx=False,
                      KSD_thre=0.02, show_fitting_process=False):
        Nhazsmpl_mean = size

        df = pd.DataFrame()
        row_df=0
        match method:
            case 'PMC':
                for j, GMi in enumerate(self.GMi_list):
                    ## First step: Measure mean using whole AIS# 
                    out = Run_pmc_normal_integ3(self.integrand_wholemean, integ_range=self.integ_range_whole, Nsmpl=Nhazsmpl_mean, Niter=Niter, GMi=GMi, show_integ=True, show_intermed_result=show_fitting_process,
                                                KSD_thre=KSD_thre, Ngaussian=Ngaussian)
                    #print(np.c_[out.sample_list, out.q_star_list])

                    q_star_flattened = out.q_star_list.flatten()
                    sample_flattened = out.sample_list.reshape(-1, out.sample_list.shape[-1])
                    joblib.dump(out.gmModel, "out_pmcPSHA_gmModel.pkl")

                    sample_qstar_combined = np.c_[sample_flattened, q_star_flattened]
                    ncols = sample_qstar_combined.shape[1]
                    cols = [f"var{i+1}" for i in range(ncols-1)] + ["q_star"]
                    df = pd.DataFrame(sample_qstar_combined, columns=cols)

                    df.to_csv("out_pmcPSHA_samples.csv", index=False)

                    #for i in range(out.sample_list.shape[2]):
                    #    print(out.sample_list[:,:,i])
                    #for i in range(out.q_star_list.shape[1]):
                    #    print(out.q_star_list[:,i])
                    
                    #print(np.shape(out.sample_list))
                    #print(np.shape(out.q_star_list))
                    #print(out.gmModel)
                    ### For Mean ###
                    haz_mean = out.integ
                    cov_mean = out.COV
                    Niter_mean = out.Niter

                    ### For Fractiile ###
                    samplesize= 10000
                    means_epi = out.gmModel.means_[:,self.Ndim_al:]
                    cov_epi = out.gmModel.covariances_[:, self.Ndim_al:, self.Ndim_al:]
                    wt_epi = out.gmModel.weights_
                    means_epi = means_epi.squeeze()
                    cov_epi = cov_epi.squeeze()

                    X_fractile = self.sample_epi(size=samplesize)
                    
                    #gaussian_model = multivariate_normal(mean=means_epi, cov=cov_epi)
                    #qX = gaussian_model.pdf(X_fractile)
                    qX = 0
                    for i in range(len(wt_epi)):
                        # We pull one 4-element mean and one 4x4 covariance at a time
                        component_pdf = multivariate_normal.pdf(X_fractile, mean=means_epi[i], cov=cov_epi[i])
                        qX += wt_epi[i] * component_pdf

                    fX = self.pdf_epi(X_fractile)

                    indiv_haz = out.integ * qX / fX
                    sort_indiv_haz = np.sort(indiv_haz)

                    ##### Hazard Sensitivity #####

                    ## For total variance ##
                    totalVAR = np.var(indiv_haz)
                    
                    ### total variance uniform sampling case, which is not the case.
                    # dim = self.integ_range_epi.shape[0]
                    # lower = self.integ_range_epi[:, 0]
                    # upper = self.integ_range_epi[:, 1]

                    # base = np.random.rand(samplesize, dim)
                    # X_totalVAR = lower + (upper - lower) * base
                    # qX = gaussian_model.pdf(X_totalVAR)
                    # fX = self.pdf_epi(X_totalVAR)
                    # indiv_haz_totalVAR = out.integ * qX / fX
                    # totalVAR = np.var(indiv_haz_totalVAR)

                    

                    ## For first order variance ##
                    if Ngaussian ==1:
                        means_epi = np.atleast_1d(means_epi)
                        cov_epi = np.atleast_2d(cov_epi)
                        
                        fX_models = list(self.sources[1]["epi"])
                        Si_list = []
                        for i in range(len(means_epi)):
                            # Construct marginalized qX model
                            idx = [i]
                            mean_marg = means_epi[idx]
                            cov_marg = cov_epi[np.ix_(idx, idx)]
                            marginal_qmodel = multivariate_normal(mean=mean_marg, cov=cov_marg)
                            
                            # Construct marginlaized fX model
                            marginal_fmodel = self.sources[1]["epi"][fX_models[i]]
                            
                            # sampling_range = self.integ_range_epi[i] ### uniform sampling case
                            # X_margin = np.random.uniform(low=sampling_range[0], high=sampling_range[1], size=samplesize) ### uniform sampling case
                            
                            # Sample from f Model
                            X_margin = marginal_fmodel.sample(size=samplesize)

                            # Calculation
                            qX_margin = marginal_qmodel.pdf(X_margin)                        
                            fX_margin = marginal_fmodel.pdf(X_margin)
                            
                            indiv_haz_i = out.integ*qX_margin/fX_margin
                            VAR_i = np.var(indiv_haz_i)
                            Si = VAR_i / totalVAR
                            Si_list.append(Si)
                            #print(i, "Si:", VAR_i / totalVAR)
                        #print(Si_list)
                        Si_list.append(1-np.sum(np.array(Si_list)))
                        Si_list = np.array(Si_list)
                        
                        ##########################################

                        #### Sobol Indices ####
                        from .misc import generalized_sobol_first_order
                        d = X_fractile.shape[1]
                        Si_benchmark = np.array([generalized_sobol_first_order(X_fractile, indiv_haz, i, n_bins=500) for i in range(d)])
                        Si_benchmark = np.append( Si_benchmark, 1-np.sum(Si_benchmark) )

                        ### Write the output ###
                        np.savetxt("result_proposal_mean_epi.temp", np.atleast_1d(means_epi))
                        np.savetxt("result_proposal_cov_epi.temp", np.atleast_2d(cov_epi))
                        np.savetxt("result_sobol_est.temp", Si_list)
                        np.savetxt("result_sobol_bench.temp", Si_benchmark)


                    # problem = {
                    #     'num_vars': len(self.sources[1]["integ_range_epi"]),
                    #     'names': list(self.sources[1]["epi"].keys()),
                    #     'bounds': self.integ_range_epi
                    # }

                    # # Generate Saltelli samples
                    # Sobol_samples = np.array(saltelli.sample(problem, N=4096, calc_second_order=False))
                    
                    # Y = gaussian_model.pdf(Sobol_samples) / self.pdf_epi(Sobol_samples)
                    # Si = sobol.analyze(problem, Y, calc_second_order=False)
                    # print(Si)
                    ##########################################
                
                    if output_qx == True:
                        np.savetxt("test.txt", np.c_[X_fractile, qX, fX, qX/fX, indiv_haz])
                        #samples, assignements = out.gmModel.sample(100000)
                        print(out.gmModel.means_, out.gmModel.covariances_)

                        #out.gmModel
                        #np.savetxt("test2.txt", np.c_[])
                    if show_marginal == True:
                        #Run_pmc_figure(out, self.integ_range_whole)
                        self.draw_change_sampling_function(out)

                    result_mean = [GMi, 'mean', haz_mean, cov_mean, Nhazsmpl_mean, Niter_mean, 1, 1]
                    df.loc[row_df, ['GMi', 'estimate', 'haz', 'cov', 'Nsmpl_aleatory', 'Niter_aleatory',  'Nsmpl_epistemic', 'Niter_epistemic']] = result_mean
                    row_df+=1
                    #print(result_mean)

                    for j, targ in enumerate(range(0, 101, 1)):
                        haz_perc = np.percentile(indiv_haz, targ)
                        #bootstrap_estimates = np.percentile(bootstrap_samples, targ, axis=1)
                        
                        #cov_perc = np.std(bootstrap_estimates) / haz_perc

                        result_perc = [GMi, str(targ)+"th", haz_perc, 0, Nhazsmpl_mean, 1, 1, 1]
                        #print(result_perc)
                        df.loc[row_df, ['GMi', 'estimate', 'haz', 'cov', 'Nsmpl_aleatory', 'Niter_aleatory',  'Nsmpl_epistemic', 'Niter_epistemic']] = result_perc
                        row_df+=1

            case 'vegas':
                for j, GMi in enumerate(self.GMi_list):
                    ## First step: Measure mean using whole AIS# 

                    out = Run_pmc_normal_integ3(self.integrand_wholemean, integ_range=self.integ_range_whole, Nsmpl=Nhazsmpl_mean, Niter=Niter, GMi=GMi, show_integ=True, show_intermed_result=show_fitting_process)
                    if show_marginal == True:
                        Run_pmc_figure(out, self.integ_range_whole)
                        plt.show()
                    haz_mean = out.integ
                    cov_mean = out.COV
                    Niter_mean = out.Niter

                    result_mean = [GMi, 'mean', haz_mean, cov_mean, Nhazsmpl_mean, Niter_mean, 1, 1]
                    df.loc[row_df, ['GMi', 'estimate', 'haz', 'cov', 'Nsmpl_aleatory', 'Niter_aleatory',  'Nsmpl_epistemic', 'Niter_epistemic']] = result_mean
                    row_df+=1

        return df
    
    def integrand_wholemean(self, x, GMi = 0.1):
        X_al = x[:,:self.Ndim_al]
        X_epi = x[:,self.Ndim_al:]
        
        fX = self.pdf_whole(x)
        
        lnmed, lnsigma = np.zeros(len(x)), np.zeros(len(x))
        #sources_al_list = list()
        for i, x_epi in enumerate(X_epi):
            sources_al = mod_source_al(self.sources_aleatory_mode, self.epi_valid_key, x_epi)
            psha_al = PSHA_singlesource(sources_al, site=self.site, GMi_list=self.GMi_list)
            lnmed[i], lnsigma[i] = psha_al.simulate_gm_no_eps(X_al[i,:])
        
        z = (np.log(GMi) - lnmed) / lnsigma
        P = 1 - norm.cdf(z)

        return P * fX * self.rate_tot
    ################################################################################
    ################################################################################    


    ################################################################################
    ############################## HAZARD FRACTILE CALCULATION #####################
    ################################################################################
    def haz_epi(self, method_epi = "MC", Nepismpl=100,
                # method_epi = "PMC", Nhazsmpl_mean = 10000, Niter=Niter
                Nhazsmpl = 1000, method="MC",
                Nhazsmpl_mean = 10000, Ngaussian=1, Niter_epi=10, targets_haz = None, show_marginal=False, output_qx = False,
                Niter=5, KSD_thre=0.02,
                show_fitting_process=False):
        
        haz_multiplier = 1.2
        min_fractile = 0.01
        max_fractile = 0.99

        
        if method_epi == 'MC':
            df = pd.DataFrame()
            haz_list_full = []
            cov_list_full = []
            Nsmpl_al_list_full = []
            Niter_al_list_full = []
            
            x = self.sample_epi(size=Nepismpl)
            
            for i, x_epi in enumerate(x):
                print(i,"th run")
                #print(x_epi)
                sources_al = mod_source_al(self.sources_aleatory_mode, self.epi_valid_key, x_epi)
                
                psha_al = PSHA_singlesource(sources_al, site = self.site, GMi_list = self.GMi_list)
                haz, cov, Nsmpl_al, Niter_al = psha_al.haz_no_eps(Nhazsmpl=Nhazsmpl, method=method)
                #print("Done",x_epi)
                haz_list_full.append(haz)
                cov_list_full.append(cov)
                Nsmpl_al_list_full.append(Nsmpl_al)
                Niter_al_list_full.append(Niter_al)

            haz_list_full, cov_list_full, Nsmpl_al_list_full, Niter_al_list_full = np.array(haz_list_full), np.array(cov_list_full), np.array(Nsmpl_al_list_full), np.array(Niter_al_list_full)
            
            row_df = 0
            for i, GMi in enumerate(self.GMi_list):
                haz_list_GMi = haz_list_full[:,i]

                bootstrap_samples = np.random.choice(haz_list_GMi, size=(100, Nepismpl), replace=True)

                ### Save mean ###
                haz_mean = np.mean(haz_list_GMi)
                bootstrap_estimates = np.mean(bootstrap_samples, axis=1)
                cov_mean = np.std(bootstrap_estimates) / haz_mean

                result_mean = [GMi, 'mean', haz_mean, cov_mean, Nhazsmpl, 1, Nepismpl, 1]
                df.loc[row_df, ['GMi', 'estimate', 'haz', 'cov', 'Nsmpl_aleatory', 'Niter_aleatory',  'Nsmpl_epistemic', 'Niter_epistemic']] = result_mean
                row_df+=1
    
                ### Save percentile ###
                if targets_haz is None:
                    for j, targ in enumerate(range(0, 101, 1)):
                        haz_perc = np.percentile(haz_list_GMi, targ)
                        bootstrap_estimates = np.percentile(bootstrap_samples, targ, axis=1)
                        
                        cov_perc = np.std(bootstrap_estimates) / haz_perc

                        result_perc = [GMi, str(targ)+"th", haz_perc, cov_perc, Nhazsmpl, 1, Nepismpl, 1]
                        df.loc[row_df, ['GMi', 'estimate', 'haz', 'cov', 'Nsmpl_aleatory', 'Niter_aleatory',  'Nsmpl_epistemic', 'Niter_epistemic']] = result_perc
                        row_df+=1
                elif isinstance(targets_haz, (list, np.ndarray)):
                    for targ in targets_haz:
                        bootstrap_estimates = np.array( [ percentileofscore(bootstrap_samples[:, i], targ, kind='rank') for i in range(bootstrap_samples.shape[1]) ] )
                        perc_mean = np.mean(bootstrap_estimates)
                        perc_std = np.std(bootstrap_estimates)
                        #cov_perc = np.std(bootstrap_estimates) / perc_mean

                        result_perc = [GMi, str(int(perc_mean))+"th", targ, perc_std, Nhazsmpl, 1, Nepismpl, 1]
                        df.loc[row_df, ['GMi', 'estimate', 'haz', 'cov', 'Nsmpl_aleatory', 'Niter_aleatory',  'Nsmpl_epistemic', 'Niter_epistemic']] = result_perc
                        row_df+=1

            return df 
        
        
        elif method_epi == 'PMC':
            df = pd.DataFrame(columns=['GMi', 'estimate', 'haz', 'cov', 'Nsmpl_aleatory', 'Niter_aleatory',  'Nsmpl_epistemic', 'Niter_epistemic'])
            df_meanonly = pd.DataFrame(columns=['GMi', 'estimate', 'haz', 'cov', 'Nsmpl_aleatory', 'Niter_aleatory',  'Nsmpl_epistemic', 'Niter_epistemic'])
            row_df=0
            for j, GMi in enumerate(self.GMi_list):
                df_mean = self.haz_wholemean(method=method_epi, size=Nhazsmpl_mean, Niter=Niter, KSD_thre=KSD_thre,
                                             Ngaussian=Ngaussian,
                                             show_marginal=show_marginal,
                                             show_fitting_process=show_fitting_process)
                
                if targets_haz == 'meanonly':
                    #df = pd.DataFrame(columns=df_mean.columns)
                    df = pd.concat([df, df_mean], ignore_index=True)
                    continue

                elif isinstance(targets_haz, (list, np.ndarray)):
                    haz_mean = df_mean.at[0,'haz']
                    df.loc[row_df] = df_mean.loc[0]
                    row_df+=1

                    for targ in targets_haz:
                        out_perc=Run_pmc_normal_integ3(self.integrand_epi, integ_range = self.integ_range_epi, Nsmpl=Nepismpl, Niter=Niter_epi, show_integ=False
                                            ,GMi = GMi, method = method, Nhazsmpl = Nhazsmpl, target_haz_for_percentile=targ, show_intermed_result=show_fitting_process)
                        haz_perc = out_perc.integ
                        cov_perc = out_perc.COV

                        #['integ', 'COV', 'integ_list', 'COV_list', 'gmModel'
                                  #   , 'sample_list', 'q_star_list', 'sample_final', 'q_star_final'
                                  #   , 'Niter'])

                        result_perc = [GMi, str(int(haz_perc*100))+"th", targ, cov_perc, Nhazsmpl, "ge1", Nepismpl, Niter_epi]
                        df.loc[row_df, ['GMi', 'estimate', 'haz', 'cov', 'Nsmpl_aleatory', 'Niter_aleatory',  'Nsmpl_epistemic', 'Niter_epistemic']] = result_perc
                        row_df+=1
                        


                elif targets_haz is None:
                    haz_mean = df_mean.at[0,'haz']
                    df.loc[row_df] = df_mean.loc[0]
                    row_df+=1
                    ## Second Step: Measure percentile for haz_mean and around the haz_mean
                    
                    #### a) Find the percentile of mean hazard ####
                    out_mean=Run_pmc_normal_integ3(self.integrand_epi, integ_range = self.integ_range_epi, Nsmpl=Nepismpl, Niter=Niter_epi, show_integ=False
                                                ,GMi = GMi, method = method, Nhazsmpl = Nhazsmpl, target_haz_for_percentile=haz_mean, show_intermed_result=show_fitting_process)
                    perc_mean = out_mean.integ
                    cov_perc = out_mean.COV

                    result_perc = [GMi, str(int(perc_mean*100))+"th", haz_mean, cov_perc, Nhazsmpl, "ge1", Nepismpl, Niter_epi]
                    df.loc[row_df, ['GMi', 'estimate', 'haz', 'cov', 'Nsmpl_aleatory', 'Niter_aleatory',  'Nsmpl_epistemic', 'Niter_epistemic']] = result_perc
                    row_df+=1

                    gmModel_mean = out_mean.gmModel
                    
                    print('mean', out_mean.Niter, haz_mean, perc_mean)

                    #### b) Find the percentiles of lower than mean hazard
                    run_lower = perc_mean >= min_fractile
                    target_haz_for_percentile_lowertail = haz_mean/haz_multiplier
                    gmModel = gmModel_mean
                    while run_lower:
                        out_lower=Run_pmc_normal_integ3(self.integrand_epi, integ_range = self.integ_range_epi, Nsmpl=Nepismpl, Niter=Niter_epi, show_integ=False
                                            ,GMi = GMi, method = method, Nhazsmpl = Nhazsmpl, target_haz_for_percentile=target_haz_for_percentile_lowertail
                                            , init_gmModel=gmModel, show_intermed_result=show_fitting_process)
                        
                        #target_haz = target_haz_for_percentile_lowertail
                        haz_perc = out_lower.integ
                        cov_perc = out_lower.COV
                        
                        result_perc = [GMi, str(int(haz_perc*100))+"th", target_haz_for_percentile_lowertail, cov_perc, Nhazsmpl, "ge1", Nepismpl, Niter_epi]
                        df.loc[row_df, ['GMi', 'estimate', 'haz', 'cov', 'Nsmpl_aleatory', 'Niter_aleatory',  'Nsmpl_epistemic', 'Niter_epistemic']] = result_perc
                        row_df+=1
                        
                        print("lower", out_lower.Niter, target_haz_for_percentile_lowertail, haz_perc)

                        run_lower = haz_perc >= min_fractile
                        target_haz_for_percentile_lowertail/=haz_multiplier
                        gmModel = out_lower.gmModel

                    #### c) Find the percentiles of upper than mean hazard
                    run_upper = perc_mean <= max_fractile
                    target_haz_for_percentile_uppertail = haz_mean*haz_multiplier
                    gmModel = gmModel_mean
                    while run_upper:
                        out_upper=Run_pmc_normal_integ3(self.integrand_epi2, integ_range = self.integ_range_epi, Nsmpl=Nepismpl, Niter=Niter_epi, show_integ=False
                                                ,GMi = GMi, method = method, Nhazsmpl = Nhazsmpl, target_haz_for_percentile=target_haz_for_percentile_uppertail
                                                , init_gmModel=gmModel, show_intermed_result=show_fitting_process)
                        
                        
                        haz_perc = 1-out_upper.integ
                        cov_perc = out_upper.COV

                        result_perc = [GMi, str(int(haz_perc*100))+"th", target_haz_for_percentile_uppertail, cov_perc, Nhazsmpl, "ge1", Nepismpl, Niter_epi]
                        df.loc[row_df, ['GMi', 'estimate', 'haz', 'cov', 'Nsmpl_aleatory', 'Niter_aleatory',  'Nsmpl_epistemic', 'Niter_epistemic']] = result_perc
                        row_df+=1

                        print("upper", out_upper.Niter, target_haz_for_percentile_uppertail, haz_perc)

                        run_upper = haz_perc <= max_fractile
                        target_haz_for_percentile_uppertail *= haz_multiplier
                        gmModel = out_lower.gmModel
            return df
        

        elif method_epi == 'vegas':
            df = pd.DataFrame(columns=['GMi', 'estimate', 'haz', 'cov', 'Nsmpl_aleatory', 'Niter_aleatory',  'Nsmpl_epistemic', 'Niter_epistemic'])

            row_df=0
            for j, GMi in enumerate(self.GMi_list):
                df_mean = self.haz_wholemean(method=method_epi, size=Nhazsmpl_mean, Niter=5, show_marginal=show_marginal,
                                             show_fitting_process=show_fitting_process)
                haz_mean = df_mean.at[0,'haz']
                df.loc[row_df] = df_mean.loc[0]
                
                row_df+=1


                if targets_haz == 'meanonly':
                    continue
                
                
                elif isinstance(targets_haz, (list, np.ndarray)):
                    for targ in targets_haz:
                        out_perc=Run_vegas_integ(self.integrand_epi, self.integ_range_epi, np.full(len(self.integ_range_epi), 50), Nepismpl, Niter_epi,
                                            GMi = GMi, method = method, Nhazsmpl = Nhazsmpl, target_haz_for_percentile=targ)
                    
                        haz_perc = out_perc.integration[-1]
                        cov_perc = out_perc.COV[-1]
                        
                        result_perc = [GMi, str(int(haz_perc*100))+"th", targ, cov_perc, Nhazsmpl, "ge1", Nepismpl, out_perc.Kopt]
                        df.loc[row_df, ['GMi', 'estimate', 'haz', 'cov', 'Nsmpl_aleatory', 'Niter_aleatory',  'Nsmpl_epistemic', 'Niter_epistemic']] = result_perc
                        row_df+=1


                        out_perc=Run_vegas_integ(self.integrand_epi2, self.integ_range_epi, np.full(len(self.integ_range_epi), 50), Nepismpl, Niter_epi,
                                            GMi = GMi, method = method, Nhazsmpl = Nhazsmpl, target_haz_for_percentile=targ)

                        haz_perc = 1-out_perc.integration[-1]
                        cov_perc = (out_perc.COV[-1] * out_perc.integration[-1]) / haz_perc

                        result_perc = [GMi, str(int(haz_perc*100))+"th", targ, cov_perc, Nhazsmpl, "ge1", Nepismpl, out_perc.Kopt]
                        df.loc[row_df, ['GMi', 'estimate', 'haz', 'cov', 'Nsmpl_aleatory', 'Niter_aleatory',  'Nsmpl_epistemic', 'Niter_epistemic']] = result_perc
                        row_df+=1
                        
                        #print(targ, haz_perc)


                elif targets_haz is None:
                    ## Second Step: Measure percentile for haz_mean and around the haz_mean
                    
                    #### a) Find the percentile of MEAN hazard ####
                    out_mean=Run_vegas_integ(self.integrand_epi, self.integ_range_epi, np.full(len(self.integ_range_epi), 50), Nepismpl, Niter_epi,
                                            GMi = GMi, method = method, Nhazsmpl = Nhazsmpl, target_haz_for_percentile=haz_mean)
                    
                    perc_mean = out_mean.integration[-1]
                    cov_perc = out_mean.COV[-1]

                    result_perc = [GMi, str(int(perc_mean*100))+"th", haz_mean, cov_perc, Nhazsmpl, "ge1", Nepismpl, out_mean.Kopt]
                    df.loc[row_df, ['GMi', 'estimate', 'haz', 'cov', 'Nsmpl_aleatory', 'Niter_aleatory',  'Nsmpl_epistemic', 'Niter_epistemic']] = result_perc
                    row_df+=1

                    #### b) Find the percentiles of LOWER than mean hazard
                    run_lower = perc_mean >= min_fractile
                    target_haz_for_percentile_lowertail = haz_mean / haz_multiplier
                    initModel = out_mean
                    while run_lower:
                        print("target haz (lower)", target_haz_for_percentile_lowertail)
                        out_lower=Run_vegas_integ(self.integrand_epi, self.integ_range_epi, np.full(len(self.integ_range_epi), 50), Nepismpl, Niter_epi,
                                            GMi = GMi, method = method, Nhazsmpl = Nhazsmpl, target_haz_for_percentile=target_haz_for_percentile_lowertail,
                                            initial_guess='vegas', initial_guess_param=[initModel])
                        initModel = out_lower
                        
                        haz_perc = out_lower.integration[-1]
                        cov_perc = out_lower.COV[-1]
                        
                        result_perc = [GMi, str(int(haz_perc*100))+"th", target_haz_for_percentile_lowertail, cov_perc, Nhazsmpl, "ge1", Nepismpl, out_lower.Kopt]
                        df.loc[row_df, ['GMi', 'estimate', 'haz', 'cov', 'Nsmpl_aleatory', 'Niter_aleatory',  'Nsmpl_epistemic', 'Niter_epistemic']] = result_perc
                        row_df+=1
                        
                        #print("lower", out_lower.Kopt, target_haz_for_percentile_lowertail, haz_perc)

                        run_lower = haz_perc >= min_fractile
                        target_haz_for_percentile_lowertail /= haz_multiplier
                        

                    #### c) Find the percentiles of UPPER than mean hazard
                    run_upper = perc_mean <= max_fractile
                    target_haz_for_percentile_uppertail = haz_mean*haz_multiplier
                    initModel = out_mean
                    while run_upper:
                        print("target haz (upper)", target_haz_for_percentile_uppertail)
                        out_upper=Run_vegas_integ(self.integrand_epi2, self.integ_range_epi, np.full(len(self.integ_range_epi), 50), Nepismpl, Niter_epi,
                                            GMi = GMi, method = method, Nhazsmpl = Nhazsmpl, target_haz_for_percentile=target_haz_for_percentile_uppertail,
                                            initial_guess='vegas', initial_guess_param=[initModel])
                        initModel = out_upper
                        haz_perc = 1-out_upper.integration[-1]
                        cov_perc =  (out_upper.COV[-1] * out_upper.integration[-1]) / haz_perc

                        result_perc = [GMi, str(int(haz_perc*100))+"th", target_haz_for_percentile_uppertail, cov_perc, Nhazsmpl, "ge1", Nepismpl, out_upper.Kopt]
                        df.loc[row_df, ['GMi', 'estimate', 'haz', 'cov', 'Nsmpl_aleatory', 'Niter_aleatory',  'Nsmpl_epistemic', 'Niter_epistemic']] = result_perc
                        row_df+=1

                        #print("upper", out_upper.Kopt, target_haz_for_percentile_uppertail, haz_perc)

                        run_upper = haz_perc <= max_fractile
                        target_haz_for_percentile_uppertail *= haz_multiplier

            return df
        
    def integrand_epi(self, x, GMi = None, target_haz_for_percentile=None, method = 'MC', Nhazsmpl = 1000):
        haz_list = np.zeros(len(x))

        import time
        start = time.time()
        for i, x_epi in enumerate(x):
            sources_al = mod_source_al(self.sources_aleatory_mode, self.epi_valid_key, x_epi)
            psha = PSHA_singlesource(sources_al, site = self.site, GMi_list = [GMi])
            #print("add lnmed", sources_al[1]["gmm"].add_lnmed, "add lnsigma", sources_al[1]["gmm"].add_lnsigma)
            haz, cov, Nsmpl, Niter = psha.haz_no_eps(Nhazsmpl=Nhazsmpl, method=method)
            haz_list[i] = haz
        
        I = np.where(np.log(haz_list)<np.log(target_haz_for_percentile), 1, 0)
        
        fx = self.pdf_epi(x)
        print("One integrand run", time.time() - start)
        return I * fx
    
    def integrand_epi2(self, x, GMi = None, target_haz_for_percentile=None, method = 'MC', Nhazsmpl = 1000):
        haz_list = np.zeros(len(x))

        for i, x_epi in enumerate(x):
            sources_al = mod_source_al(self.sources_aleatory_mode, self.epi_valid_key, x_epi)
            psha = PSHA_singlesource(sources_al, site = self.site, GMi_list = [GMi])
            #print("add lnmed", sources_al[1]["gmm"].add_lnmed, "add lnsigma", sources_al[1]["gmm"].add_lnsigma)
            haz, cov, Nsmpl, Niter = psha.haz_no_eps(Nhazsmpl=Nhazsmpl, method=method)
            haz_list[i] = haz

        I = np.where(np.log(haz_list)>np.log(target_haz_for_percentile), 1, 0)
        fx = self.pdf_epi(x)
        return I * fx
    ################################################################################
    ################################################################################


    ################################################################################
    ############################## HAZARD PCE CALCULATION ###########################
    #################################################################################
    def haz_PCEmedian(self, Nepismpl = 100, method_epi = "PCE",
                      method="PMC", Niter = 5, Ngrid = [], Nhazsmpl = 100, targets_haz = None):

        df = pd.DataFrame()
        row_df = 0
        for i, GMi in enumerate(self.GMi_list):
            max_order = 6
            psha_al = PSHA_singlesource(self.sources, site = self.site, GMi_list = [GMi])
            X = psha_al.sample(size = Nhazsmpl) ## Random Sampling aleatory variables
            Dk = np.zeros(max_order)

            ### Calculate Dk ###
            if method == 'PMC':
                for order in range(0, max_order, 1):
                    out = Run_pmc_normal_integ3(self.integrand_PCEmedian_w_pdf, integ_range=self.integ_range, Nsmpl = Nhazsmpl, show_integ=True, Niter=Niter,
                                                GMi=GMi, order=order, max_order = 6)
                    Dk[order]=out.integ
            elif method == 'MC':
                for order in range(0, max_order, 1):
                    marginal_Dk = self.integrand_PCEmedian_wo_pdf(X, GMi=GMi, order=order)
                    Dk[order] = np.mean(marginal_Dk)
            print("Dk", Dk)

            ### post processing ###
            xi = np.random.normal(loc=0, scale=1, size=Nepismpl)

            haz_list_GMi = np.zeros(Nepismpl)
            for order in range(0, max_order, 1):
                haz_list_GMi += Dk[order]*hermite_poly(xi, order=order)
            
            ### bootstrap samples ###
            bootstrap_samples = np.random.choice(haz_list_GMi, size=(100, Nepismpl), replace=True)
                
            ##### Save Mean ######
            haz_mean = np.mean(haz_list_GMi)
            bootstrap_estimates = np.mean(bootstrap_samples, axis=1)
            cov_mean = np.std(bootstrap_estimates) / haz_mean
            
            result_mean = [GMi, 'mean', haz_mean, cov_mean, Nhazsmpl, 1, Nepismpl, 1]
            df.loc[row_df, ['GMi', 'estimate', 'haz', 'cov', 'Nsmpl_aleatory', 'Niter_aleatory',  'Nsmpl_epistemic', 'Niter_epistemic']] = result_mean
            row_df+=1
            
            ##### Save percentile ####
            if targets_haz is None:
                for j, perc in enumerate(range(0,101,1)):
                    haz_perc = np.percentile(haz_list_GMi, perc)
                    bootstrap_estimates = np.percentile(bootstrap_samples, perc, axis=1)
                    cov_perc = np.std(bootstrap_estimates) / haz_mean
                    
                    result_perc = [GMi, str(int(perc))+"th", haz_perc, cov_perc, Nhazsmpl, 1, Nepismpl, 1]
                    df.loc[row_df, ['GMi', 'estimate', 'haz', 'cov', 'Nsmpl_aleatory', 'Niter_aleatory',  'Nsmpl_epistemic', 'Niter_epistemic']] = result_perc
                    row_df+=1
            elif isinstance(targets_haz, (list, np.ndarray)):
                for targ in targets_haz:
                    bootstrap_estimates = np.array( [ percentileofscore(bootstrap_samples[:, i], targ, kind='rank') for i in range(bootstrap_samples.shape[1]) ] )
                    perc_mean = np.mean(bootstrap_estimates)
                    perc_std = np.std(bootstrap_estimates)
                    #cov_perc = np.std(bootstrap_estimates) / perc_mean

                    result_perc = [GMi, str(int(perc_mean))+"th", targ, perc_std, Nhazsmpl, 1, Nepismpl, 1]

                    df.loc[row_df, ['GMi', 'estimate', 'haz', 'cov', 'Nsmpl_aleatory', 'Niter_aleatory',  'Nsmpl_epistemic', 'Niter_epistemic']] = result_perc
                    row_df+=1

        return df
    
    def integrand_PCEmedian_wo_pdf(self, X, GMi=0.1, order = 1, max_order = 6):
        sigma_mu=self.sources[1]["epi"]["add_lnmed"].std

        m, x, y, z = X.T
        r = ( (self.site[0] - x)**2 + (self.site[1]-y)**2 + (self.site[2]-z)**2 )**0.5
        psha_al = PSHA_singlesource(self.sources_aleatory, site=self.site, GMi_list=self.GMi_list)
        lnmed, lnsigma = psha_al.simulate_gm_no_eps(X)
        
        pcemodel = PCE_medianGMM(GMi=GMi, lnmed=lnmed, lnsigma=lnsigma, sigma_mu=sigma_mu, max_order = max_order)
        c = pcemodel.coeff_exceed_prob(order)

        #pdf = self.pdf(X)
        #pdf=1

        return self.rate_tot*c

    def integrand_PCEmedian_w_pdf(self, X, GMi=0.1, order = 1, max_order = 6):
        sigma_mu=self.sources[1]["epi"]["add_lnmed"].std

        m, x, y, z = X.T
        r = ( (self.site[0] - x)**2 + (self.site[1]-y)**2 + (self.site[2]-z)**2 )**0.5
        psha_al = PSHA_singlesource(self.sources_aleatory, site=self.site, GMi_list=self.GMi_list)
        lnmed, lnsigma = psha_al.simulate_gm_no_eps(X)
        
        pcemodel = PCE_medianGMM(GMi=GMi, lnmed=lnmed, lnsigma=lnsigma, sigma_mu=sigma_mu, max_order = max_order)
        c = pcemodel.coeff_exceed_prob(order)
        pdf = psha_al.pdf(X)
        #pdf=1

        return self.rate_tot*c*pdf
    #################################################################################
    #################################################################################

    def draw_change_sampling_function(self, out):
        plt.rcParams['font.size'] = 11
        plt.rcParams['font.family'] = "Times New Roman"
        plt.rcParams['mathtext.fontset'] = 'stix'  # Closest to Times New Roman
        plt.rcParams['font.family'] = 'Times New Roman'
        fig, ax_hist = plt.subplots(1,4, figsize=(8,2.2))
        ax_hist = ax_hist.ravel()
        for i, (key, probmodel) in enumerate(self.epi_dic_valid.items()):
            x_plot = np.linspace(self.integ_range_epi[i,0],self.integ_range_epi[i,1], 100)
            fX = probmodel.pdf(x_plot)

            means_epi = out.gmModel.means_[:,self.Ndim_al+i]
            cov_epi = out.gmModel.covariances_[:, self.Ndim_al+i, self.Ndim_al+i]
            means_epi = means_epi.squeeze()
            cov_epi = cov_epi.squeeze()

            #print(key, means_epi, cov_epi)
            gaussian_model = multivariate_normal(mean=means_epi, cov=cov_epi)
            qX = gaussian_model.pdf(x_plot)


            ax_hist[i].plot(x_plot, fX, color='k', linestyle='-', label='original', lw=2)
            ax_hist[i].plot(x_plot, qX, color='k', linestyle='--', label='proposal', lw=2)
            

            ax_hist[i].set_ylim(0,)
            if i==0:
                #ax_hist[i].set_ylim(-0.1,2.3)
                ax_hist[i].text(0.02, 0.98, "(a)", transform=ax_hist[i].transAxes, ha='left', va='top', fontsize=12)
                ax_hist[i].set_xlabel(r"$\Delta \mu$")
                ax_hist[i].set_ylabel("PDF")
                
                ax_hist[i].text(0.35, 0.45, 'original', va='bottom', ha='right', transform=ax_hist[i].transAxes)
                ax_hist[i].plot([-0.15, -0.25],[1.2 , 1.9], color='k')                
                
                ax_hist[i].text(0.38, 0.7, 'proposal', va='bottom', ha='right', transform=ax_hist[i].transAxes)
                ax_hist[i].plot([-0.07, -0.15],[2.3, 3], color='k')

                #ax_hist[i].plot(-0.8, 1.4, 'original', va='center', ha='left')
                
                #ax_hist[i].legend()

            if i==1:
                ax_hist[i].text(0.02, 0.98, "(b)", transform=ax_hist[i].transAxes, ha='left', va='top', fontsize=12)
                ax_hist[i].set_xlabel(r"$\Delta \sigma$")
                
            if i==2:
                ax_hist[i].text(0.02, 0.98, "(c)", transform=ax_hist[i].transAxes, ha='left', va='top', fontsize=12)
                ax_hist[i].set_xlabel(r"$m_\max$")
                #ax_hist[i].set_ylabel("PDF")
            if i==3:
                ax_hist[i].text(0.02, 0.98, "(d)", transform=ax_hist[i].transAxes, ha='left', va='top', fontsize=12)
                ax_hist[i].set_xlabel(r"$b$-value")
            #ax_hist.set_xscale("log")
            #ax_hist.set_xscale("log")
            ##axi.set_xlim(1e-9, 1e-5)
            #ax_hist.set_ylim(0, 100)
            #ax_hist.grid(which='major', alpha = 0.6)
            #ax_hist.grid(which='minor', alpha = 0.3)

        fig.tight_layout()
        fig.savefig("density_comparison.pdf")
        plt.show()

def mod_source_al(sources_aleatory_mode, epi_valid_key, x_epi):
    #sources_aleatory_mode = copy.deepcopy(sources)
    for j, x_epi_indiv in enumerate(x_epi):

        param_name = epi_valid_key[j]
        
        if param_name =="add_lnmed":
            target_aleatory_model = sources_aleatory_mode[1]["gmm"]
        if param_name == "add_lnsigma":
            target_aleatory_model = sources_aleatory_mode[1]["gmm"]
        if param_name == "mmax":
            target_aleatory_model = sources_aleatory_mode[1]["m"]
        if param_name == "b":
            target_aleatory_model = sources_aleatory_mode[1]["m"]
        #print(param_name, x_epi_indiv)
        setattr(target_aleatory_model, param_name, x_epi_indiv)
        
    return sources_aleatory_mode






