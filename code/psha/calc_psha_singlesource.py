from psha.model_gmm import *
from psha.model_sourcelocation import *
from psha.pce import *

from vegas_ais.vegas_v2_8_1 import Run_vegas_integ
from pmc_ais.pmc_gaussian_mixture_v1_0 import Run_pmc_normal_integ3


class PSHA_singlesource:
    def __init__(self, sources, site = [0,0,0], GMi_list=[0.001, 0.01, 0.1, 1]):
        self.site=site
        self.sources = sources
        self.Nsources = len(self.sources)
        self.rate_tot = self.sources[1]["rate"]

        #self.epi_list = ["add_lnmed", "add_lnsigma", "mmax", "b", "rate"]
        #self.epi_dic = self.sources[1]["epi"]
        #self.epi_dic_valid = {key: value for key, value in self.epi_dic.items() if key is not None and value is not None}
        #self.Ndim_epi = len([key for key, value in self.epi_dic_valid.items()])
        #self.sources_aleatory = copy.deepcopy(sources)

        #self.epi_valid_key = list(self.epi_dic_valid.keys())


        self.GMi_list = GMi_list
        self.N_GMi = len(self.GMi_list)        
        self.sample_eps = self.sources[1]["gmm"].sample_eps

        self.integ_range = sources[1]["integ_range"]
        #self.integ_range_epi = sources[1]["integ_range_epi"]

        
        #if self.integ_range_epi is None:
        #    self.integ_range_whole = self.integ_range
        #else:
        #    self.integ_range_whole = np.vstack((self.integ_range, self.integ_range_epi))

        if self.sample_eps == True:
            self.sample = self.sample
            self.pdf = self.pdf
            self.haz = self.haz
            self.simulate_gm = self.simulate_gm
            self.integrand = self.integrand
        else:
            self.sample = self.sample_no_eps
            self.pdf = self.pdf_no_eps
            self.haz = self.haz_no_eps
            self.simulate_gm = self.simulate_gm_no_eps
            self.integrand = self.integrand_no_eps

    ################################################################################
    ############################## SAMPLING ########################################
    ################################################################################
    def sample(self, size=100):
        Nsmpl=size
        Ndim = 5 ####### m, x, y, z, eps

        ### Sample m, loc, eps for each source ###
        samples = np.zeros((Nsmpl,Ndim))
        
        id_src=1
        m = self.sources[id_src]["m"].sample(Nsmpl)
        xyz = self.sources[id_src]["loc"].sample(Nsmpl)
        eps = self.sources[id_src]["gmm"].sample(Nsmpl=Nsmpl)

        samples = np.c_[m, xyz[:,0], xyz[:,1], xyz[:,2], eps]
        
        return samples
    

    def sample_no_eps(self, size=100):
        Nsmpl=size
        Ndim = 4 ####### m, x, y, z, eps

        ### Sample m, loc, eps for each source ###
        samples = np.zeros((Nsmpl,Ndim))
        
        id_src=1
        m = self.sources[id_src]["m"].sample(Nsmpl)
        xyz = self.sources[id_src]["loc"].sample(Nsmpl)
        #eps = self.sources[id_src]["gmm"].sample(Nsmpl=Nsmpl)

        samples = np.c_[m, xyz[:,0], xyz[:,1], xyz[:,2]]
        
        return samples
    ################################################################################
    ################################################################################

    ################################################################################
    #############PDF CALCULATION####################################################
    ################################################################################
    def pdf(self, X):
        m, x, y, z, eps = X.T
        
        id_src = 1
        
        f_m = self.sources[id_src]["m"].pdf(m)
        f_xyz = self.sources[id_src]["loc"].pdf(np.c_[x,y,z])
        f_eps = self.sources[id_src]["gmm"].pdf(eps)
        
        f = f_m * f_xyz * f_eps

        return f
    
    def pdf_no_eps(self, X):
        m, x, y, z = X.T
        
        id_src = 1
        
        f_m = self.sources[id_src]["m"].pdf(m)
        f_xyz = self.sources[id_src]["loc"].pdf(np.c_[x,y,z])
        
        f = f_m * f_xyz 

        return f
    ################################################################################
    ################################################################################



    ################################################################################
    #################### SIMULATE GMI ##############################################
    ################################################################################
    def simulate_gm(self, X):
        m, x, y, z, eps = X.T
        Nsmpl = len(X)

        ### Sample m, loc, eps for each source ###
        gms = np.zeros(Nsmpl)
        
        id_src = 1          
        r_sel = np.sqrt( (x-self.site[0])**2 + (y-self.site[1])**2 + (z-self.site[2])**2 ) ### This could be the function in the future
            
        gms = self.sources[id_src]["gmm"].simulate(m, r_sel, eps)    
        gms = np.array(gms)

        return gms
    
    def simulate_gm_no_eps(self, X):
        m, x, y, z = X.T
        
        id_src = 1          
        r_sel = np.sqrt( (x-self.site[0])**2 + (y-self.site[1])**2 + (z-self.site[2])**2 ) ### This could be the function in the future
        #print(self.sources[id_src]["gmm"].add_lnmed)
        lnmed, lnsigma = self.sources[id_src]["gmm"].simulate(m, r_sel)
        #print(m, r_sel, lnmed, lnsigma, self.sources[1]["gmm"].add_lnmed)
        #print(self.sources[id_src]["gmm"].add_lnmed, lnmed)
        return lnmed, lnsigma #prob_ex_list
    ################################################################################
    ################################################################################

    

    ################################################################################
    ##################### HAZARD CALCULATION #######################################
    ################################################################################
    def haz(self, Nhazsmpl=100, method="MC",
            Ngaussian=1, Niter=5):

        Pf_list = np.array(self.N_GMi)
        cov_list = np.array(self.N_GMi)

        match method:
            case 'MC':
                x = self.sample(size=Nhazsmpl)
                gm = self.simulate_gm(x)
                for GMi in self.GMi_list:
                    integrands = (gm-GMi) > 0
                    Nexceed = np.sum( integrands )
                    Pf = Nexceed / Nhazsmpl
                    cov = np.sqrt( (1 - Pf)/(Nhazsmpl*Pf) )
                    Pf_list =  np.append(Pf_list, Pf)
                    cov_list = np.append(cov_list, cov)
                    
            case 'PMC':
                for GMi in self.GMi_list:
                    out=Run_pmc_normal_integ3(self.integrand, self.integ_range, Nsmpl=Nhazsmpl, Niter=Niter, GMi=GMi, show_integ=False)
                    Pf = out.integ
                    cov = out.COV
                    Pf_list =  np.append(Pf_list, Pf)
                    cov_list = np.append(cov_list, cov)
            
            case 'vegas':
                Ngrid = np.full(len(self.integ_range), 50)
                for GMi in self.GMi_list:
                    out=Run_vegas_integ(self.integrand, self.integ_range, Ngrid, Nhazsmpl, Niter=10, print_output=False)
                    
                    Pf = out.integration
                    cov = out.COV
                    Pf_list =  np.append(Pf_list, Pf)
                    cov_list = np.append(cov_list, cov)
        
        hazard_list = Pf_list*self.rate_tot
        return hazard_list, cov_list
    
    def haz_no_eps(self, Nhazsmpl=100, method="MC",
            Ngaussian=1, Niter=5, target_cov = 0.02):

        Pf_list = np.zeros(self.N_GMi)
        cov_list = np.zeros(self.N_GMi)
        Nsmpl_list = np.zeros(self.N_GMi)
        Niter_list = np.zeros(self.N_GMi)
        match method:
            case 'MC':
                x = self.sample(size=Nhazsmpl)
                lnmed, lnsigma = self.simulate_gm_no_eps(x)

                for i_GMi, GMi in enumerate(self.GMi_list):
                    z = (np.log(GMi) - lnmed) / lnsigma
                    integrands = 1 - norm.cdf(z)
                    Pf = np.mean(integrands)

                    # Assuming integrands, Nhazsmpl, and Pf are defined
                    bootstrap_samples = np.random.choice(integrands, size=(100, Nhazsmpl), replace=True)
                    bootstrap_estimates = np.mean(bootstrap_samples, axis=1)
                    cov = np.std(bootstrap_estimates) / Pf

                    #sigma = np.std(integrands)
                    #cov = np.sqrt( (1 - Pf)/(Nhazsmpl*Pf) )
                    #cov = sigma / Pf

                    Pf_list[i_GMi], cov_list[i_GMi], Nsmpl_list[i_GMi], Niter_list[i_GMi] =  Pf, cov, Nhazsmpl, 1

                hazard_list = Pf_list*self.rate_tot
                    
            case 'PMC':
                from ais_psha.SHpmc import Run_pmc_normal_integ3
                for i_GMi, GMi in enumerate(self.GMi_list):
                    try:
                        out=Run_pmc_normal_integ3(self.integrand, self.integ_range, Nsmpl=Nhazsmpl, Niter=Niter, GMi=GMi, show_integ=False, show_intermed_result=False)
                        Pf = out.integ
                        cov = out.COV
                        
                        Pf_list[i_GMi], cov_list[i_GMi], Nsmpl_list[i_GMi], Niter_list[i_GMi] = Pf, cov, Nhazsmpl, out.Niter
                    except:
                        Pf_list[i_GMi], cov_list[i_GMi], Nsmpl_list[i_GMi], Niter_list[i_GMi] = 0, 0, Nhazsmpl, 1
                hazard_list = Pf_list*self.rate_tot

            case 'vegas':
                from ais_psha.SHvegas import Run_vegas_integ
                Ngrid = np.full(len(self.integ_range), 50)
                for i_GMi, GMi in enumerate(self.GMi_list):
                    try:
                        out = Run_vegas_integ(self.integrand, self.integ_range, Ngrid, Nhazsmpl, Niter=Niter, GMi=GMi, print_output=False)
                        Pf = out.integration[-1]
                        cov = out.COV[-1]

                        Pf_list[i_GMi], cov_list[i_GMi], Nsmpl_list[i_GMi], Niter_list[i_GMi] = Pf, cov, Nhazsmpl, out.Kopt
                    except:
                        Pf_list[i_GMi], cov_list[i_GMi], Nsmpl_list[i_GMi], Niter_list[i_GMi] = 0, 0, Nhazsmpl, 1

                hazard_list = Pf_list*self.rate_tot
        
        return hazard_list, cov_list, Nsmpl_list, Niter_list
    ################################################################################
    ################################################################################



    ################################################################################
    ##################### INTEGRAND FOR AIS HAZARD CALCULATION #####################
    ################################################################################
    def integrand(self, x, GMi=0.001):
        fX = self.pdf(x)
        gm = self.simulate_gm(x)
        I = np.where(gm-GMi>0, 1, 0)

        return I*fX
    
    
    def integrand_no_eps(self, x, GMi=0.001):
        #print("************************")
        #print("addln, addsigma:")
        #print(self.sources[1]["gmm"].add_lnmed, self.sources[1]["gmm"].add_lnsigma)
        fX = self.pdf(x)
        #print("pdfs:")
        #print(fX)
        lnmed, lnsigma = self.simulate_gm(x)
        #print("lnmed and lnsigma:")
        #print(np.c_[lnmed, lnsigma])
        z = (np.log(GMi) - lnmed) / lnsigma
        #print("z:")
        #print(z)
        P = 1 - norm.cdf(z)
        
        #print(np.c_[z, lnmed, lnsigma, P])
        #print(fX)

        return P*fX
    ################################################################################
    ################################################################################

    
        

    

