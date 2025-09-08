#include <math.h>
#include <cassert>
#include <ctime>
// gesa include libtorch code here
#include <torch/torch.h>
#include <torch/script.h>


#ifdef _OPENMP
#include <omp.h>
#endif

#include "transport.h"
#include "physical_constants.h"
#include "radioactive.h"

using std::cout;
using std::cerr;
using std::endl;
namespace pc = physical_constants;

//-----------------------------------------------------------------
// set opacity and emissivities
//-----------------------------------------------------------------
void transport::set_opacity(double dt)
{
  double tend,tstr;
  double get_system_time(void);
  // gesa read the neural network parameters. 
  // maybe we can find a better place to read the network structure. 
  // and maybe we can parse a variable instead of fixing the network location. 
  std::cerr<<"gesa start reading neural network"<<std::endl;
  torch::jit::script::Module model=torch::jit::load("/scratch/user/chenxingzhuo/DLTD/55_LineNet/aSaver.pt");
  std::cerr<<"gesa finish reading neural network"<<std::endl;
  
  // tmp vector to hold emissivity
  vector<OpacityType> emis(nu_grid_.size());
  vector<OpacityType> scat(nu_grid_.size());
  emis.assign(emis.size(),0.0);

  // zero out opacities, etc...
  for (int i=0;i<grid->n_zones;i++)
  {
    compton_opac[i]  = 0;
    photoion_opac[i] = 0;
    rosseland_mean_opacity_[i] = 0;
    planck_mean_opacity_[i]    = 0;
    emissivity_[i].wipe();
    for (int j=0;j<nu_grid_.size();j++)
    {
      abs_opacity_[i][j] = 0;
      if (!omit_scattering_) scat_opacity_[i][j] = 0;
    }
  }


  // always do LTE on first step
  if (first_step_)
  {
    for (auto i_gas_state = gas_state_vec_.begin(); i_gas_state != gas_state_vec_.end(); i_gas_state++) {
      i_gas_state->turn_off_nlte(); }
  }


  if (verbose)
    if (solve_Tgas_with_updated_opacities_ && first_step_ == 0)
      printf("# Solving coupled equations for gas state and temperature\n");

  // loop over my zones to calculate
  // loop to parallelize with OpenMP
  tstr = get_system_time();
  int solve_root_errors = 0;
  int solve_iter_errors = 0;

#pragma omp parallel firstprivate(emis, scat) shared(cerr,solve_root_errors,solve_iter_errors,model) default(none)
  {
#ifdef _OPENMP
    int my_threadID = omp_get_thread_num();
#else
    int my_threadID = 0;
#endif
    // Private variables for each thread
    GasState* gas_state_ptr = &(gas_state_vec_[my_threadID]);

//------------------------------------------
// loop over rank's zones, solve gas state and calc opacities
//------------------------------------------
    // gesa is preparing a big set to store the zone information, and they will be input into neural network with batch
    vector<torch::Tensor> elemXInAll;
    vector<torch::Tensor> densXInAll;
    vector<torch::Tensor> JnuXInAll;
    vector<torch::Tensor> engXInAll;
    vector<torch::Tensor> zoneIndexAll;
    #pragma omp for
    for (int i=my_zone_start_;i<my_zone_stop_;i++)
    {
      // pointer to current zone for easy access
      zone* z = &(grid->z[i]);
      //------------------------------------------------------
      // gamma-ray opacity (compton + photo-electric)
      //------------------------------------------------------
      compton_opac[i]  = 0;
      photoion_opac[i] = 0;
      for (int k=0;k<grid->n_elems;k++)
      {
        double dens  = z->X_gas[k]*z->rho;
        double ndens = dens/(pc::m_p*grid->elems_A[k]);
        // compton scattering opacity
        compton_opac[i] += ndens*pc::thomson_cs*grid->elems_Z[k];
        // photoelectric opacity
        double photo = pow(pc::alpha_fs,4.0)*4.0*sqrt(2.0);
        photo *= pow(1.0*grid->elems_Z[k],5.0);
        photo *= pow(pc::m_e_MeV,3.5);
        photoion_opac[i] += ndens*2.0*pc::thomson_cs*photo;
      }
      // gesa calculates the max Jnu Value
      // this value will be used in neural network input normalization
      // and will be used to determine if using neural network
      // if it is all zero, then use the original LTE
      // else, we can use the neural network
      double JnuMax=J_nu_[i][0];
      for (int freqInd=1;freqInd<2305;freqInd++) if (JnuMax<J_nu_[i][freqInd]) JnuMax=J_nu_[i][freqInd];
      if (JnuMax>0)
      {
        // gesa is calculating the opacity from the neural network
        // note that gesa forgot to calculate the electron density in the 
        // neural network, so I will use the lower absorption as the scat opacity
        // The first step is to get the data formatted and normalized with hard normalization parameters
        torch::Tensor elemXIn=torch::zeros({1,28});
        for (int isotInd=0;isotInd<grid->elems_Z.size();isotInd++)
        {
          if (grid->elems_Z[isotInd]>28) continue;
          elemXIn[0][grid->elems_Z[isotInd]-1]+=z->X_gas_now[isotInd];
        }
        for (int elemInd=0;elemInd<28;elemInd++)
        {
          if (elemXIn[0][elemInd].item<double>()<1e-6) elemXIn[0][elemInd]=1e-6;
          elemXIn[0][elemInd]=(log10(elemXIn[0][elemInd])+3)/3;
        }
        torch::Tensor densXIn=torch::zeros({1,1})+(log10(z->rho)+23)/4;//gesa there is a 644972544.0 correction due to the inconsideration when training the neural network
        torch::Tensor JnuXIn=torch::zeros({1,1,2305});
        torch::Tensor engXIn=torch::zeros({1,1});
        for (int freqInd=0;freqInd<2305;freqInd++) 
        {
          JnuXIn[0][0][freqInd]=J_nu_[i][freqInd]/JnuMax;
          engXIn+=J_nu_[i][freqInd]*nu_grid_.delta(freqInd);
        }
        engXIn=(log10(engXIn)-10.5)/3.5;
        
        #pragma omp critical
        {
          elemXInAll.push_back(elemXIn);
          densXInAll.push_back(densXIn);
          JnuXInAll.push_back(JnuXIn);
          engXInAll.push_back(engXIn);
          zoneIndexAll.push_back(torch::ones({1})*i);
        }
      }
      else
      {
        gas_state_ptr->bulk_grey_opacity_ = z->bulk_grey_opacity;
        gas_state_ptr->total_grey_opacity_ = z->total_grey_opacity;

        // fill the GasState up with the properties of zone i
        // and solve for its state.
        int solve_error = fill_and_solve_gasstate(gas_state_ptr, i);
        if (solve_error == 1) solve_root_errors += 1;
        if (solve_error == 2) solve_iter_errors += 1;
      
        //------------------------------------------------------
        // calculate optical photon opacities
        //------------------------------------------------------
        #pragma omp critical
        if(write_levels) gas_state_ptr->write_levels(i);
      
        grid->z[i].n_elec = gas_state_ptr->n_elec_;
      
        // calculate the opacities/emissivities
        gas_state_ptr->computeOpacity(abs_opacity_[i],scat,emis);

        double max_extinction = maximum_opacity_* z->rho;

        // save and normalize emissivity cdf
        grid->z[i].L_thermal = 0;
        if (nu_grid_.size() == 1)
        {
          double bb_int = pc::sb*pow(grid->z[i].T_gas,4)/pc::pi;
          grid->z[i].L_thermal += 4*pc::pi*abs_opacity_[i][0]*bb_int;
          emissivity_[i].set_value(0,1);
          if (!omit_scattering_) scat_opacity_[i][0] = scat[0];
        }
        else for (int j=0;j<nu_grid_.size();j++)
        {
          double ednu = emis[j]*nu_grid_.delta(j);
          emissivity_[i].set_value(j,ednu);
          grid->z[i].L_thermal += 4*pc::pi * ednu;
          if (!omit_scattering_) scat_opacity_[i][j] = scat[j];

          // check for maximum opacity
          if (!omit_scattering_)
          {
            if (scat_opacity_[i][j] > max_extinction)
              scat_opacity_[i][j]   = max_extinction;
          }
          if (abs_opacity_[i][j]  > max_extinction)
            abs_opacity_[i][j]    = max_extinction;
        }
        emissivity_[i].normalize();

        // calculate mean opacities
        planck_mean_opacity_[i] =
          gas_state_ptr->get_planck_mean(abs_opacity_[i],scat_opacity_[i]);
        rosseland_mean_opacity_[i] =
          gas_state_ptr->get_rosseland_mean(abs_opacity_[i],scat_opacity_[i]);
      }
    }
    if (zoneIndexAll.size()>0)
    {
      elemXInAll=torch::split(torch::cat(elemXInAll),1024);
      densXInAll=torch::split(torch::cat(densXInAll),1024);
      JnuXInAll=torch::split(torch::cat(JnuXInAll),1024);
      engXInAll=torch::split(torch::cat(engXInAll),1024);
      zoneIndexAll=torch::split(torch::cat(zoneIndexAll),1024);
      #pragma omp parallel for
      for (int i=0;i<elemXInAll.size();i++)
      {
        std::vector<torch::jit::IValue> inputs;
        inputs.push_back(elemXInAll[i]);
        inputs.push_back(densXInAll[i]);
        inputs.push_back(JnuXInAll[i]);
        inputs.push_back(engXInAll[i]);
        auto outputs=model.forward(inputs).toTuple()->elements();
        torch::Tensor jnuYOut=outputs[0].toTensor();
        torch::Tensor jhiYOut=outputs[1].toTensor()*1.5-13.5;
        torch::Tensor jloYOut=outputs[2].toTensor()*3-19;
        torch::Tensor knuYOut=outputs[3].toTensor();
        torch::Tensor khiYOut=outputs[4].toTensor()*2.5+2.5;
        torch::Tensor kloYOut=outputs[5].toTensor()*3-3;
        torch::Tensor eopYOut=outputs[6].toTensor()*3-3;
        jnuYOut=torch::pow(10,jnuYOut*(jhiYOut-jloYOut)+jloYOut);
        knuYOut=torch::pow(10,knuYOut*(khiYOut-kloYOut)+kloYOut);//*grid->z[zoneIndexAll[i]].rho;
        eopYOut=torch::pow(10,eopYOut);//*grid->z[zoneIndexAll[i]].rho;
        for (int batchi=0;batchi<elemXInAll[i].sizes()[0];batchi++)
        {
          int zonei=zoneIndexAll[i][batchi].item<int>();
          double eopYOutDb=eopYOut[batchi][0].item<double>();
          for (int freqInd=1;freqInd<2305;freqInd++) if (eopYOutDb>knuYOut[batchi][freqInd].item<double>()) knuYOut[batchi][freqInd]=eopYOut[batchi][0];
          for (int freqInd=0;freqInd<2305;freqInd++)
          {
            abs_opacity_[zonei][freqInd]=(knuYOut[batchi][freqInd].item<double>()-eopYOutDb)*grid->z[zonei].rho;
            emis[freqInd]=jnuYOut[batchi][freqInd].item<double>();
            scat[freqInd]=eopYOutDb*grid->z[zonei].rho;
          }
          double max_extinction = maximum_opacity_* grid->z[zonei].rho;

          // save and normalize emissivity cdf
          grid->z[zonei].L_thermal = 0;
          if (nu_grid_.size() == 1)
          {
            double bb_int = pc::sb*pow(grid->z[zonei].T_gas,4)/pc::pi;
            grid->z[zonei].L_thermal += 4*pc::pi*abs_opacity_[zonei][0]*bb_int;
            emissivity_[zonei].set_value(0,1);
            if (!omit_scattering_) scat_opacity_[zonei][0] = scat[0];
          }
          else for (int j=0;j<nu_grid_.size();j++)
          {
            double ednu = emis[j]*nu_grid_.delta(j);
            emissivity_[zonei].set_value(j,ednu);
            grid->z[zonei].L_thermal += 4*pc::pi * ednu;
            if (!omit_scattering_) scat_opacity_[zonei][j] = scat[j];
            // check for maximum opacity
            if (!omit_scattering_)
            {
              if (scat_opacity_[zonei][j] > max_extinction)
                scat_opacity_[zonei][j]   = max_extinction;
            }
            if (abs_opacity_[zonei][j]  > max_extinction)
              abs_opacity_[zonei][j]    = max_extinction;
          }
          emissivity_[zonei].normalize();
          // calculate mean opacities
          planck_mean_opacity_[zonei]=gas_state_ptr->get_planck_mean(abs_opacity_[zonei],scat_opacity_[zonei]);
          rosseland_mean_opacity_[zonei]=gas_state_ptr->get_rosseland_mean(abs_opacity_[zonei],scat_opacity_[zonei]);
        }
      }  
    }
    
    // output any solve error
    #pragma omp single
    if (verbose)
    {

      if (solve_Tgas_with_updated_opacities_)
	{
	  if (solve_root_errors != 0)
	    std::cerr << "# WARNING: root not bracketed in at least one of the brent solves in " << solve_root_errors << " zones" << std::endl;
	  if (solve_iter_errors != 0)
	    std::cerr << "# WARNING: max iterations hit in at least one of the brent solves in " << solve_iter_errors << " zones" << std::endl;
	}
      else
	{
	  if (solve_root_errors != 0)
	    std::cerr << "# WARNING: root not bracketed in n_e solve in " << solve_root_errors << " zones" << std::endl;
	  if (solve_iter_errors != 0)
	    std::cerr << "# WARNING: max iterations hit in n_e solve in " << solve_iter_errors << " zones" << std::endl;
	}

    }
  }
  // end OpenMP parallel region

  if (solve_Tgas_with_updated_opacities_ && first_step_ == 0) {
    reduce_Tgas(); }

  reduce_n_elec();

  tend = get_system_time();
  if (verbose) cout << "# Calculated opacities   (" << (tend-tstr) << " secs) \n";


  //------------------------------------------------------------
  // Calcuate implicit MC parameter eps_imc
  //------------------------------------------------------------
  for (int i=0;i<grid->n_zones;i++)
  {
    if (radiative_eq)
    {
      grid->z[i].eps_imc = 1.;
    }
    else
    {
      // Not distinguishing between lab frame density and comoving frame density
      double fleck_beta  = 4.0*pc::a*pow(grid->z[i].T_gas,4)/(grid->z[i].e_gas*grid->z[i].rho);
      // here planck mean opac has units cm^-1 .
      // When grey opacity is used, planck_mean_opacity should just be the correct grey opacity
      double tfac = pc::c*planck_mean_opacity_[i]*dt;
      double f_imc = fleck_alpha_*fleck_beta*tfac;

      // make sure to avoid divide by zero if fleck alpha is zero and not computing e_gas through hydro
      if (fleck_alpha_ == 0)
        f_imc = 0.;

      grid->z[i].eps_imc = 1.0/(1.0 + f_imc);
    }
  }

  // turn nlte back on after first step, if wanted

  if (first_step_ && use_nlte_)
  {
    for (auto i_gas_state = gas_state_vec_.begin(); i_gas_state != gas_state_vec_.end(); i_gas_state++)
      if (first_step_) i_gas_state->turn_on_nlte();
  }

}

//-----------------------------------------------------------------
// This function fills up the GasState ptr with the properties
// of zone i.  It then solves the state
//-----------------------------------------------------------------
int transport::fill_and_solve_gasstate(GasState* gas_state_ptr, int i)
{
  zone* z = &(grid->z[i]);

  // set up the state of the gas in this zone
  gas_state_ptr->dens_ = z->rho;
  gas_state_ptr->temp_ = z->T_gas;
  gas_state_ptr->time_ = t_now_;
  if (gas_state_ptr->temp_ < temp_min_value_) gas_state_ptr->temp_ = temp_min_value_;
  if (gas_state_ptr->temp_ > temp_max_value_) gas_state_ptr->temp_ = temp_max_value_;

  // set non-thermal (radioactive) energy deposition (erg/s/cm^3)
  gas_state_ptr->e_gamma_ = z->L_radio_dep;

  vector<double> X_now(grid->n_elems);

  // calculate the composition after radioactive decay
  X_now = z->X_gas;
  if (!omit_composition_decay_) {
    radio->decay_composition(t_now_, X_now);
  }

  gas_state_ptr->set_mass_fractions(X_now);

  int solve_error = 0;

  // if not doing grey opacity, solve the state
  if (z->total_grey_opacity == 0)
  {
    if (solve_Tgas_with_updated_opacities_ && first_step_ == 0)
    {
      solve_error = solve_state_and_temperature(gas_state_ptr, i);
    }
    else
    {
      solve_error = gas_state_ptr->solve_state(J_nu_[i]);
    }
  }
  return solve_error;
}


//-----------------------------------------------------------------
// get comoving opacity at the frequency
// returns the frequency index of the photon in the
// comoving frame
//-----------------------------------------------------------------
int transport::get_opacity(particle &p, double dshift, double &opac, double &eps)
{
  assert(p.ind >= 0);

  // comoving frame frequency
  double nu = p.nu*dshift;
  int i_nu = 0;

  // get opacity if it is an optical photon.
  if (p.type == photon)
  {
    // interpolate opacity at the local comoving frame frequency
    i_nu = nu_grid_.locate_within_bounds(nu);
    double a_opac = nu_grid_.value_at(nu,abs_opacity_[p.ind],i_nu);
    double s_opac = 0;
    if (!omit_scattering_)
    {
      s_opac = nu_grid_.value_at(nu,scat_opacity_[p.ind],i_nu);
      if(compton_scatter_photons_)
      {
        // KN correction for electron scattering opacity
        double x = pc::h * nu / pc::Mev_to_ergs;
        if(x > 1.e-4) s_opac += (pc::thomson_cs*grid->z[p.ind].n_elec) * (klein_nishina(x) - 1.);
      }
    }
    opac = a_opac + s_opac;
    if (opac == 0) eps = 0;
    else eps  = a_opac/opac;
  }

  // get opacity if it is a gamma-ray
  if (p.type == gammaray)
  {
    double c_opac = compton_opac[p.ind]*klein_nishina(nu);
    double p_opac = photoion_opac[p.ind]*pow(nu,-3.5);
    opac = c_opac + p_opac;
    eps  = p_opac/(c_opac + p_opac);
  }

  return i_nu;
}


//-----------------------------------------------------------------
// Klein_Nishina correction to the Compton cross-section
// assumes energy x is in MeV
//-----------------------------------------------------------------
double transport::klein_nishina(double x)
{
  // divide by m_e c^2 = 0.511 MeV
  x = x/pc::m_e_MeV;
  double logfac = log(1 + 2*x);
  double term1 = (1+x)/x/x/x*(2*x*(1+x)/(1+2*x) - logfac);
  double term2 = 1.0/2.0/x*logfac;
  double term3 = -1.0*(1 + 3*x)/(1+2*x)/(1+2*x);
  double KN    = .75*(term1 + term2 + term3);
  return KN;
}


//-----------------------------------------------------------------
// calculate planck function in frequency units
//-----------------------------------------------------------------
double transport::blackbody_nu(double T, double nu)
{
  double zeta = pc::h*nu/pc::k/T;
  return 2.0*nu*nu*nu*pc::h/pc::c/pc::c/(exp(zeta)-1);
}
