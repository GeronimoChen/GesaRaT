#include <math.h>
#include <string.h>
#include <iostream>
#include <fstream>
#include <sstream>
#include <limits>
#include <vector>
#include <cassert>
#include <list>
#include <algorithm>
#include <ctime>

#include "transport.h"
#include "ParameterReader.h"
#include "physical_constants.h"

using std::cout;
using std::cerr;
using std::endl;
namespace pc = physical_constants;

//------------------------------------------------------------
// take a transport time step
//------------------------------------------------------------
void transport::step(double dt)
{
  // nominal time for iterative calc is 1
  if (this->steady_state) dt = 1;

  double tend,tstr;
  double get_system_time(void);

  // calculate the opacities
  set_opacity(dt); // need to pass dt for computing implicit monte carlo factors
  // mpi combine the opacities calculated
  tstr = get_system_time();
  reduce_opacities();
  reduce_Lthermal();
  tend = get_system_time();
  if (verbose) cout << "# Communicated opacities (" << (tend-tstr) << " secs) \n";

  if (use_ddmc_) compute_diffusion_probabilities(dt);

  // clear the tallies of the radiation quantities in each zone
  wipe_radiation();
  // gesa firstly create the ibt_current packet list
  if ((t_now_>ibt_start_time) && (gesa_use_ibt) && (ibt_current.size()==0))
  {
    for (int i=0;i<grid->n_zones;i++)
    {
      for (int j=0;j<Dobs.size();j++)
      {
        ibtpack ibtp;
        ibtp.ind=i;
        ibtp.ibtindex=j;
        ibtp.D[0]=Dobs[j][0];
        ibtp.D[1]=Dobs[j][1];
        ibtp.D[2]=Dobs[j][2];
        ibtp.IL.resize(nuGridSize);
        ibtp.IR.resize(nuGridSize);
        ibtp.U.resize(nuGridSize);
        ibtp.V.resize(nuGridSize);
        ibt_current.push_back(ibtp);
      }
    }
  }
  // gesa clean the ibt packets at the beginning of each run, then inject the emission term into the ibt packets
  if (ibt_current.size()>0)
  {
    #pragma omp parallel for schedule(guided)
    for (int i=0;i<grid->n_zones;i++)
    {
      for (int j=0;j<Dobs.size();j++)
      { 
        int ibtCurIndex=i*Dobs.size()+j;
        // ibt particle position is at a random position of a zone
        std::vector<double> rand;
        rand.push_back(rangen.uniform());
        rand.push_back(rangen.uniform());
        rand.push_back(rangen.uniform());
        double r[3];
        grid->sample_in_zone(i,rand,r);
        ibt_current[ibtCurIndex].x[0]=r[0];
        ibt_current[ibtCurIndex].x[1]=r[1];
        ibt_current[ibtCurIndex].x[2]=r[2];
        // ibt particle is created at any time in a timestep. 
        ibt_current[ibtCurIndex].t=t_now_+dt*rangen.uniform();
        // the initial ibt particle has no light, no Strokes parameters
        // not sure if it should be Strokes IQUV or Chandra IlIrUV, just use IlIrUV here. 
        for (int indNu=0;indNu<nuGridSize;indNu++)
        {
          ibt_current[ibtCurIndex].IL[indNu]=0;
          ibt_current[ibtCurIndex].IR[indNu]=0;
          ibt_current[ibtCurIndex].U[indNu]=0;
          ibt_current[ibtCurIndex].V[indNu]=0;
        }
        
        double V[3], dvds;
        grid->get_velocity(i,ibt_current[ibtCurIndex].x,ibt_current[ibtCurIndex].D,V,&dvds);
        double beta2 = (V[0]*V[0]+V[1]*V[1]+V[2]*V[2])/pc::c/pc::c;
        double vdd = V[0]*ibt_current[ibtCurIndex].D[0] + V[1]*ibt_current[ibtCurIndex].D[1] + V[2]*ibt_current[ibtCurIndex].D[2];
        double gamma = 1.0/sqrt(1 - beta2);
        double dshift = gamma*(1 - vdd/pc::c);// gesa: the rest frame frequency times this dshift, becomes the comoving frame frequency. 
        int dshiftpix = (dshift-1)/dNuNu+0.5;// gesa: round the number of pixels to integer
        
        ibt_current[ibtCurIndex].gamma=gamma;
        ibt_current[ibtCurIndex].dshift=dshift;
        ibt_current[ibtCurIndex].dvds=dvds;
        
        int shiftStarter=std::max(0,dshiftpix);
        int shiftEnder=std::min(nuGridSize,nuGridSize+dshiftpix);
        for (int indNu=shiftStarter;indNu<shiftEnder;indNu++)
        {
          // gesa assume the unit of the emisnocdf_ is erg/Hz/second/cm^3/solid angle. 
          // then the ibtp.IL unit should be erg/Hz/solid angle. 
          // finally count the ibtp in a time bin, divide it by the size of time bin, this is the final spectrum with the unit of erg/Hz/solid angle
          double unpolLight=emisnocdf_[i][indNu+dshiftpix]*grid->zone_volume(i)*dt/dshift/dshift;
          ibt_current[ibtCurIndex].IL[indNu]=0.5*unpolLight;// emissivity times volume times doppler effect correction times 0.5 the non-polar light in Chandra's ILIRUV. 
          ibt_current[ibtCurIndex].IR[indNu]=0.5*unpolLight;// gesa done: the unit is checked
        }
      }
    }
  }

  // emit new particles
  tstr = get_system_time();
  emit_particles(dt);

  // Propagate the particles
  int n_active = particles.size();
  int n_particles = particles.size();

  #pragma omp parallel for schedule(guided)
  for(int i=0; i<n_particles; i++)
  {
    // propagate particles
    particles[i].fate = propagate(particles[i],dt);

    // Add escaped photons to output spectrum and escaped particle list
    if (particles[i].fate == escaped)
    {
      // account for light crossing time, relative to grid center
      double t_obs = particles[i].t - particles[i].x_dot_d()/pc::c;
      if (particles[i].type == photon)
        optical_spectrum.count(t_obs,particles[i].nu,particles[i].e,particles[i].D,particles[i].I);
      if (particles[i].type == gammaray)
        gamma_spectrum.count(t_obs,particles[i].nu,particles[i].e,particles[i].D,particles[i].I);
      particles[i].t = t_obs;
      if (save_escaped_particles_) {
#pragma omp critical
        {
          if (maxn_escaped_particles_ >= particles_escaped.size()) {
            particles_escaped.push_back(particles[i]);
          }
          else {
            std::cerr << "# WARNING: Escaped particle list exceeds max size "
              << maxn_escaped_particles_ << std::endl;
            std::cerr << "# Clearing escaped particle list on rank " << MPI_myID << std::endl;
            clearEscapedParticles();
          }
        }
      }
    }
  }

  // Remove escaped and absorbed particles from the particle vector
  int n_escaped = clean_up_particle_vector();

  // calculate percent particles escaped, and rescale if wanted
  if (steady_state)
  {
    double per_esc = (1.0*n_escaped)/(1.0*n_active);
    if (core_fix_luminosity_)
    {
      if (verbose)
        cout << "# Percent particles escaped = " << 100.0*per_esc << " (rescaling)\n";

      double fac = 1.0/per_esc;
      optical_spectrum.rescale(fac);
      for (int i=0;i<grid->n_zones;++i)
      {
        grid->z[i].e_rad *= fac;
        if (store_Jnu_)
         for (size_t j=0;j<nuGridSize;++j)// gesa change here nu_grid_.size() to nuGridSize
            J_nu_[i][j] *= fac;
      }
    }
    else {
      if (verbose)
        cout << "# Percent particles escaped = " << 100.0*per_esc << " (not rescaling)\n";}
  }

  tend = get_system_time();
  if (verbose) cout << "# Propagated particles   (" << (tend-tstr) << " secs) \n";

  // normalize and MPI combine radiation tallies
  tstr = get_system_time();
  reduce_radiation(dt);
  tend = get_system_time();
  if (verbose) cout << "# Communicated radiation (" << (tend-tstr) << " secs) \n";
  // gesa is merging the ibt_current packets to the major ibt vector
  tstr = get_system_time();
  if (ibt_current.size()>0)
  {
    for (int i=0;i<ibt_current.size();i++)
    {
      // gesa think the low temperature zones are unimportant so remove them
      if (grid->z[ibt_current[i].ind].T_gas<temp_min_value_+1) continue;
      ibtpacks.push_back(ibt_current[i]);
    }
  }
  tend = get_system_time();
  cerr << "gesa move current ibt packets to the large ibt packet list (" << (tend-tstr) << " secs) "<<endl;
  // gesa is propagating the packets in the ibtpacks
  tstr = get_system_time();
  if (ibtpacks.size()>0)
  {
    #pragma omp parallel for schedule(guided)
    for (int i=0;i<ibtpacks.size();i++)
    {
      ibtpacks[i].fate =propagate_ibt_seal(ibtpacks[i],dt);
      if (ibtpacks[i].fate == escaped)
      {
        // account for light crossing time, relative to grid center
        double t_obs = ibtpacks[i].t - ibtpacks[i].x_dot_d()/pc::c;
        // gesa is calculating the projected image coordinate here. 
        double xDotD=ibtpacks[i].x_dot_d();
        double DVec1[3],DVec2[3],ibtProjVec[3],norm,xProjR,yProjR,pixScale;
        ibtProjVec[0]=ibtpacks[i].x[0]-ibtpacks[i].D[0]*xDotD;// gesa: this is the vector perpendicular to the viewing direction, and from the center to the ibt packet line of sight. 
        ibtProjVec[1]=ibtpacks[i].x[1]-ibtpacks[i].D[1]*xDotD;
        ibtProjVec[2]=ibtpacks[i].x[2]-ibtpacks[i].D[2]*xDotD;
        
        DVec1[0]=-ibtpacks[i].D[1];// gesa: this is the unit vector on the projected viewer's image, representing the x axis. 
        DVec1[1]=ibtpacks[i].D[0];
        DVec1[2]=0.0;
        norm=1/sqrt(DVec1[0]*DVec1[0]+DVec1[1]*DVec1[1]);
        DVec1[0]=DVec1[0]*norm;
        DVec1[1]=DVec1[1]*norm;
        DVec2[0]=-1.0;// gesa: this is the unit vector on the projected viewer's image, representing the y axis. 
        DVec2[1]=-ibtpacks[i].D[1]/ibtpacks[i].D[0];
        DVec2[2]=(ibtpacks[i].D[0]+ibtpacks[i].D[1])/ibtpacks[i].D[2];
        norm=1/sqrt(DVec2[0]*DVec2[0]+DVec2[1]*DVec2[1]+DVec2[2]*DVec2[2]);
        DVec2[0]=DVec2[0]*norm;
        DVec2[1]=DVec2[1]*norm;
        DVec2[2]=DVec2[2]*norm;
        xProjR=DVec1[0]*ibtProjVec[0]+DVec1[1]*ibtProjVec[1];// gesa: this is the projected distance on the viewing image x axis. 
        yProjR=DVec2[0]*ibtProjVec[0]+DVec2[1]*ibtProjVec[1]+DVec2[2]*ibtProjVec[2];// and distance on y axis. 

        pixScale=ibt_vgrid_maxv*t_obs*2.0/ibt_vgrid_size;// gesa: this is the length in cm for a image pixel. 
        int xInd,yInd;
        xInd=floor(xProjR/pixScale+ibt_vgrid_size/2);
        yInd=floor(yProjR/pixScale+ibt_vgrid_size/2);
        if ((xInd>ibt_vgrid_size)||(yInd>ibt_vgrid_size)||(xInd<0)||(yInd<0))
        {
          std::cerr<<"gesa found an ibt packet not included in the image, the spacetime is "<<ibtpacks[i].x[0]<<" "<<ibtpacks[i].x[1]<<" "<<ibtpacks[i].x[2]<<" "<<t_obs<<" "<<std::endl;
        }
        else
        {
          ibt_virtual_spectra[ibtpacks[i].ibtindex].count_ibt(t_obs,xInd,yInd,ibtpacks[i].IL,ibtpacks[i].IR,ibtpacks[i].U,ibtpacks[i].V);
        }
        
        
      }
    }
  }
  tend = get_system_time();
  cerr << "gesa propogate the "<< ibtpacks.size() <<" ibt packets (" << (tend-tstr) << " secs) "<<endl;
  // gesa remove escaped and absorbed ibt particles from the particle vector
  tstr = get_system_time();
  int n_escaped_ibt = clean_up_ibt();
  tend = get_system_time();
  cerr << "gesa escaped "<< n_escaped_ibt <<" ibt packets (" << (tend-tstr) << " secs) "<<endl;

  std::cerr<<"gesa skip temperature solving process because we are using neural network"<<std::endl;
  //if ((radiative_eq == 1 && fix_Tgas_during_transport_ == 0 && solve_Tgas_with_updated_opacities_ == 0))
  //{
  //  tstr = get_system_time();
  //  solve_eq_temperature();
  //  tend = get_system_time();
  //  if (verbose) cout << "# Calculated temperature (" << (tend-tstr) << " secs) \n";
  //}


  // advance time step
  if (!steady_state) t_now_ += dt;

  if (first_step_) first_step_ = 0.;

}

void transport::radio_step( double dt )
{
  emit_radioactive( dt, 1 );
  radio->dimensionalize_radioactivity_profile( dt, grid->n_zones );
  t_now_ +=  dt;

  particles.resize(0);
      
}


//--------------------------------------------------------
// little local helper function to get the current
// time for timing
//--------------------------------------------------------
double get_system_time()
{
#ifdef MPI_PARALLEL
  return MPI_Wtime();
#else
  return  ((double)clock())  / (double)CLOCKS_PER_SEC;
#endif

}


//--------------------------------------------------------
// Loop over the vector of particles
// and remove those that are either escaped or absorbed
// Returns the number of particles that escaped
//--------------------------------------------------------
int transport::clean_up_particle_vector()
{

  // do nothing to an empty particle vector
  if (particles.size() == 0) return 0;

  int n_escaped = 0;
  int i=0;
  while (true)
  {
    // remove particles from back until we have one that is allive
    while ((particles.back().fate == escaped)||(particles.back().fate == absorbed))
    {
      if (particles.back().fate == escaped) n_escaped++;
        particles.pop_back();
        if (particles.size() == 0) break;
    }

   // see if we've finished with all particles
   if (i >= particles.size()) break;

   // check if we should remove this particle
   if (particles[i].fate == escaped) n_escaped++;
   if ((particles[i].fate == escaped)||(particles[i].fate == absorbed)){
     particles[i] = particles.back();
     particles.pop_back();
   }
   i = i+1;
 }
  return n_escaped;
}
// gesa also remove the escaped ibt particles
int transport::clean_up_ibt()
{
  // do nothing to an empty particle vector
  if (ibtpacks.size() == 0) return 0;

  int n_escaped = 0;
  int i=0;
  while (true)
  {
    // remove particles from back until we have one that is allive
    while ((ibtpacks.back().fate == escaped)||(ibtpacks.back().fate == absorbed))
    {
      if (ibtpacks.back().fate == escaped) n_escaped++;
        ibtpacks.pop_back();
        if (ibtpacks.size() == 0) break;
    }

   // see if we've finished with all particles
   if (i >= ibtpacks.size()) break;

   // check if we should remove this particle
   if (ibtpacks[i].fate == escaped) n_escaped++;
   if ((ibtpacks[i].fate == escaped)||(ibtpacks[i].fate == absorbed)){
     ibtpacks[i] = ibtpacks.back();
     ibtpacks.pop_back();
   }
   i = i+1;
 }
  return n_escaped;
}
//--------------------------------------------------------
// Propagate a particle until either the
// time step ends at a time tstop
// or the particle escapes or is absorbed.
// Returns this fate of the particle
//--------------------------------------------------------
ParticleFate transport::propagate(particle &p, double dt)
{
  // To be sure, get initial position of the particle
  p.ind = grid->get_zone(p.x);

  if (p.ind == -1) {return absorbed;}
  if (p.ind == -2) {return  escaped;}

  // time of end of timestep
  double tstop = t_now_ + dt;

  ParticleFate  fate = moving;
  while (fate == moving)
  {
    // check if we are in DDMC zone
    // Generalized to be particle- and frequency-dependent
    int in_ddmc_zone = 0;
    if (use_ddmc_)
    {
       double sigma_i, dshift, eps_i;
       int i_nu;
       dshift = dshift_lab_to_comoving(&p);
       i_nu = get_opacity(p,dshift,sigma_i,eps_i);

       double dr;
       grid->get_zone_size(p.ind,&dr);

       double ztau = sigma_i * dr;
       if ((ztau > ddmc_tau_) && (p.type == photon)) in_ddmc_zone = 1;
       //if ((ddmc_use_in_zone_[p.ind]) && (p.type == photon)) in_ddmc_zone = 1;
    }

    if (in_ddmc_zone)
    {
      if(use_ddmc_ == 1)
        fate = discrete_diffuse_IMD(p, tstop);
      else if(use_ddmc_ == 2)
        fate = discrete_diffuse_DDMC(p, tstop);
      else if(use_ddmc_ == 3)
        fate = discrete_diffuse_RandomWalk(p, tstop);
      else
      {
         cout << "Invalid diffusion method" << endl;
         exit(1);
      }
    }
    else
      fate = propagate_monte_carlo(p, tstop);
  }

return fate;

}
// gesa prepare a function for ibt pack propagation
ParticleFate transport::propagate_ibt_seal(ibtpack &ibtp, double dt)
{
  ibtp.ind = grid->get_zone(ibtp.x);
  if (ibtp.ind == -1) {return absorbed;}
  if (ibtp.ind == -2) {return  escaped;}
  // time of end of timestep
  double tstop = t_now_ + dt;
  ParticleFate  fate = moving;
  while (fate == moving)
  {
    fate = propagate_ibt(ibtp, tstop);
  }
  return fate;
}

//--------------------------------------------------------
// Propagate a single monte carlo particle until
// it  escapes, is absorbed, or the time step ends
//--------------------------------------------------------
ParticleFate transport::propagate_monte_carlo(particle &p, double tstop)
{
  enum ParticleEvent {scatter, boundary, tstep};
  ParticleEvent event;

  ParticleFate  fate = moving;
  while (fate == moving)
  {
    // set pointer to current zone
    p.ind = grid->get_zone(p.x);
    assert(p.ind >= 0);
    zone *zone = &(grid->z[p.ind]);

    // check if we have moved into a DDMC zone
    // Instead of using ddmc_use_in_zone_[p.ind] as in the gray case,
    // it is generalized to be particle- and frequency-dependent.
    if (use_ddmc_)
    {
      int i_nu;
      double dshift = dshift_lab_to_comoving(&p);
      double sigma_i, dr, eps_i;
      i_nu = get_opacity(p,dshift,sigma_i,eps_i);
      grid->get_zone_size(p.ind,&dr);
      double ztau = sigma_i * dr;
      //if ((ddmc_use_in_zone_[p.ind]) && (p.type == photon))
      if ((ztau > ddmc_tau_) && (p.type == photon))
        return moving;
    }

    // get distance and index to the next zone boundary
    double d_bn = 0;
    int new_ind = grid->get_next_zone(p.x,p.D,p.ind,r_core_,&d_bn);

    // determine the doppler shift from comoving to lab
    double dshift = dshift_lab_to_comoving(&p);

    // Check whether the neighbor is a DDMC zone
    bool new_cell_ddmc = false;
    double sigma_i, eps_i, dr;
    if (use_ddmc_ && (new_ind >=0))
    {
       int old_ind = p.ind;
       p.ind = new_ind;
       int i_nu = get_opacity(p,dshift,sigma_i,eps_i);
       grid->get_zone_size(p.ind,&dr);
       p.ind = old_ind;

       double ztau = sigma_i * dr;
       if ((ztau > ddmc_tau_) && (p.type == photon)) new_cell_ddmc = true;
       //if ((ddmc_use_in_zone_[new_ind]) && (p.type == photon)) new_cell_ddmc = true;
    }

    // get continuum opacity and absorption fraction (epsilon)
    double continuum_opac_cmf,eps_absorb_cmf;
    int i_nu = get_opacity(p,dshift,continuum_opac_cmf,eps_absorb_cmf);

    // check for distance to next frequency bin
    // nushift = nu*(dvds*l)/c --> l = nushift/nu*c/dvds
    double d_nu = nu_grid_.delta(i_nu)/p.nu*pc::c/p.dvds;
    if (p.dvds == 0) d_nu = std::numeric_limits<double>::infinity();
    if (d_nu < 0) d_nu = -1*d_nu;
    if (d_nu < d_bn)
    {
      d_bn = d_nu;
      new_ind = p.ind;
    }

    if (d_bn == 0) std::cout << "zerob\n";

    // convert opacity from comoving to lab frame for the purposes of
    // determining the interaction distance in the lab frame
    // This corresponds to equation 90.8 in Mihalas&Mihalas. You multiply
    // the comoving opacity by nu_0 over nu, which is why you
    // multiply by dshift instead of dividing by dshift here
    double tot_opac_cmf      = continuum_opac_cmf;
    double tot_opac_labframe = tot_opac_cmf*dshift;

    // random optical depth to next interaction
    double tau_r = -1.0*log(1 - rangen.uniform());

    // step size to next interaction event
    double d_sc  = tau_r/tot_opac_labframe;
    if (tot_opac_labframe == 0) d_sc = std::numeric_limits<double>::infinity();
    if (d_sc < 0)
      cerr << "ERROR: negative interaction distance! " << d_sc << " " << p.nu << " " << dshift << " " <<
        tot_opac_labframe  << endl;
    //std::cout << "dists: "<< d_sc << "\t" << d_bn << "\t" << tot_opac_labframe << "\n";

    // find distance to end of time step
    double d_tm = (tstop - p.t)*pc::c;
    // if iterative calculation, give infinite time for particle escape
    if (this->steady_state) d_tm = std::numeric_limits<double>::infinity();

    // find out what event happens (shortest distance)
    double this_d;
    if ((d_sc < d_bn)&&(d_sc < d_tm))
      {event = scatter;    this_d = d_sc;}
    else if (d_bn < d_tm)
      {event = boundary;   this_d = d_bn;}
    else
      {event = tstep;      this_d = d_tm; }

    // tally in contribution to zone's radiation energy (both *lab* frame)
    double this_E = p.e*this_d;

    // store absorbed energy in *comoving* frame
    // (will turn into rate by dividing by dt later)
    // Extra dshift definitely needed here (two total)
    // don't add gamma-rays here (they would be separate)
    if (p.type == photon)
    {
      #pragma omp atomic
      zone->e_abs  += this_E*dshift*(continuum_opac_cmf)*eps_absorb_cmf*dshift * zone->eps_imc;
      if (store_Jnu_)
	     #pragma omp atomic
	      J_nu_[p.ind][i_nu] += this_E;
      else
	     #pragma omp atomic
	      J_nu_[p.ind][0] += this_E;
    }

     // tally radiation force
     // Extra dshift definitely needed here (two total)
    #pragma omp atomic
    zone->fx_rad += this_E*dshift*continuum_opac_cmf*p.D[0] * dshift;
    #pragma omp atomic
    zone->fy_rad += this_E*dshift*continuum_opac_cmf*p.D[1] * dshift;
    #pragma omp atomic
    zone->fz_rad += this_E*dshift*continuum_opac_cmf*p.D[2] * dshift;
    // radial radiation force
    double rr = sqrt(p.x[0]*p.x[0] + p.x[1]*p.x[1] + p.x[2]*p.x[2]);
    double xdotD = p.x[0]*p.D[0] + p.x[1]*p.D[1] + p.x[2]*p.D[2];
    #pragma omp atomic
    zone->fr_rad += this_E*dshift*continuum_opac_cmf*xdotD/rr * dshift;

    // gesa is reading the particle trajectory to integrate the ibt packet IQUV. 
    if ((p.type == photon) && (t_now_>ibt_start_time) && (gesa_use_ibt))
    {
      particle cmfpcp=p;// gesa: prepare a particle copy and transform it into comoving frame
      transform_lab_to_comoving(&cmfpcp);
      
      double V[3], dvds;
      grid->get_velocity(cmfpcp.ind,cmfpcp.x,cmfpcp.D,V,&dvds);
      double beta2 = (V[0]*V[0] + V[1]*V[1] + V[2]*V[2])/pc::c/pc::c;
      double gamma = 1.0/sqrt(1 - beta2);
      double cos_theta_in = cmfpcp.D[2];
      double sin_theta_in = sqrt(1 - cmfpcp.D[2]*cmfpcp.D[2]);
      double phi_in = atan2(cmfpcp.D[1],cmfpcp.D[0]);
      if (phi_in < 0)
        phi_in += 2*pc::pi;
      // save incoming intensity
      double I_in[4];
      I_in[0] = cmfpcp.I[0];
      I_in[1] = cmfpcp.I[1];
      I_in[2] = cmfpcp.I[2];
      I_in[3] = cmfpcp.I[3];
      for (int indDobs=0;indDobs<Dobs.size();indDobs++)
      {
        int ibtCurIndex=cmfpcp.ind*Dobs.size()+indDobs;
        double DobsCmf[3],I_ibt[4];
        double vdotDobs = V[0]*Dobs[indDobs][0] + V[1]*Dobs[indDobs][1] + V[2]*Dobs[indDobs][2];
        double dshiftDobs = gamma*(1 - vdotDobs/pc::c);
        DobsCmf[0] = 1.0/dshiftDobs * (Dobs[indDobs][0] - gamma*V[0]/pc::c * (1 - gamma*vdotDobs/pc::c/(gamma+1)) );
        DobsCmf[1] = 1.0/dshiftDobs * (Dobs[indDobs][1] - gamma*V[1]/pc::c * (1 - gamma*vdotDobs/pc::c/(gamma+1)) );
        DobsCmf[2] = 1.0/dshiftDobs * (Dobs[indDobs][2] - gamma*V[2]/pc::c * (1 - gamma*vdotDobs/pc::c/(gamma+1)) );
        
        double ll,rl,lr,rr;
        double cos_theta,phi,sin_theta;
        cos_theta=DobsCmf[2];
        sin_theta=sqrt(1-DobsCmf[2]*DobsCmf[2]);
        phi=atan2(DobsCmf[1],DobsCmf[0]);
        if (phi<0)phi+=2*pc::pi;
        
        double cos_delta = cos(phi_in - phi);
        double sin_delta = sin(phi_in - phi);
        // matrix elements from chandra's book "Radiation Transfer"
        ll =  sin_theta*sin_theta_in + cos_theta*cos_theta_in*cos_delta;
        rl =  cos_theta*sin_delta;
        lr = -cos_theta_in*sin_delta;
        rr =  cos_delta;
        // calculate new total I
        // gesa: the code is copyed from the polarization scattering function, the norm thing is removed. 
        I_ibt[0]=1.5*(ll*ll*I_in[0] + rl*rl*I_in[1] + ll*rl*I_in[2]);
        I_ibt[1]=1.5*(lr*lr*I_in[0] + rr*rr*I_in[1] + lr*rr*I_in[2]);
        I_ibt[2]=1.5*(2.0*ll*lr*I_in[0] + 2.0*rr*rl*I_in[1] + (ll*rr + rl*lr)*I_in[2]);
        I_ibt[3]=1.5*(ll*rr - rl*lr)*I_in[3];
        
        int iNuDobs = nu_grid_.locate_within_bounds(cmfpcp.nu/dshiftDobs);// gesa is geting the index of the ibt particle on the frequency at rest frame, will be used to find the frequency index in the relating ibt packet. 
        // gesa WRONG: according to the J_nu_ calculation, this_E seems not changing in the rest frame or the comoving frame. WRONG
        // gesa correction: J_nu_ has a frequency grid in the comoving frame, but the energy it measures is actually in the rest frame, because it is divided by the rest frame volume and time step. 
        // gesa correction: to convert this_E into comoving frame, it times two dshift. Confirmed with lorentz transfromation formula deduction. 
        // gesa: this_E is energy times length in cmf, continuum_opac_cmf*(1-eps_absorb_cmf) is electron scattering absorption term with the unit of cm^(-1) in cmf, the two dshiftDobs transfroms the cmf j term back to the observer frame. 
        // gesa: found "J_nu_[i][j] /= vol*dt*4*pc::pi*nu_grid_.delta(j);" in transport_mpi.cpp, so the J_nu_ is not exactly the sum of this_E shown in this cpp file. 
        // gesa: dt may be missing here, 
        // gesa check the unit of ibt.il to be erg/Hz/solid angle
        //double waitStrokes=this_E*continuum_opac_cmf*(1-eps_absorb_cmf)/(dNuNu*cmfpcp.nu)/4/pc::pi/dshiftDobs/dshiftDobs/4/pc::pi;// gesa: an extra 1/4/pi comes from nowhere?
        //double waitStrokes=this_E*continuum_opac_cmf*(1-eps_absorb_cmf)/(dNuNu*cmfpcp.nu*4*pc::pi*dshiftDobs*dshiftDobs);
        double waitStrokes=this_E*dshift*dshift*continuum_opac_cmf*(1-eps_absorb_cmf)/(dNuNu*cmfpcp.nu*4*pc::pi);
        // gesa further check, when using J_nu_ in the RFSP code, there is one 1/4/pi in total, one is in the transport_mpi, the 4pi stuff in the RFSP notebook are canceled out. 
        #pragma omp atomic
        ibt_current[ibtCurIndex].IL[iNuDobs]+=I_ibt[0]*waitStrokes;// gesa done: the unit is checked
        #pragma omp atomic
        ibt_current[ibtCurIndex].IR[iNuDobs]+=I_ibt[1]*waitStrokes;
        #pragma omp atomic
        ibt_current[ibtCurIndex].U[iNuDobs]+=I_ibt[2]*waitStrokes;
        #pragma omp atomic
        ibt_current[ibtCurIndex].V[iNuDobs]+=I_ibt[3]*waitStrokes;
        
      }
    }

    // move particle the distance
    p.x[0] += this_d*p.D[0];
    p.x[1] += this_d*p.D[1];
    p.x[2] += this_d*p.D[2];
    // advance the time
    p.t = p.t + this_d/pc::c;

    // ---------------------------------
    // do a boundary event
    // ---------------------------------
    if (event == boundary)
    {
      // inner boundary hit
      if (new_ind == -1)
      {
        if (boundary_in_reflect_)
        {
          // flip direction
          p.D[0] *= -1;
          p.D[1] *= -1;
          p.D[2] *= -1;
        }
        else
        {
          p.ind = new_ind;
          fate = absorbed;
        }
      }
      // outer boundary hit
      else if (new_ind == -2)
      {
        if (boundary_out_reflect_)
        {
          // flip direction
          p.D[0] *= -1;
          p.D[1] *= -1;
          p.D[2] *= -1;
        }
        else
        {
          p.ind = new_ind;
          fate = escaped;
        }
      }
      // otherwise move to the next zone
      else
      {
        // check if you are moving into a ddmc zone
        if (use_ddmc_ && new_cell_ddmc && (new_ind != p.ind))
        {
          int convert_to_ddmc = move_across_DDMC_interface(p,new_ind,sigma_i,dr);
          if (convert_to_ddmc) return moving;
        }
        else
        {
          // if it is not moving to ddmc zone, just update zone index
          p.ind = new_ind;
        }
      }
    }

    // ---------------------------------
    // do an interaction event
    // ---------------------------------
    else if (event == scatter)
    {
       //eps_absorb_cmf = 0;

      if (fate == moving)
      {
 //        fate = do_scatter(&p,eps_absorb_cmf);
   //     if (rangen.uniform() > 0.38)
    //    fate = absorbed;
        //else fate = do_scatter(&p,0);
         // debug
        fate = do_scatter(&p,eps_absorb_cmf);
        //if (p.nu*pc::h < pc::rydberg) fate = escaped;
       }
    }

    // ---------------------------------
    // do an end of timestep event
    // ---------------------------------
    else if (event == tstep)
    {
       fate = stopped;
    }
   }

  return fate;
}

// gesa prepare a function similar to propagate_monte_carlo function, 
ParticleFate transport::propagate_ibt(ibtpack &ibtp, double tstop)
{
  enum ParticleEvent {boundary, tstep};
  ParticleEvent event;
  ParticleFate fate = moving;
  while (fate == moving)
  {
    // set pointer to current zone
    ibtp.ind = grid->get_zone(ibtp.x);
    assert(ibtp.ind >= 0);
    zone *zone = &(grid->z[ibtp.ind]);
    // get distance and index to the next zone boundary
    double d_bn = 0;
    int new_ind = grid->get_next_zone(ibtp.x,ibtp.D,ibtp.ind,r_core_,&d_bn);
    // determine the doppler shift from comoving to lab
    double V[3], dvds;
    grid->get_velocity(ibtp.ind,ibtp.x,ibtp.D,V,&dvds);
    double beta2 = (V[0]*V[0]+V[1]*V[1]+V[2]*V[2])/pc::c/pc::c;
    double vdd = V[0]*ibtp.D[0] + V[1]*ibtp.D[1] + V[2]*ibtp.D[2];
    double gamma = 1.0/sqrt(1 - beta2);
    double dshift = gamma*(1 - vdd/pc::c);// gesa: the rest frame frequency times this dshift, becomes the comoving frame frequency. 
    int dshiftpix = (dshift-1)/dNuNu+0.5;// gesa: round the number of pixels to integer
    ibtp.gamma=gamma;
    ibtp.dshift=dshift;
    ibtp.dvds=dvds;
    
    double d_nu = dNuNu*pc::c/ibtp.dvds;
    if (ibtp.dvds == 0) d_nu = std::numeric_limits<double>::infinity();
    if (d_nu < 0) d_nu = -1*d_nu;
    if (d_nu < d_bn)
    {
      d_bn = d_nu;
      new_ind = ibtp.ind;
    }
    // find distance to end of time step
    double d_tm = (tstop - ibtp.t)*pc::c;
    // find out what event happens (shortest distance)
    double this_d;
    if (d_bn < d_tm)
      {event = boundary;this_d = d_bn;}
    else
      {event = tstep;this_d = d_tm;}
    
    int shiftStarter=std::max(0,dshiftpix);
    int shiftEnder=std::min(nuGridSize,nuGridSize+dshiftpix);
    for (int indNu=shiftStarter;indNu<shiftEnder;indNu++)
    {
      double reduceFactor=exp(-1.0*(abs_opacity_[ibtp.ind][indNu+dshiftpix]+scat_opacity_[ibtp.ind][indNu+dshiftpix])*this_d*dshift);
      ibtp.IL[indNu]*=reduceFactor;
      ibtp.IR[indNu]*=reduceFactor;
      ibtp.U[indNu]*=reduceFactor;
      ibtp.V[indNu]*=reduceFactor;
    }
    // move particle the distance
    ibtp.x[0] += this_d*ibtp.D[0];
    ibtp.x[1] += this_d*ibtp.D[1];
    ibtp.x[2] += this_d*ibtp.D[2];
    // advance the time
    ibtp.t = ibtp.t + this_d/pc::c;
    if (event == boundary)
    {
      if (new_ind == -1)
      {
        ibtp.ind = new_ind;
        fate = absorbed;
      }
      else if (new_ind == -2)
      {
        ibtp.ind = new_ind;
        fate = escaped;
      }
      else
      {
        ibtp.ind = new_ind;
      }
    }
    else if (event == tstep)
    {
       fate = stopped;
    }
  }
  return fate;
}

transport::~transport() {
  if (src_MPI_block)
    delete[] src_MPI_block;
  if (src_MPI_zones)
    delete[] src_MPI_zones;
  if (dst_MPI_block)
    delete[] dst_MPI_block;
  if (dst_MPI_zones)
    delete[] dst_MPI_zones;
}

void transport::clearEscapedParticles() {
  particles_escaped.clear();
}

