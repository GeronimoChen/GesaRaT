#include <math.h>
#include <gsl/gsl_rng.h>
#include "transport.h"
#include "radioactive.h"
#include "physical_constants.h"

namespace pc = physical_constants;
using std::cout;
using std::cerr;
using std::endl;

//------------------------------------------------------------
// emit new particles
//------------------------------------------------------------
void transport::emit_particles(double dt)
{
  emit_radioactive(dt);
  emit_thermal(dt);
  //emit_heating_source(dt);
  emit_inner_source(dt);
  emit_from_pointsources(dt);
}

//------------------------------------------------------------
// sample photon frequency from local emissivity
//------------------------------------------------------------
void transport::sample_photon_frequency(particle *p)
{
  if (p->type == photon)
  {
    int inu  = emissivity_[p->ind].sample(rangen.uniform());
    p->nu = nu_grid_.sample(inu,rangen.uniform());
    if (p->nu > 1e20) std::cout << "pnu " << p->nu << "\n";
  }
  else if (p->type == gammaray)
  {
    p->nu = 1;
  }
  else
  {
    p->nu = 1;
  }



}

//------------------------------------------------------------
// General function to create a particle in zone i
// emitted isotropically in the comoving frame.
// For photons, frequency is sampled from local emissivity
// For gamma-rays, frequency is passed as MeV
//
// Inputs:
//  i        -- index of cell to create particle in
// type      -- particle type (photon, gamma-ray, positron,...)
// E_packet  -- Energy of entire packet (erg)
// nu_gamma   -- Energy of gamma-ray (if particle is one) in MeV
// t         -- time of creation
//------------------------------------------------------------
void transport::create_isotropic_particle
(int i, PType type, double E_packet, double nu_gamma, double t)
{
  particle p;

  // particle index
  p.ind = i;

  // particle type
  p.type = type;

  // random sample position in zone
  std::vector<double> rand;
  rand.push_back(rangen.uniform());
  rand.push_back(rangen.uniform());
  rand.push_back(rangen.uniform());
  double r[3];
  grid->sample_in_zone(i,rand,r);
  p.x[0] = r[0];
  p.x[1] = r[1];
  p.x[2] = r[2];

  p.x_interact[0] = r[0];
  p.x_interact[1] = r[1];
  p.x_interact[2] = r[2];

  // emit isotropically in comoving frame
  double mu  = 1 - 2.0*rangen.uniform();
  double phi = 2.0*pc::pi*rangen.uniform();
  double smu = sqrt(1 - mu*mu);
  p.D[0] = smu*cos(phi);
  p.D[1] = smu*sin(phi);
  p.D[2] = mu;

  // set packet energy
  p.e = E_packet;

  // set particle energy (units of mec2)
  if (p.type == photon)
  {
    // sample frequency from local emissivity
    int inu  = emissivity_[p.ind].sample(rangen.uniform());
    p.nu = nu_grid_.sample(inu,rangen.uniform());
    if (p.nu > 1e20) std::cout << "pnu " << p.nu << "\n";
  }
  if (p.type == gammaray)
  {
    // assign the gamma-ray particle frequency directly
    p.nu = nu_gamma;
    // note for g-rays, frequency is energy in MeV
    // (see, e.g., how p.nu is used in the Klein-Nishina sigma calculation)
  }

  // set polarization vector to unpolarized
  p.I[0] = 0.5;
  p.I[1] = 0.5;
  p.I[2] = 0;
  p.I[3] = 0;

  // lorentz transform from the comoving to lab frame
  transform_comoving_to_lab(&p);

  // set time
  p.t  = t;

  // add to particle vector
  #pragma omp critical
  particles.push_back(p);

}


//------------------------------------------------------------
// Initialize a constant number of particles
// in each zone
//------------------------------------------------------------
void transport::initialize_particles(int init_particles)
{
  int my_n_emit = init_particles/(1.0*MPI_nprocs);
  // If init_particles % MPI_nprocs != 0, create the remaining particles
  // on the first remainder nodes.
  int remainder = init_particles % MPI_nprocs;
  if (MPI_myID < remainder) {
    my_n_emit += 1;
  }

  if (my_n_emit == 0) return;
   // check that we have enough space to add these particles
  if (my_n_emit > max_total_particles) {
      if (verbose) cerr << "# Not enough particle space to initialize" << endl;
      return; }

  if (verbose) cout << "# init with " << init_particles << " total particles ";
  if (verbose) cout << "(" << my_n_emit << " per MPI proc)\n";
  if (my_n_emit == 0) return;

  // for monochromatic emission
  double nu_emit = params_->getScalar<double>("particles_init_photon_frequency");
  bool blackbody = (nu_emit == 0);

  // set up emission distribution across zones
  double E_sum = 0;
  int ng = nu_grid_.size();
  for (int i=0;i<grid->n_zones;i++)
  {
    double T = grid->z[i].T_gas;
    double E_zone = grid->z[i].e_rad*grid->zone_volume(i);
    zone_emission_cdf_.set_value(i,E_zone);
    E_sum += E_zone;

    if(blackbody)
    {
      // setup blackbody emissivity for initialization
      for (int j=0;j<ng;j++)
      {
        double nu_m = nu_grid_.center(j);
        double emis = blackbody_nu(T,nu_m)*nu_grid_.delta(j);
        emissivity_[i].set_value(j,emis);
      }
    }
    else
    {
      // do monochromatic emission
      for (int j=0;j<ng;j++)
      {
        if(nu_grid_.left(j) <= nu_emit && nu_grid_.right(j) >= nu_emit)
        {
          emissivity_[i].set_value(j,1);
        }
        else
        {
          emissivity_[i].set_value(j,0);
        }
      }
    }

    emissivity_[i].normalize();
  }
  zone_emission_cdf_.normalize();

  // emit particles
  double Ep = E_sum/(1.0*my_n_emit);
  // dummy variable for particle energy

  double epart = 0.0;
  for (int q=0;q<my_n_emit;q++)
  {
    int i = zone_emission_cdf_.sample(rangen.uniform());
    create_isotropic_particle(i,photon,Ep,epart,t_now_);
  }
}


//------------------------------------------------------------
// Emit gamma-rays from radioactive decay
//------------------------------------------------------------
void transport::emit_radioactive(double dt, int make_profile )
{
  // number of radioctive particles to emit
  int total_n_emit = params_->getScalar<int>("particles_n_emit_radioactive");

  // are we using r-process heating?
  int use_rproc = grid->use_rprocess;

  // if there's no radiaoctivity, emit nothing and return
  if( radio->do_isotopic_decay_ + use_rproc == 0 ) total_n_emit = 0;
  if (total_n_emit == 0) return;

  // option to scale number of particles by timestep
  if (params_->getScalar<int>("multiply_particles_n_emit_by_dt_over_dtmax"))
  {
    total_n_emit *= dt / params_->getScalar<double>("tstep_max_dt");
  }

  // option to increase # of particles on last iteration of steady state calc
  if (last_iteration_)
  {
    int pumpup = params_->getScalar<int>("particles_last_iter_pump");
    if (pumpup != 0)
    {
      total_n_emit *= pumpup;
      if ((verbose)&&(pumpup!=1))
        std::cout << "# last iteration, increasing emission by factor of " << pumpup << "\n";
    }
  }

  // round off number of emitted packets
  int my_n_emit = floor(total_n_emit/(1.0*MPI_nprocs));
  // and randomize remainder
  double remainder = total_n_emit/(1.0*MPI_nprocs) - my_n_emit;
  if (rangen.uniform() < remainder) my_n_emit += 1;

  // calculate the total decay energy on the grid
  double E_tot = 0;
  double t_fin = t_now_ + dt;

  // loop over zones and get the radioctive energy produced in each zone
  for (int i=0;i<grid->n_zones;i++)
  {
    double vol  = grid->zone_volume(i);
    double E_decay =
      radio->get_total_decay_energy(t_now_, t_fin, grid->z[i].X_gas, use_rproc, grid->z[i].X_rp, make_profile );
    E_decay = E_decay*grid->z[i].rho*vol;
    grid->z[i].L_radio_emit = E_decay/dt;
    E_tot += E_decay;

    zone_emission_cdf_.set_value(i,E_decay);

    if(grid->write_mass_fracs)
    {
      // calculate the composition after radioactive decay
      vector<double> X_now(grid->n_elems);
      X_now = grid->z[i].X_gas;
      if (!omit_composition_decay_){
        radio->decay_composition(t_now_, X_now);
      }
      grid->z[i].X_gas_now = X_now;
    }
  }

  if( E_tot == 0. ){
    if (verbose){
      cout << " * Radioactive energy emitted on grid is 0.\n";
      cout << "   => Check initial mass of parent isotopes\n";
    }
  }
  zone_emission_cdf_.normalize();
  double L_tot = E_tot / dt;
  if (E_tot == 0) return;

  // split up total energy over packets
  double E_packet = E_tot/(1.0*my_n_emit);

  // check that we have enough space to add these particles
  if ((int)particles.size()+my_n_emit > max_total_particles){
    if (verbose) cerr << "# Out of particle space; not adding in" << endl;
    return;
  }

  // determine the zone from which each particle is emitted
  int * n_emit_per_zone = new int[grid->n_zones];
  for( int i=0; i<grid->n_zones; i++ ){
    n_emit_per_zone[i] = 0;
  }
  for( int q=0; q<my_n_emit; q++ )
  {
    int zone_index = zone_emission_cdf_.sample(rangen.uniform());
    n_emit_per_zone[ zone_index ] += 1;
  }

  int is_rproc;
  // emit particles
  for( int i=0; i<grid->n_zones; i++ )
  {
    int n_this_zone = n_emit_per_zone[i];
    if( n_this_zone > 0 )
    {
      double ti = t_now_;
      double tf = grid->t_now+dt;

      // get the zone's emission profile
      radio->set_emission_cdf( ti, tf, grid->z[i].X_gas, use_rproc, grid->z[i].X_rp );
      // loop over particles in this zone and set their properties
      for( int pi=0; pi<n_this_zone; pi++ )
      {
        // time of particle emission
        double t = t_now_ + dt*rangen.uniform();

        double nu_gamma;  // frequency of particle (if gamma-ray) in MeV
        int is_gamma = 1; // this one speaks for itself

        // see if emission is through parameterized r-process decay
        is_rproc = 0;
        if( use_rproc )
        {
          double z1 = rangen.uniform();
          if (z1 < radio->edot_frac_rprocess) {
            is_gamma = 0;  // thermalize r-process energy
            is_rproc = 1; }
        }

        int atom_i;
        if( is_gamma )
        { // here is_gamma = is_not_rprocess
          // isotope creating this particle
          double z12 = rangen.uniform();
          atom_i = radio->emission_cdf_.sample( z12 );
          double z1 = rangen.uniform();
          double z2 = rangen.uniform();
          radio->set_particle_properties( atom_i, is_gamma, nu_gamma, z1, z2 );
        }

        // what if we build the radioactivity profile here,
        // from the particles we're actually emitting?
        if (make_profile) radio->update_profile( i, atom_i, is_rproc, E_packet );

        // create the particle
        if( is_gamma ){
          create_isotropic_particle( i, gammaray, E_packet, nu_gamma, t );
        }
        else{
          create_isotropic_particle( i, photon, E_packet, nu_gamma, t );
        }
      }
    }
  }


  if (verbose) cout << "# E_radioactive = " << E_tot << " ergs; ";
  if (verbose) cout << "L_radioactive = " << L_tot << " ergs/s; ";
  if (verbose) cout << "added " << total_n_emit << " particles ";
  if (verbose) cout << "(" << my_n_emit << " per MPI proc)\n";
  delete [] n_emit_per_zone;
}

void transport::emit_thermal(double dt)
{
  // number of thermal particles to emit
  int total_n_emit = params_->getScalar<int>("particles_n_emit_thermal");
  if (total_n_emit == 0) return;
  int my_n_emit = total_n_emit/(1.0*MPI_nprocs);

  // calculate the total thermal emisison energy on the grid
  double E_tot = 0;
  for (int i=0;i<grid->n_zones;i++)
  {
    double vol  = grid->zone_volume(i);
    //t_emit defined below actually has units of 1/time. This is for comoving frame
   // double t_emit = planck_mean_opac*pc::c;
      //comoving frame emission energy. Note that dt * vol is frame invariant
    double E_zone_emit = grid->z[i].L_thermal*vol*dt * grid->z[i].eps_imc; //pc::a*pow(T_gas,4)*t_emit*dt*vol*grid->z[i].eps_imc;
    // save the comoving frame thermal emission
    // you divide by lab frame volume because this is also divided by lab frame time,
    // and together the vol * dt is frame invariant.
    //grid->z[i].e_emit = E_emit/vol;
    //This needs to come after the line where you set e_emit = E_emit/vol ;
    // you've already accounted for the corresponding effect on the hydro in hydro.cc
    //E_emit += grid->z[i].Sgam;
    E_tot += E_zone_emit;
    zone_emission_cdf_.set_value(i,E_zone_emit);
  }
  zone_emission_cdf_.normalize();

  if (E_tot == 0) return;
  double E_packet = E_tot/(1.0*my_n_emit);

  // emit particles
  for (int q=0;q<my_n_emit;q++)
  {
    int i = zone_emission_cdf_.sample(rangen.uniform());
    double t  = t_now_ + dt*rangen.uniform();
    double nu_gamma = 0.0; // dummy variable for create_isotropic_particle()
    create_isotropic_particle(i,photon,E_packet,nu_gamma,t);
  }

  if (verbose) cout << "# E thermal = " << E_tot << " ergs; ";
  if (verbose) cout << "added " << total_n_emit << " particles ";
  if (verbose) cout << "(" << my_n_emit << " per MPI proc)\n";
}


//------------------------------------------------------------
// A generic heating source, hacked up for now
//------------------------------------------------------------
void transport::emit_heating_source(double dt)
{
  double Ep = 1e52;
  double tp = 3600.0*24.0*20.0;
  double Lheat = Ep/tp/(1 + t_now_/tp)/(1 + t_now_/tp);
  L_core_ = Lheat;
}


//------------------------------------------------------------
// inject particles from a central luminous source
//------------------------------------------------------------
void transport::emit_inner_source(double dt)
{
  // get the emisison properties from lua file
  // this could be set to be a function if we want
  int total_n_emit    = params_->getScalar<int>("core_n_emit");
  if (total_n_emit == 0) return;

  if (last_iteration_)
  {
    int pumpup = params_->getScalar<int>("particles_last_iter_pump");
    if (pumpup != 0) total_n_emit *= pumpup;
    if (verbose) std::cout << "# last iteration, increasing emission by factor of " << pumpup << "\n";
  }
  int n_emit = total_n_emit/(1.0*MPI_nprocs);


  // get current luminosity, if time dependent
  double L_current = params_->getFunction("core_luminosity", t_now_);
  if (L_current != 0) L_core_ = L_current;
  double Ep  = L_core_*dt/n_emit;

  if ((int)particles.size() + n_emit > this->max_total_particles)
    {cerr  << "# Not enough particle space" << endl; return; }

  // inject particles from the source
  for (int i=0;i<n_emit;i++)
  {
    particle p;

    if (r_core_ == 0)
    {
      // central emission
      p.x[0] = 0;
      p.x[1] = 0;
      p.x[2] = 0;
      // emit isotropically in comoving frame
      double mu  = 1 - 2.0*rangen.uniform();
      double phi = 2.0*pc::pi*rangen.uniform();
      double smu = sqrt(1 - mu*mu);
      p.D[0] = smu*cos(phi);
      p.D[1] = smu*sin(phi);
      p.D[2] = mu;
    }
    else
    {
      // pick initial position on photosphere
      double phi_core   = 2*pc::pi*rangen.uniform();
      double cosp_core  = cos(phi_core);
      double sinp_core  = sin(phi_core);
      double cost_core  = 1 - 2.0*rangen.uniform();
      double sint_core  = sqrt(1-cost_core*cost_core);
      // real spatial coordinates
      double a_phot = r_core_ + r_core_*1e-10;
      p.x[0] = a_phot*sint_core*cosp_core;
      p.x[1] = a_phot*sint_core*sinp_core;
      p.x[2] = a_phot*cost_core;

      // pick photon propagation direction wtr to local normal
      double phi_loc = 2*pc::pi*rangen.uniform();
      // choose sqrt(R) to get outward, cos(theta) emission
      double cost_loc  = sqrt(rangen.uniform());
      double sint_loc  = sqrt(1 - cost_loc*cost_loc);
      // local direction vector
      double D_xl = sint_loc*cos(phi_loc);
      double D_yl = sint_loc*sin(phi_loc);
      double D_zl = cost_loc;
      // apply rotation matrix to convert D vector into overall frame
      p.D[0] = cost_core*cosp_core*D_xl-sinp_core*D_yl+sint_core*cosp_core*D_zl;
      p.D[1] = cost_core*sinp_core*D_xl+cosp_core*D_yl+sint_core*sinp_core*D_zl;
      p.D[2] = -sint_core*D_xl+cost_core*D_zl;
    }

    p.x_interact[0] = p.x[0];
    p.x_interact[1] = p.x[1];
    p.x_interact[2] = p.x[2];

    // set energy of packet
    p.e = Ep;

    // get emission frequency
    if (core_frequency_ > 0)
    {
      // constant single frequency emission
      p.nu = core_frequency_;
    }
    else
    {
      // sample frequency from blackbody
      int inu = core_emission_spectrum_.sample(rangen.uniform());
      p.nu = nu_grid_.sample(inu,rangen.uniform());
      p.e  /= emissivity_weight_[inu];
      // straight bin emission
      //int ilam = rangen.uniform()*nu_grid_.size();
      //p.e *= core_emis.get_value(ilam)*nu_grid_.size();
    }

    // get index of current zone
    p.ind = grid->get_zone(p.x);

    // set polarization vector to unpolarized
    p.I[0] = 0.5;
    p.I[1] = 0.5;
    p.I[2] = 0;
    p.I[3] = 0;

    // lorentz transform from the comoving to lab frame
    transform_comoving_to_lab(&p);

    // set time to current
    p.t  = t_now_ + rangen.uniform()*dt;

    // set type to photon
    p.type = photon;

    // add to particle vector
    #pragma omp critical
    particles.push_back(p);
  }

  if (verbose)
    printf("# L_core = %e; emitted %d particles (%d per proc)\n",L_core_,total_n_emit,n_emit);
}


//------------------------------------------------------------
// inject particles from point source
//------------------------------------------------------------
void transport::emit_from_pointsources(double dt)
{
  if (!use_pointsources_) return;

  // get the emisison properties from lua file
  // this could be set to be a function if we want
  int total_n_emit    = params_->getScalar<int>("particles_n_emit_pointsources");
  if (total_n_emit == 0) return;
  int n_emit = total_n_emit/(1.0*MPI_nprocs);

  if ((int)particles.size() + n_emit > this->max_total_particles)
    {cerr << "# Not enough particle space" << endl; return; }

  double Ep  = pointsources_L_tot_*dt/n_emit;

  // inject particles from the source
  for (int i=0;i<n_emit;i++)
  {
    particle p;

    // pick your pointsource to emit from
    int ind = pointsource_emission_cdf_.sample(rangen.uniform());

    p.x[0] = pointsource_x_[ind];
    p.x[1] = pointsource_y_[ind];
    p.x[2] = pointsource_z_[ind];

    p.x_interact[0] = p.x[0];
    p.x_interact[1] = p.x[1];
    p.x_interact[2] = p.x[2];

    // emit isotropically in comoving frame
    double mu  = 1 - 2.0*rangen.uniform();
    double phi = 2.0*pc::pi*rangen.uniform();
    double smu = sqrt(1 - mu*mu);
    p.D[0] = smu*cos(phi);
    p.D[1] = smu*sin(phi);
    p.D[2] = mu;

    // set energy of packet
    p.e = Ep;

    // sample frequency
    int inu = pointsource_emission_spectrum_.sample(rangen.uniform());
    p.nu = nu_grid_.sample(inu,rangen.uniform());

    // get index of current zone
    p.ind = grid->get_zone(p.x);

    // set polarization vector to unpolarized
    p.I[0] = 0.5;
    p.I[1] = 0.5;
    p.I[2] = 0;
    p.I[3] = 0;

    // lorentz transform from the comoving to lab frame
    transform_comoving_to_lab(&p);

    // set time to current
    p.t  = t_now_ + rangen.uniform()*dt;

    // set type to photon
    p.type = photon;

    // add to particle vector
    #pragma omp critical
    particles.push_back(p);
  }

  if (verbose)
    printf("# pointsource = %e; emitted %d particles (%d per proc)\n",pointsources_L_tot_,total_n_emit,n_emit);
}
