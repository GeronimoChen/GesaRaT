#include <math.h>
#include <gsl/gsl_rng.h>
#include <cassert>
#include "transport.h"
#include "physical_constants.h"

namespace pc = physical_constants;

//------------------------------------------------------------
// General function to simulate scattering (or effective scattering)
// Determines the physics to do and calls appropriate function
// Takes and modifies the particle p
// eps = probability for absorption
//------------------------------------------------------------
ParticleFate transport::do_scatter(particle *p, double eps)
{
  zone *zone = &(grid->z[p->ind]);
  ParticleFate fate = moving;

  // Update position of last interaction
  p->x_interact[0] = p->x[0];
  p->x_interact[1] = p->x[1];
  p->x_interact[2] = p->x[2];

  // do photon interaction physics
  if (p->type == photon)
  {
    // see if scattered
    if (rangen.uniform() > eps)
    {
      if (compton_scatter_photons_)
        compton_scatter_photon(p);
      else if (use_polarization_)
        polarized_electron_scatter(p);
      else
        isotropic_scatter(p,0);
    }
    else
    {
      // check for effective scattering
      double z2 = rangen.uniform();
      // enforced radiative equilibrium always effective scatters
      if ((z2 > zone->eps_imc)||(radiative_eq))
        isotropic_scatter(p,1);
      else fate = absorbed;
    }
  }

  // gamma ray interaction physics
  if (p->type == gammaray)
  {
    // see if scattered
    if (rangen.uniform() > eps) compton_scatter_gammaray(p);
    // or if absorbed, turn it into a photon
    else
    {
      grid->z[p->ind].L_radio_dep += p->e;
      p->type = photon;
      // isotropic emission in comoving frame
      double mu  = 1 - 2.0*rangen.uniform();
      double phi = 2.0*pc::pi*rangen.uniform();
      double smu = sqrt(1 - mu*mu);
      p->D[0] = smu*cos(phi);
      p->D[1] = smu*sin(phi);
      p->D[2] = mu;
      sample_photon_frequency(p);

      // lorentz transform back to lab frame
      transform_comoving_to_lab(p);
      // debug - didn't put in transform in
    }
  }
  return fate;

}


//------------------------------------------------------------
// Simple physics of an isotropic scattering
// (or effective scatter if redist=1)
//
// Inputs:
//    p: pointer to particle. Properties will be modified
//    redist: whether to modify frequency in scatter
//            =0 --> no modification (coherent scattter)
//            =1 --> resample frequency from local emissivity
//------------------------------------------------------------
void transport::isotropic_scatter(particle *p, int redist)
{
  double V[3], dvds;
  grid->get_velocity(p->ind,p->x,p->D,V,&dvds);

  // local velocity vector
  double vdotD  = V[0]*p->D[0] + V[1]*p->D[1] + V[2]*p->D[2];
  double beta2 = (V[0]*V[0] + V[1]*V[1] + V[2]*V[2])/pc::c/pc::c;
  double gamma = 1.0/sqrt(1 - beta2);
  double dshift_in  = gamma*(1 - vdotD/pc::c);

  // transform quantities into comoving frame
  p->e  = p->e*dshift_in;
  p->nu = p->nu*dshift_in;

  // sample new direction by rejection method
  double D_new[3];

  // choose new isotropic direction in comoving frame
  double mu  = 1 - 2.0*rangen.uniform();// gesa marks here: make sure this rangen.uniform is not a perfect zero
  double phi = 2.0*pc::pi*rangen.uniform();
  double smu = sqrt(1 - mu*mu);// gesa mark here: if mu is perfect one, then smu could be sqrt(0)=0 or sqrt(-0)=nan, therefore gsl_rng_uniform_pos function is needed. 
  D_new[0] = smu*cos(phi);
  D_new[1] = smu*sin(phi);
  D_new[2] = mu;

  // choose new wavelength if redistributed
  if (redist) sample_photon_frequency(p);

  // outgoing velocity vector
  for (int i=0;i<3;i++) V[i] = -1*V[i];

  // doppler shifts outgoing
  double vdp = (D_new[0]*V[0] + D_new[1]*V[1] + D_new[2]*V[2]);
  double vd_out = gamma*(1 - vdp/pc::c);

  // transformation of direction vector back into lab frame
  p->D[0] = 1.0/vd_out*(D_new[0] - gamma*V[0]/pc::c*(1 - gamma*vdp/pc::c/(gamma+1)));
  p->D[1] = 1.0/vd_out*(D_new[1] - gamma*V[1]/pc::c*(1 - gamma*vdp/pc::c/(gamma+1)));
  p->D[2] = 1.0/vd_out*(D_new[2] - gamma*V[2]/pc::c*(1 - gamma*vdp/pc::c/(gamma+1)));
  double norm = sqrt(p->D[0]*p->D[0] + p->D[1]*p->D[1] + p->D[2]*p->D[2]);
  p->D[0] = p->D[0]/norm;
  p->D[1] = p->D[1]/norm;
  p->D[2] = p->D[2]/norm;
  // gesa correction: the scattered light from spectral lines should be unpolarized. 
  p->I[0]=0.5;
  p->I[1]=0.5;
  p->I[2]=0;
  p->I[3]=0;
  // transformation of energy/wavelength into lab frame
  p->e  = p->e*vd_out;
  p->nu = p->nu*vd_out;
}



//------------------------------------------------------------
// Physics of compton scattering for photons of arbitrary energies.
// Accounts for thermal velocity of electrons (sampled from either
// maxwell-boltzmann or maxwell-juttner, depending on settings.
//
// Inputs:
//   p = pointer to photon (will be modified in scattering)
//------------------------------------------------------------
void transport::compton_scatter_photon(particle *p)
{
  //gesa: sorry no ebt option for this scattering function up to now
  assert(p->ind >= 0);

  double E_initial = p->e;

  transform_lab_to_comoving(p);

  zone *zone = &(grid->z[p->ind]);

  // Find random thermal electron velocity
  double v_sc[3];

  if(zone->T_gas < maxwell_juttner_threshold_)
  {
    sample_MB_vector(zone->T_gas, v_sc, p->D);
  }
  else
  {
    sample_MJ_vector(zone->T_gas, v_sc, p);
  }

  //Transform into rest frame of electon
  double v_tot = sqrt(v_sc[0] * v_sc[0] + v_sc[1] * v_sc[1] + v_sc[2] * v_sc[2]);
  double beta   = v_tot/pc::c;
  double gamma  = 1.0/sqrt(1 - beta*beta);
  double vdd = (v_sc[0] * p->D[0] + v_sc[1] * p->D[1] + v_sc[2] * p->D[2] );

  double dshift_into_scatterer = gamma * (1. - vdd/pc::c); // this is simplified since we defined beta and gamma based on the parallel velocity component

  // transform the 0th component (energy and frequency)
  p->e  *= dshift_into_scatterer;
  p->nu *= dshift_into_scatterer;

  // transform the 1-3 components (direction)
  // See Mihalas & Mihalas eq 89.8
  p->D[0] = 1.0/dshift_into_scatterer * (p->D[0] - gamma*v_sc[0]/pc::c * (1. - gamma*vdd/pc::c/(gamma+1)) );
  p->D[1] = 1.0/dshift_into_scatterer * (p->D[1] - gamma*v_sc[1]/pc::c * (1. - gamma*vdd/pc::c/(gamma+1)) );
  p->D[2] = 1.0/dshift_into_scatterer * (p->D[2] - gamma*v_sc[2]/pc::c * (1. - gamma*vdd/pc::c/(gamma+1)) );


  // sample new direction by rejection method
  double E_ratio;
  double D_new[3];

  while (true)
  {
    // isotropic new direction
    double mu  = 1. - 2.0*rangen.uniform();
    double phi = 2.0*pc::pi*rangen.uniform();
    double smu = sqrt(1. - mu*mu);
    D_new[0] = smu*cos(phi);
    D_new[1] = smu*sin(phi);
    D_new[2] = mu;

    // angle between old and new directions
    double cost = p->D[0]*D_new[0] + p->D[1]*D_new[1] + p->D[2]*D_new[2];
    // new energy ratio (E_new/E_old) at this angle (assuming lambda in MeV)
    E_ratio = 1./(1. + pc::h * p->nu / (pc::m_e_MeV * pc:: Mev_to_ergs)*(1. - cost));
    // klein-nishina differential cross-section
    double diff_cs = 0.5*(E_ratio*E_ratio*(1./E_ratio + E_ratio - 1. + cost*cost));
    // see if this scatter angle OK
    if (rangen.uniform() < diff_cs) break;
  }

  // new frequency
  p->nu = p->nu * E_ratio;
  p->e = p->e * E_ratio;

  //Transform out of rest frame of electon into comoving frame
  // shift back to comoving frame
  for (int i=0;i<3;i++) v_sc[i] = -1.*v_sc[i];
  vdd = (v_sc[0] * D_new[0] + v_sc[1] * D_new[1] + v_sc[2] * D_new[2] );

  double dshift_out_scatterer = gamma * (1. - vdd/pc::c);

  // transform the 0th component (energy and frequency)
  p->e  *= dshift_out_scatterer;
  p->nu *= dshift_out_scatterer;

  // transform the 1-3 components (direction)
  // See Mihalas & Mihalas eq 89.8
  p->D[0] = 1.0/dshift_out_scatterer * (D_new[0] - gamma*v_sc[0]/pc::c * (1. - gamma*vdd/pc::c/(gamma+1)) );
  p->D[1] = 1.0/dshift_out_scatterer * (D_new[1] - gamma*v_sc[1]/pc::c * (1. - gamma*vdd/pc::c/(gamma+1)) );
  p->D[2] = 1.0/dshift_out_scatterer * (D_new[2] - gamma*v_sc[2]/pc::c * (1. - gamma*vdd/pc::c/(gamma+1)) );

  // lorentz transform back to lab frame
  transform_comoving_to_lab(p);

  double E_final = p->e;

}


//------------------------------------------------------------
// Physics of compton scattering for gamma-rays (from radioactivity)
// Does not account for thermal velocity of electrons
// If gamma-ray is absorbed the energy will be re-emitted as a photon
//
// Inputs:
//   p = pointer to gamma-ray (will be modified in scattering)
//------------------------------------------------------------
void transport::compton_scatter_gammaray(particle *p)
{
  assert(p->ind >= 0);

  transform_lab_to_comoving(p);

  // sample new direction by rejection method
  double E_ratio;
  double D_new[3];
  while (true)
  {
    // isotropic new direction
    double mu  = 1 - 2.0*rangen.uniform();
    double phi = 2.0*pc::pi*rangen.uniform();
    double smu = sqrt(1 - mu*mu);
    D_new[0] = smu*cos(phi);
    D_new[1] = smu*sin(phi);
    D_new[2] = mu;

    // angle between old and new directions
    double cost = p->D[0]*D_new[0] + p->D[1]*D_new[1] + p->D[2]*D_new[2];
    // new energy ratio (E_new/E_old) at this angle (assuming lambda in MeV)
    E_ratio = 1/(1 + p->nu/pc::m_e_MeV*(1 - cost));
    // klein-nishina differential cross-section
    double diff_cs = 0.5*(E_ratio*E_ratio*(1/E_ratio + E_ratio - 1 + cost*cost));
    // see if this scatter angle OK
    if (rangen.uniform() < diff_cs) break;
  }

  // new frequency
  p->nu = p->nu*E_ratio;

  // add in gamma-ray energy deposition
  //if (p->type == gammaray) grid->z[p->ind].L_radio_dep += p->e*(1 - E_ratio);

  // sample whether we stay alive, if not become a photon
  if (rangen.uniform() > E_ratio)
  {
    grid->z[p->ind].L_radio_dep += p->e;
    p->type = photon;
    // isotropic emission in comoving frame
    double mu  = 1 - 2.0*rangen.uniform();
    double phi = 2.0*pc::pi*rangen.uniform();
    double smu = sqrt(1 - mu*mu);
    D_new[0] = smu*cos(phi);
    D_new[1] = smu*sin(phi);
    D_new[2] = mu;
    sample_photon_frequency(p);
  }

  // set new direction
  p->D[0] = D_new[0];
  p->D[1] = D_new[1];
  p->D[2] = D_new[2];

  // lorentz transform back to lab frame
  transform_comoving_to_lab(p);
}

void transport::polarized_electron_scatter(particle *p)
{
  // Lorentz transform to dshift_lab_to_comoving frame
  transform_lab_to_comoving(p);

  // incoming angles
  double cos_theta_in = p->D[2];
  double sin_theta_in = sqrt(1 - p->D[2]*p->D[2]);
  double phi_in =  atan2(p->D[1],p->D[0]);
  if (phi_in < 0)
    phi_in += 2*pc::pi;
  // save incoming intensity
  double I_in[4];
  I_in[0] = p->I[0];
  I_in[1] = p->I[1];
  I_in[2] = p->I[2];
  I_in[3] = p->I[3];

  // sample outgoing direction
  double ll,rl,lr,rr;
  double cos_theta,phi,sin_theta;
  while (1)
  {
    // pick random photon propogation direction angles
    cos_theta = 1 - 2.0*rangen.uniform();// gesa marks here: also check this rangen.uniform will not make a perfect zero
    phi = 2.0*pc::pi*rangen.uniform();
    sin_theta = sqrt(1 - cos_theta*cos_theta);// gesa marks here: if the previous rangen.uniform is a perfect zero, then this could return a sqrt(0)=0 or sqrt(-0)=nan
    double cos_delta = cos(phi_in - phi);
    double sin_delta = sin(phi_in - phi);
    // matrix elements from chandra's book "Radiation Transfer"
    ll =  sin_theta*sin_theta_in + cos_theta*cos_theta_in*cos_delta;
    rl =  cos_theta*sin_delta;
    lr = -cos_theta_in*sin_delta;
    rr =  cos_delta;
    // calculate new total I
    p->I[0] = 1.5*(ll*ll*I_in[0] + rl*rl*I_in[1] + ll*rl*I_in[2]);
    p->I[1] = 1.5*(lr*lr*I_in[0] + rr*rr*I_in[1] + lr*rr*I_in[2]);
    // see if this I is within value
    double y = 1.5*rangen.uniform();
    if (p->I[0]+p->I[1] > y) break;
  }
  // now re-calculate polarization vector, normalized to I = 1
  double norm = 1.0/(p->I[0] + p->I[1]);
  p->I[0] = p->I[0]*norm;
  p->I[1] = p->I[1]*norm;
  p->I[2] = 1.5*norm*(2.0*ll*lr*I_in[0] + 2.0*rr*rl*I_in[1] + (ll*rr + rl*lr)*I_in[2]);
  p->I[3] = 1.5*norm*(ll*rr - rl*lr)*I_in[3];
  // set new direction angles
  p->D[0] = sin_theta*cos(phi);
  p->D[1] = sin_theta*sin(phi);
  p->D[2] = cos_theta;

  // lorentz transform back to lab frame
  transform_comoving_to_lab(p);
}

//------------------------------------------------------------
// Calculate the the Klein-Nishina correction to
// electron scattering cross-section
// sigma = 2π * r_e^2 * sigma_hat(x)
//------------------------------------------------------------
inline double transport::sigma_hat(double x)
{
  if(x <= 1e-4)
  {
    return 4./3.;
  }
  else
  {
    return ((1. - 4./x - 8./(x*x)) * log(1. + x) + 0.5 + 8./x - 0.5/(1. + 2.*x + x*x)) / x;
  }
}


//------------------------------------------------------------
// Sample the velocity vector of a scattering assuming a
// Maxwell-Boltzmann distribution.
// Note: may return velocities > c which cause errors in
// high temperature regime. Use MJ distribution instead.
//
//  Inputs:
//      T = temperature of gas
//      v_e = 3 component array giving velocity components of scatterer
//      p_d = unit direction vector of photon
//------------------------------------------------------------

void transport::sample_MB_vector(double T, double* v_e, double* p_d)
{

  while (true)
  {
    // if you prefer, you could also rejection sample to get v_tot.

    double v_tot = sqrt(2. * pc::k * T /pc::m_e) * mb_dv * (mb_cdf_.sample(rangen.uniform()) + rangen.uniform() );

    double mu  = 1. - 2.0*rangen.uniform();
    double phi = 2.0*pc::pi*rangen.uniform();
    double smu = sqrt(1 - mu*mu);
    double ed0 = smu*cos(phi);
    double ed1 = smu*sin(phi);
    double ed2 = mu;

    double omega = ed0 * p_d[0] + ed1 * p_d[1] + ed2 * p_d[2];

    // To handle the high-frequency case, we need:
    // double gamma = 1. / sqrt(1. - (v_tot*v_tot/pc::c/pc::c));
    // double x = 2.*pc::h*p->nu / (pc::m_e*pc::c*pc::c) * gamma * (1. - omega * v_tot/pc::c);
    // And then need to replace the 0.5 below with: 0.375 * sigma_hat(x)

    // could tighten this bound if you think you know how small v_tot/C will be
    // this is crucial. The high-energy case is more complicated, see the discussion at the top of
    // pdf page 135 (journal page 323) of the Pozdnyakov 1983 paper, which references a formula for
    // sigma-hat four pages earlier
    if (rangen.uniform() < 0.5 * (1. - omega * v_tot/pc::c))
    {

      v_e[0] = v_tot * ed0;
      v_e[1] = v_tot * ed1;
      v_e[2] = v_tot * ed2;
      return;
    }
  }
}

//------------------------------------------------------------
// Sample the velocity vector of a scattering assuming a
// Maxwell-Juttner distribution (relativistic)
//
//  Inputs:
//      T = temperature of gas
//      v_e = 3 component array giving velocity components of scatterer
//      p = particle pointer
//------------------------------------------------------------

void transport::sample_MJ_vector(double T, double* v_e, particle* p)
{
  while(true)
  {
    double gamma = sample_MJ_lorfact(T);
    double v_tot = pc::c * sqrt(1. - 1./(gamma*gamma));

    double mu  = 1. - 2.*rangen.uniform();
    double phi = 2.*pc::pi*rangen.uniform();
    double smu = sqrt(1. - mu*mu);
    double ed0 = smu*cos(phi);
    double ed1 = smu*sin(phi);
    double ed2 = mu;

    double omega = ed0 * p->D[0] + ed1 * p->D[1] + ed2 * p->D[2];
    double x = 2.*pc::h*p->nu / (pc::m_e*pc::c*pc::c) * gamma * (1. - omega * v_tot/pc::c);

    // See the discussion at the top of pdf page 135 (journal page 323) of the Pozdnyakov 1983 paper, which
    // references a formula for sigma-hat four pages earlier
    if(rangen.uniform() < 0.375 * sigma_hat(x) * (1. - omega * v_tot/pc::c))
    {
      v_e[0] = v_tot * ed0;
      v_e[1] = v_tot * ed1;
      v_e[2] = v_tot * ed2;
      return;
    }
  }
}

//------------------------------------------------------------
// Helper function for sampline Maxwell-Juttner distribution
//------------------------------------------------------------
double transport::sample_MJ_lorfact(double T)
{
  // Dimensionless temperature
  double theta = pc::k * T / (pc::m_e * pc::c * pc::c);

  // Probability of sampling from each χ^2 distribution
  double pi[4];
  pi[0] = 0.44311346272637897;
  pi[1] = 0.3535533905932738 * sqrt(theta);
  pi[2] = 0.6646701940895685 * theta;
  pi[3] = 0.7071067811865476 * theta * sqrt(theta);

  double s3 = pi[0] + pi[1] + pi[2] + pi[3];
  pi[0] /= s3;
  pi[1] /= s3;
  pi[2] /= s3;
  pi[3] /= s3;

  double xi, cumul_prob, y, h3;

  while(true)
  {
    // Sample weighted sum of χ^2 distributions
    xi = rangen.uniform();
    cumul_prob = 0.;
    y = -1.;
    for(int k = 3; k <= 6; k++)
    {
      if(xi <= (cumul_prob + pi[k-3]))
      {
        y = sqrt(rangen.chisq(k) / 2.);
        break;
      }
      else
      {
        cumul_prob += pi[k-3];
      }
    }
    if(y < 0.)
    {
      y = sqrt(rangen.chisq(6) / 2.);
    }

    // Use rejection method to finalize y-value
    xi = rangen.uniform();
    h3 = sqrt(1. + 0.5*theta*y*y) / (1. + y*sqrt(0.5*theta));
    if(xi <= h3)
    {
      // Return Lorentz factor
      return theta*y*y + 1.;
    }
  }
}


//------------------------------------------------------------
// Physics of resonant line scattering
// Accounts for thermal velocity of ion
// Assumes scattering is isotropic and coherent in rest
//    frame of the ion
//
// Inputs:
//   p = pointer to particle
//       direction vector, frequencynecy, energy will be changed
//------------------------------------------------------------
void transport::resonant_line_scatter(particle *p)
{
  // thermal velocity of ion, hard-coded for now
  double v_d = 1e5;
  // voigt profile parameter (hard code dor now)
  double avoigt = 0.1;
  // hard code line rest wavelength for now as lyman alpha
  double nu_0 = 2466346767705861.5;
  double nu_d = nu_0*v_d/pc::c;


  // sample component of ion velocity parallel to photon direction
  // this is sampled in the comoving matter frame
  double xloc = (p->nu - nu_0)/nu_d;
  double u0   = v_d*voigt_profile_.sampleU(xloc,avoigt);

  // core skipping method
  double xcr = 0;
  //if (fabs(p.xloc) < c->x_crit)
  // {
    // check for dust absorption
  //   double Rd =  gsl_rng_uniform(rangen);
  //  if (Rd > c->P_dust) {p.escaped = 2;  return; }
  //  xcr = c->x_crit;
  // }

  // sample components of ion velocity perpindicular to photon
  double R10 = rangen.uniform();
  double R11 = rangen.uniform();
  double u1  = v_d*sqrt(xcr*xcr-1.0*log(1.0-R11))*cos(2*pc::pi*R10);
  double u2  = v_d*sqrt(xcr*xcr-1.0*log(1.0-R11))*sin(2*pc::pi*R10);

  // Get ion velocity in standard coordinate system
  double uvec[3];
  uvec[0] =  u0*p->D[0];
  uvec[1] =  u0*p->D[1];
  uvec[2] =  u0*p->D[2];
  // perpendicular component 1
  uvec[0] +=    u1*p->D[1];
  uvec[1] += -1*u1*p->D[0];
  // perpendicular component 2
  uvec[0] += u2*p->D[0]*p->D[2];
  uvec[1] += u2*p->D[1]*p->D[2];
  uvec[2] += -1*u2*(p->D[0]*p->D[0] + p->D[1]*p->D[1]);

  // Add in velocity of comoving frame
  double v_comoving[3],dvds;
  grid->get_velocity(p->ind,p->x,p->D,v_comoving,&dvds);
  uvec[0] += v_comoving[0];
  uvec[1] += v_comoving[1];
  uvec[2] += v_comoving[2];

  // Doppler shift particle into rest frame of ion
  lorentz_transform_to_vector(p,uvec);

  // choose a new isotropic direction
  double mu  = 1 - 2.0*rangen.uniform();
  double phi = 2.0*pc::pi*rangen.uniform();
  double smu = sqrt(1 - mu*mu);
  p->D[0] = smu*cos(phi);
  p->D[1] = smu*sin(phi);
  p->D[2] = mu;

  // lorentz transform back to lab frame
  lorentz_transform_from_vector(p,uvec);
}

