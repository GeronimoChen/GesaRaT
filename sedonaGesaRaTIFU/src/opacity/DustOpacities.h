#ifndef DUST_OPACITIES_H
#define DUST_OPACITIES_H

#include "locate_array.h"
#include <iostream>

//----------------------------------------------------
// Class to read in wavelength dependent dust opacities
// And return cross-sections
//----------------------------------------------------
class DustOpacities
{

 private:

  int n_pts_;
  locate_array nu_;              // frequency grid
  std::vector<double> sigma_sc_; // scattering cross-sections
  std::vector<double> sigma_ab_; // absorption cross-sections
  std::vector<double> cos_sq_;   // cosine squared of scattering

  double dust_mass_fraction_; // mass fraction of dust 
  const double standard_dust_mass_fraction_ = 0.01;

  // precomputed opacities on a grid
  std::vector<double> sigma_ab_stored_;
  std::vector<double> sigma_sc_stored_;

public:

  DustOpacities()
  {
    n_pts_ = 0;
    dust_mass_fraction_ = 0.01;
  }

  DustOpacities(std::string fname)
  {
     init(fname);
  }

  //----------------------------------------------------
  // Read in data from a filename named fname
  //----------------------------------------------------
  void init(std::string fname)
  {

    double a,b,c,d;

    // read off header
    FILE *fin = fopen(fname.c_str(),"r");
    char junk[1000];
    fscanf(fin, "%[^\n]", junk);

    // read number of lines
    n_pts_ = 0;
    while (!feof(fin))
    {
      fscanf(fin,"%lf %lf %lf %lf\n",&a,&b,&c,&d);
      n_pts_++;
    }
    fclose(fin);

    // allocate memory
    sigma_ab_.resize(n_pts_);
    sigma_sc_.resize(n_pts_);
    cos_sq_.resize(n_pts_);
    nu_.init(n_pts_);

    // modify for different mass fraction
    double fac = 1;
    if (dust_mass_fraction_ > 0)
      fac = dust_mass_fraction_/standard_dust_mass_fraction_;

    // read again
    fin = fopen(fname.c_str(),"r");
    fscanf(fin, "%[^\n]", junk);
    for (int i=0;i<n_pts_;i++)
    {
      fscanf(fin,"%lf %lf %lf %lf\n",&a,&b,&c,&d);
      nu_[i] = a;
      sigma_ab_[i] = b*fac;
      sigma_sc_[i] = c*fac;
      cos_sq_[i]   = d;
    }
    fclose(fin);
  }

 //-----------------------------------------------------------
 // initialize by reading dust file (using previous
 // init function) and precomputing cross-sections on the
 // passed frequency grid
  //-----------------------------------------------------------
  void init(std::string fname,locate_array ngrid)
  {
    init(fname);
    precompute_opacities(ngrid);
  }

  void init(std::string fname,locate_array ngrid, double mass_fraction)
  {
    dust_mass_fraction_ = mass_fraction;
    init(fname);
    precompute_opacities(ngrid);
  }

  //-----------------------------------------------------------
  // Compute and store dust-cross sections on passed frequency grid
  //----------------------------------------------------------
  void precompute_opacities
  (locate_array nu_grid)
  {
    int ng = nu_grid.size();
    sigma_ab_stored_.resize(ng);
    sigma_sc_stored_.resize(ng);
    for (int i=0;i<ng;i++)
    {
      sigma_ab_stored_[i] = get_sigma_abs(nu_grid.center(i));
      sigma_sc_stored_[i] = get_sigma_sc(nu_grid.center(i));
    }
  }

  void print()
  {
    for (int i=1;i<n_pts_;i++)
      printf("%12.4e %12.4e %12.4e %12.4f\n",nu_[i],sigma_ab_[i],sigma_sc_[i],cos_sq_[i]);
  }

  //----------------------------------------------------
  // return cross-section by interpolating value
  // at a passed frequency n
  //----------------------------------------------------
  double get_sigma_abs(double n)
  {
    return nu_.value_at(n,sigma_ab_);
  }
  double get_sigma_sc(double n)
  {
    return nu_.value_at(n,sigma_sc_);
  }

  //----------------------------------------------------
  // return cross-section at a bin indexed at i
  // Assumes cross-sections have been precomputed
  // on a binned frequency grid
  //----------------------------------------------------
  double get_stored_sigma_abs(int i)
  {
    return sigma_ab_stored_[i];
  }

  double get_stored_sigma_sc(int i)
  {
    return sigma_sc_stored_[i];
  }

  double cos_sq(double n)
  {
    return nu_.value_at(n,cos_sq_);
  }
};


#endif
