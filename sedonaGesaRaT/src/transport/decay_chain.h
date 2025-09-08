#ifndef _DECAYCHAIN_H
#define _DECAYCHAIN_H

#include <vector>
#include <string>
#include "cdf_array.h"

// Decay chain class
// The system of decay equations was implemented based on the following reference:
// Algebraic approach to the radioactive decay equations, L. Moral and A. F. Pacheco, Am. J. Phys, 71, 684 (2003)
class decay_chain
{
public:

  // number of nuclei in the decay chain, including the stable daughter at the end
  int num_nuclei;

  int parent_Z; // Z of the parent of the decay chain
  int parent_A; // A of the parent of the decay chain

  std::vector<int> chain_Z; // Z of the decay chain nuclei (length = num_nuclei)
  std::vector<int> chain_A; // A of the decay chain nuclei (length = num_nuclei)
  std::vector<double> lambda; // decay constants in [s^{-1}] (length = num_nuclei, with lambda[last]=0 since the stable daughter does not decay)

  std::vector<double> decay_E; // vector of total decay energy emitted from the decay chain nuclei in gamma-rays, X_rays, and positrons, in [ergs] (length = num_nuclei, with decay_E[last]=0 since the stable daughter does not decay)
  std::vector<double> f_lepton_energy; // the fraction of gamma energy of the decay chain nuclei that is emitted in leptons and X-rays (length = num_nuclei, with f_lepton_energy[last]=0 by convention since the stable daughter does not decay)

  std::vector<int> num_gammas; // the number of distinct gammas in the gamma spectrum of the decay chain nuclei (length = num_nuclei-1, since the stable daughter does not decay)

  std::vector< std::vector<double> > gamma_energies; // vector of vectors of gamma ray energies (in [MeV]) of the decay chain nuclei (entry i corresponds to nucleus[i] and has length n_gammas[i])
  // vector< vector<double> > gamma_intensities; // vector of vectors of gamma ray intensities of the decay chain nuclei (entry i corresponds to nucleus[i] and has length n_gammas[i])
  std::vector< cdf_array<double> > gammaray_cdfs_; // vector of vectors of weighter gamma ray energies (in [MeV]) of the decay chain nuclei (entry i corresponds to nucleus[i] and has length n_gammas[i])

  // The following 2 matrices are lower triangular matrices and are time-independent
  // They are needed later to calculate the composition at a given time t, and the number of decays and the decay energy emitted in a time interval t_1 < t < t_2
  std::vector< std::vector<double> > S;
  std::vector< std::vector<double> > T;

  // Default constructor
  decay_chain();

  // This initializes the decay chain object
  // Inputs: the nuclear data file name
  //         the Z and A of the parent of the decay chain
  //         the maximum half life value (in [s]) that determines what nuclei to include in the decay chain
  // Outputs: 1 if the initialization is successful, -1 if it failed to find a dataset in the nuclear data file
  int init(std::string file_name, int parent_Z_val, int parent_A_val, double half_life_val_max);

  // This checks if the nucleus Z.A is in the decay chain
  // Output: returns 1 if Z.A is in the decay chain, and returns 0 if it isn't
  int includes_isotope(int Z, int A);

  // This initializes the S and T matrices
  int initialize_time_independent_matrices();

  // This calculates the matrix needed to evolve the composition from time=0 to time=t, where time is in [s]
  // This a lower triangular matrix and is time-dependent
  // Inputs: the time t in [s]
  // Outputs: a lower triangular matrix (the upper triangular part is not defined) that is dimensionless
  std::vector< std::vector<double> > get_Xcomp_matrix(double);

  // This calculates the matrix needed to determine the instantaneous decay energy rate (in [ergs/s]) at time t, where time is in [s]
  // This a lower triangular matrix and is time-dependent
  // Inputs: the time t in [s]
  // Outputs: a lower triangular matrix (the upper triangular part is not defined) with units [ergs/s]
  std::vector< std::vector<double> > get_Lemit_matrix(double t);

  // This calculates the matrix needed to determine the number of nuclei that decay in the time interval t_1 < t < t_2, where time is in [s]
  // This a lower triangular matrix and is time-dependent
  // Inputs: the times t1 and t2 in [s]
  // Outputs: a lower triangular matrix (the upper triangular part is not defined) that is dimensionless
  std::vector< std::vector<double> > get_deltaN_matrix(double t1, double t2);

  // This calculates the matrix needed to determine the decay energy (in [ergs]) emitted in the time interval t_1 < t < t_2, where time is in [s]
  // This a lower triangular matrix and is time-dependent
  // Inputs: the times t1 and t2 in [s]
  // Outputs: a lower triangular matrix (the upper triangular part is not defined) with units [ergs]
  std::vector< std::vector<double> > get_Eemit_matrix(double t1, double t2);

  // This prints the information about the decay chains in the simulation to output
  void print_chain_summary(); 

};


#endif
