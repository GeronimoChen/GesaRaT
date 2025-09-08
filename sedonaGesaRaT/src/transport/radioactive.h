#ifndef _RADIOACTIVE_H
#define _RADIOACTIVE_H 

#include <vector>
#include "decay_chain.h"
#include "ParameterReader.h"

class radioactive
{
 
public:
  bool do_isotopic_decay_; // a flag that determines whether or not the code should perform radioactive decay
  int num_decay_chains_; // the number of decay chains
  std::vector<decay_chain> decay_chains_ ; // vector of decay chains (length = num_decay_chains_)
  std::vector<std::vector<double> > decay_chain_energy_fractions_; 
  // vector of vectors giving the map from the array of compositions of the radioactive elements in the decay chains to
  // the array of compositions of all the elements on the grid
  std::vector<std::vector<int> > composition_map_;
  // the inverse of composition_map
  std::vector<std::vector<int> > inverse_composition_map_;
  double edot_frac_rprocess; // the fraction of radioactive energy from r-process
  // cdf_array emission_profile_;
  cdf_array<double> emission_cdf_;
  std::vector<double> radioactive_energy_profile_;
  int num_decays_;
  
  // Default constructor
  radioactive();

  // This initializes the radioactive object
  // Inputs: parameter file
  //         the vector of Z of elements that must be included on the grid
  //         the vector of A of elements that must be included on the grid
  // Outputs: none. The function updates the vectors of required Z and A directly
  void init( ParameterReader*, std::vector<int>&, std::vector<int>& );

  // This gets the list of parent isotopes to use for the decay chain
  // Inputs: the parameter file params
  //         the vector ZList of the Z of the parent isotopes to use
  //         the vector AList of the A of the parent isotopes to use
  // Outputs: none. The function updates the vectors ZList and AList directly
  void get_parent_isotopes( ParameterReader*, std::vector<int>&, std::vector<int>&);

  // This gets the vectors of the Z and A of the nuclei on the grid
  // Inputs: the parameter file params
  //         the vector grid_z of the Z of the elements on the grid
  //         the vector grid_a of the A of the elements on the grid
  // Outputs: 1 if the action was successful, 0 if it wasn't. The vectors grid_z and grid_a are updated directly
  int get_nuclei_on_grid( ParameterReader*, std::vector<int>&, std::vector<int>&);

  // This sets up an array used to store information about the energy generated 
  // by radioactivity on the grid
  void setup_radioactivity_profile( int n_zones, int rproc );

  // This prints the information about the radioactive data in the simulation to output
  void print_radioactive();
  
  // This sets up the composition map, which is the map from the array of compositions of the radioactive elements in the decay chains to
  // the array of compositions of all the elements on the grid, and its inverse
  // Inputs: the vector Z_list of the Z of the elements on the grid
  //         the vector A_list of the A of the elements on the grid
  // Outputs: None. The function initializes composition_map and inverse_composition_map
  void set_up_composition_map( std::vector<int>, std::vector<int> );

  // This prints the composition map, which is the map from the array of compositions of the radioactive elements in the decay chains to
  // the array of compositions of all the elements on the grid, and its inverse
  void print_composition_map();

  // This sets the type (photon or gamma ray) and energy of the particle to be emitted
  // Inputs: the index idx of the nuclide creating the particle
  //         the flag is_gamma the indicates whether or not the particle is a gamma ray
  //         the energy of the particle (particle_energy) in [MeV]
  //         the numbers z1 and z2 (which are between 0 and 1) that are used to determine whether or not the particle is a gamma ray
  // Outputs: none. The function updates is_gamma and particle_energy directly
  void set_particle_properties( int, int&, double&, double, double );

  // This calculates the matrix product of a square, lower triangular matrix and a vector
  // Inputs: the square, lower triangular matrix M
  //         the vector v
  // Outputs: the vector w = M*v
  std::vector<double> square_lower_tri_matrix_multiply( std::vector<std::vector<double> > M, std::vector<double> v );

  //  double rprocess_heating_rate(double t, double *gfrac);
  double rprocess_heating_rate( double );

  // This updates the composition, which changes due to radioactive decay
  // Inputs: the time t in [s] at which to return the composition
  //         (the address of) the initial composition X_comp (in dimensionless units of (mass of nuclide) / (total mass of all nuclides) ) at time t = 0
  // Outputs: none. The function updates the composition directly
  void decay_composition(double t, std::vector<double> &X_comp);

  // This calculates the vector of decay energies (in [ergs/g]) emitted in the time interval t_1 < t < t_2, where time is in [s]
  // Inputs: the times t1 and t2 in [s]
  //         the initial composition X_comp (in dimensionless units of (mass of nuclide) / (total mass of all nuclides) ) at time t = 0
  // Outputs: the vector of decay energies of all nuclei in all decay chains (in [ergs/g])
  std::vector<double> get_decay_energy_vector( double t1, double t2, std::vector<double> X_comp );

  // This constructs the cdf array, which determines the emission profile in a given zone
  // Inputs: the times t1 and t2 in [s]
  //         the initial composition X_comp (in dimensionless units of (mass of nuclide) / (total mass of all nuclides) ) at time t = 0
  //         the flag use_rproc that determines whether or not to include r-process heating
  //         the initial composition X_rp (in dimensionless units of (mass of nuclide) / (total mass of all nuclides) ) of r-process nuclei at time t = 0
  // Outputs: none. The function sets the object emission_cdf_
  void set_emission_cdf( double t1, double t2, std::vector<double> X_comp, int use_rproc, double X_rp);

  // This calculates the total decay energy (in [ergs/g]) emitted in the time interval t_1 < t < t_2, where time is in [s]
  // Inputs: the times t1 and t2 in [s]
  //         the initial composition X_comp (in dimensionless units of (mass of nuclide) / (total mass of all nuclides) ) at time t = 0
  //         the flag use_rproc that determines whether or not to include r-process heating
  //         the initial composition X_rp (in dimensionless units of (mass of nuclide) / (total mass of all nuclides) ) of r-process nuclei at time t = 0
  // Outputs: the total decay energy (in [ergs/g])
  double get_total_decay_energy( double t1, double t2, std::vector<double> X_comp, int use_rproc, double X_rp, int make_profile );


  // Inputs: the time t in [s]
  //         the initial composition X_comp (in dimensionless units of (mass of nuclide) / (total mass of all nuclides) ) at time t = 0
  // Outputs: the vector of decay energy rates of all nuclei in all decay chains (in [ergs/g/s])
  std::vector<double> get_decay_energy_rate_vector( double t, std::vector<double> X_comp );

  // This calculates the total decay energy rate (in [ergs/g/s]) emitted instantaneously at time t in [s]
  // Inputs: the time t in [s]
  //         the initial composition X_comp (in dimensionless units of (mass of nuclide) / (total mass of all nuclides) ) at time t = 0
  //         the flag use_rproc that determines whether or not to include r-process heating
  //         the initial composition X_rp (in dimensionless units of (mass of nuclide) / (total mass of all nuclides) ) of r-process nuclei at time t = 0
  // Outputs: the total decay energy rate (in [ergs/g/s])
  double get_total_decay_energy_rate( double t, std::vector<double> X_comp, int use_rproc, double X_rp );
  
  int get_radio_index( int atom_id);
  void update_profile( int zone_id, int atom_id, int rproc, double en_packet );
  void dimensionalize_radioactivity_profile( double dt, int nz );
  void write_integrated_radio_file( int i_write, double t_write );
  void write_radio_file( int i_write, double t_write );
  void clear_radioactivity_profile();
};

#endif
