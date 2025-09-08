#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#include <iostream>
#include <sstream>
#include <fstream>
#include "hdf5.h"
#include "hdf5_hl.h"
#include <iterator>
#include "radioactive.h"
#include "physical_constants.h"
#include "sedona.h"

#ifdef MPI_PARALLEL
#include <mpi.h>
#endif

namespace pc = physical_constants;
using std::vector;
using std::string;
using std::cout;
using std::cerr;
using std::endl;

// Default constructor
radioactive::radioactive()
{
  num_decay_chains_ = 0;
  decay_chain_energy_fractions_.resize(0);
  composition_map_.resize(0);
  edot_frac_rprocess = 0.0;
}

// This initializes the radioactive object
// Inputs: parameter file
//         the vector of Z of elements that must be included on the grid
//         the vector of A of elements that must be included on the grid
// Outputs: none. The function updates the vectors of required Z and A directly
void radioactive::init( ParameterReader* params, vector<int> &Z_must, vector<int> &A_must )
{
  int myrank;
  #ifdef MPI_PARALLEL
  MPI_Comm_rank( MPI_COMM_WORLD, &myrank );
  #else
  myrank = 0;
  #endif

  int verbose = (myrank == 0);

  // get the parent Z and A list, removing duplicate entries
  vector<int> ParentZs;
  vector<int> ParentAs;
  get_parent_isotopes( params, ParentZs, ParentAs );
  if( !do_isotopic_decay_ ){
    if( verbose ) cout << "No parent isotopes specified.\n" << endl;
    Z_must.resize(0);
    A_must.resize(0);
    return;
  }
  
  string NuclearDataFile = params->getScalar<string>("nuclear_data_file");
  std::ifstream nfile(NuclearDataFile);
  if(!nfile){
    if(verbose) cerr << "Can't find nuclear datafile " << NuclearDataFile << "; exiting" << endl;
    exit(1);
  }
  nfile.close();

  double max_half_life = params->getScalar<double>("maximum_half_life_seconds");
  
  if( verbose ){
    printf( "# Loading nuclear data from: %s\n", NuclearDataFile.c_str() );
    printf( "# Truncating decay chains with T_1/2 > %.2e s\n", max_half_life );
  }
  
  // initialize decay chain vector
  int n_parents = ParentZs.size();
  decay_chains_.resize( n_parents );
  for( int i=0; i < n_parents; i++ ){
    int init = decay_chains_[i].init( NuclearDataFile, ParentZs[i], ParentAs[i], max_half_life );
    if(init == -1){
      if(verbose) cout << "# Failed to load the nuclear data for all nuclides in the decay chain with parent Z.A = " << ParentZs[i] << "." << ParentAs[i] << endl;
    }
  }
  if (verbose) cout << "# Checking for uniqueness..." << endl;
  
  // check for uniqueness
  vector< vector<int> > AllDaughterZ, AllDaughterA;
  vector<int> unique (n_parents);
  for( int i=0; i<n_parents; i++ ){
    AllDaughterZ.push_back( decay_chains_[i].chain_Z );
    AllDaughterA.push_back( decay_chains_[i].chain_A );
  }
  int is_unique, this_z, this_a, z_compare, a_compare, n_tests;
  for( int i=0; i<n_parents; i++ ){
    is_unique = 1;
    this_z = decay_chains_[i].parent_Z;
    this_a = decay_chains_[i].parent_A;
    for( int j=0; j<n_parents; j++ ){
      if( j != i ){
        is_unique = -1*decay_chains_[j].includes_isotope( this_z, this_a ) + 1;
        if (!is_unique) break;
      }
    }
    unique[i] = is_unique;
  }

  // at least one radioisotope per decay chain must be included on the grid 
  vector<int> a_on_grid, z_on_grid;
  int found_nuclei = get_nuclei_on_grid( params, z_on_grid, a_on_grid);
  if (!found_nuclei) if (verbose) cout << "# Could not read nuclei from model file.\nYou've got problems.\n";
  int count = 0;
  int on_grid;
  int  z_iso, a_iso, z_par, a_par;
  int nnuc;
  int n_elem = z_on_grid.size();
  for( int i=0; i < n_parents; i++ ){
    on_grid = 0;
    z_par = decay_chains_[i].parent_Z;
    a_par = decay_chains_[i].parent_A;
    nnuc = decay_chains_[i].num_nuclei;
    if( unique[i] ){
      for( int n=0; n<nnuc-1; n++ ){
        z_iso = decay_chains_[i].chain_Z[n];
        a_iso = decay_chains_[i].chain_A[n];
        for( int k=0; k<n_elem; k++ ){
          if( (z_iso == z_on_grid[k]) && (a_iso == a_on_grid[k]) ){
            on_grid = 1;
            break;
          }
        }
        if (on_grid) break;
      }
      if (on_grid){
        decay_chains_[count] = decay_chains_[i];
        count++;
      }
      else if(verbose){
        // printf("# No data for any isotopes in chain Z.A = %d.%d. Deactivating this decay chain.\n", z_par, a_par );
        printf("# The parent isotope Z.A = %d.%d is absent from either the nuclear data file or the model file. Deactivating this decay chain.\n", z_par, a_par );
      }
    }
  }

  decay_chains_.resize( count );
  n_parents = count;
  num_decay_chains_ = n_parents;

  if( count == 0 ){
    do_isotopic_decay_ = 0; 
    if(verbose) cout << "# Bad radioactive inputs => isotopic decay deactivated.\n";
    Z_must.resize(0);
    A_must.resize(0);
    return;
  }

  // set the isotopes that must be included
  Z_must.resize(0);
  A_must.resize(0);
  for( int i=0; i < n_parents; i++ ){
    int num_in_chain = decay_chains_[i].num_nuclei;
    for( int j=0; j < num_in_chain; j++ ){
      Z_must.push_back( decay_chains_[i].chain_Z[j] );
      A_must.push_back( decay_chains_[i].chain_A[j] );
    }
  }
  if (verbose){
    cout << "# Radioactive tracks " << num_decay_chains_ << " unique decay chain(s)" << endl;
    cout << "# The following isotopes must be included: "; 
    for( int n=0; n<Z_must.size()-1; n++ ){
      cout << Z_must[n] << "." << A_must[n] << ", ";
    }
    cout << Z_must[Z_must.size()-1] << "." << A_must[Z_must.size()-1] << endl; 
  }
  if( verbose ) print_radioactive();
}

void radioactive::setup_radioactivity_profile( int n_zones, int rproc ){
  // count up number of decay species
  int n_decays = 0;
  int n_in_chain;
  for( int i=0; i<num_decay_chains_; i++ )
    { 
      n_in_chain = decay_chains_[i].num_nuclei - 1;
      n_decays += n_in_chain; 
    }
  // add a column for r-process heating, if needed
  if (rproc ) n_decays += 1;
  num_decays_ = n_decays;
  radioactive_energy_profile_.resize( n_decays*n_zones ); 
}

// This gets the list of parent isotopes to use for the decay chain
// Inputs: the parameter file params
//         the vector ZList of the Z of the parent isotopes to use
//         the vector AList of the A of the parent isotopes to use
// Outputs: none. The function updates the vectors ZList and AList directly
void radioactive::get_parent_isotopes( ParameterReader* params, std::vector<int> &ZList, std::vector<int> &AList )
{
  string::size_type sz;
  string ZAList = params->getScalar<string>("parent_isotopes_to_use");

  // check to see whether we're using radioactive heating
  if( ZAList.empty() ){
    do_isotopic_decay_ = false;
    return;
  }

  do_isotopic_decay_ = true;

  std::istringstream iss(ZAList);
  std::vector<string> isotopes( std::istream_iterator<string>{iss}, std::istream_iterator<string>());
  // remove duplicate entries
  std::sort( isotopes.begin(), isotopes.end() );
  isotopes.erase( std::unique( isotopes.begin(), isotopes.end() ), isotopes.end() );

  int n_isotopes = isotopes.size();

  ZList.resize( n_isotopes );
  AList.resize( n_isotopes );
  int ind, Z, A;
  for( int i=0; i < n_isotopes; i++ ){
    ind = isotopes[i].find('.');
    Z = std::stoi( isotopes[i].substr(0,ind) );
    A = std::stoi( isotopes[i].substr(ind+1, isotopes[i].size()) );
    ZList[i] = Z;
    AList[i] = A;
  }
}

// This gets the vectors of the Z and A of the nuclei on the grid
// Inputs: the parameter file params
//         the vector grid_z of the Z of the elements on the grid
//         the vector grid_a of the A of the elements on the grid
// Outputs: 1 if the action was successful, 0 if it wasn't. The vectors grid_z and grid_a are updated directly
int radioactive::get_nuclei_on_grid( ParameterReader* params, std::vector<int> &grid_z, std::vector<int> &grid_a )
{
  int success = 1;
  string model_file = params->getScalar<string>("model_file");
  string mod_extension(".mod");
  string hdf5_extension(".h5");
  std::size_t found = model_file.find(hdf5_extension);
  int n_elems;
  if( found != std::string::npos ){
    // read data from hdf5 file
    hid_t file_id = H5Fopen(model_file.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    herr_t status;
    hsize_t dims[2];
    status = H5LTget_dataset_info(file_id, "/A", dims, NULL, NULL);
    if(status<0) success=0;
    n_elems = dims[0];
    grid_z.resize(n_elems);
    grid_a.resize(n_elems);
    int *etmp = new int[n_elems];
    status = H5LTread_dataset_int( file_id, "/Z", etmp );
    if(status<0) success=0;
    for(int k=0; k<n_elems; k++) grid_z[k] = etmp[k];
    status = H5LTread_dataset_int( file_id, "/A", etmp );
    if(status<0)success=0;
    for(int k=0; k<n_elems; k++) grid_a[k] = etmp[k];
    delete [] etmp;
  }
  else{
    found = model_file.find(mod_extension);
    if( found != std::string::npos ){
      // read data from mod file
      std::ifstream infile;
      infile.open(model_file.c_str());
      if( infile.fail() ) success=0;
      string grid_str;
      for( int i=0; i<5; i++ ) infile >> grid_str;
      infile >> n_elems;
      grid_z.resize(n_elems);
      grid_a.resize(n_elems);
      for( int i=0; i<n_elems; i++ ){
        string species;
        infile >> species;
        int ind = species.find(".");
        string el_Z = species.substr(0,ind);
        string el_A = species.substr(ind+1, species.size()-ind);
        grid_z[i] = std::stoi(el_Z);
        grid_a[i] = std::stoi(el_A);
      }
      infile.close();
    }
    else success=0;
  }
  return success;
}

// This prints the information about the radioactive data in the simulation to output
void radioactive::print_radioactive()
{
  printf( "#\n# -----------------------------------------------------------\n");
  printf(     "# | Radioactive tracks the following isotopic decay chains: |\n");
  printf( "# -----------------------------------------------------------\n" );
  for( int i=0; i<num_decay_chains_; i++ ){
    decay_chains_[i].print_chain_summary();
  }
  printf("#\n");

}

// This sets up the composition map, which is the map from the array of 
//     compositions of the radioactive elements in the decay chains to
//     the array of compositions of all the elements on the grid, and its inverse
// Inputs: the vector Z_list of the Z of the elements on the grid
//         the vector A_list of the A of the elements on the grid
// Outputs: None. The function initializes composition_map and inverse_composition_map
void radioactive::set_up_composition_map( vector<int> Z_list, vector<int> A_list )
{
  int nSpecies = Z_list.size();
  inverse_composition_map_.resize(nSpecies);
  for( int n=0; n < nSpecies; n++ ) inverse_composition_map_[n].resize(2);
  decay_chain * dc;
  int nnuc, Znuc, Anuc;
  for( int i=0; i < num_decay_chains_; i++ ){
    dc = &(decay_chains_[i]);
    nnuc = dc->num_nuclei;
    vector<int> map_dc (nnuc);
    for( int j=0; j < nnuc; j++ ){
      Znuc = dc->chain_Z[j];
      Anuc = dc->chain_A[j];
      for( int k = 0; k < nSpecies; k++ ){
        if( ( Z_list[k] == Znuc ) && ( A_list[k] == Anuc ) ){
      	  map_dc[j] = k;
      	  inverse_composition_map_[k][0] = i;
      	  inverse_composition_map_[k][1] = j;
      	}
      }
    }
    composition_map_.push_back( map_dc );
  }
}

// This prints the composition map, which is the map from the array of compositions of the radioactive elements in the decay chains to
// the array of compositions of all the elements on the grid, and its inverse
void radioactive::print_composition_map()
{
  cout << "Printing radioactive::composition_map_\n";
  int n = num_decay_chains_;
  for( int i=0; i<n; i++ ){
    int m = composition_map_[i].size();
    for( int j=0; j<m; j++ ){
      int z = decay_chains_[i].chain_Z[j];
      int a = decay_chains_[i].chain_A[j];
      cout << "\tComposition for " << z << "." << a;
      cout << " stored in X[";
      cout << composition_map_[i][j] << "]\n";
    }
  }
}

// This sets the type (photon or gamma ray) and energy of the particle to be emitted
// Inputs: the index idx of the nuclide creating the particle
//         the flag is_gamma the indicates whether or not the particle is a gamma ray
//         the energy of the particle (particle_energy) in [MeV]
//         the numbers z1 and z2 (which are between 0 and 1) that are used to determine whether or not the particle is a gamma ray
// Outputs: none. The function updates is_gamma and particle_energy directly
void radioactive::set_particle_properties( int idx, int &is_gamma, double &particle_energy, double z1, double z2 )
{
  // map index back to decay chain
  int chain_id = inverse_composition_map_[idx][0];
  int gener_id = inverse_composition_map_[idx][1];
 
  // particle type
  double f_lepton = decay_chains_[chain_id].f_lepton_energy[gener_id];
  if( z1 <= f_lepton ){
    is_gamma = 0;
  }
  else{
    // if a gamma-ray, assign particle energy
    is_gamma = 1;
    int energy_idx = decay_chains_[chain_id].gammaray_cdfs_[gener_id].sample( z2 );
    particle_energy = decay_chains_[chain_id].gamma_energies[gener_id][energy_idx];
  }
}

// This updates the composition, which changes due to radioactive decay
// Inputs: the time t in [s] at which to return the composition
//         (the address of) the initial composition X_comp (in dimensionless units of (mass of nuclide) / (total mass of all nuclides) ) at time t = 0
// Outputs: none. The function updates the composition directly
void radioactive::decay_composition( double t, vector<double> &X_comp){
  for( int i=0; i < num_decay_chains_; i++ ){
    int num_isotopes = decay_chains_[i].num_nuclei;
    vector<double> decay_chain_comp (num_isotopes); // in dimensionless units of (mass of nuclide) / (total mass of all nuclides)
    for( int n=0; n < num_isotopes; n++ ){
      decay_chain_comp[n] = X_comp[ composition_map_[i][n] ];
    }
    vector< vector<double> > matrix = decay_chains_[i].get_Xcomp_matrix( t );
    vector<double> decay_chain_comp_final = square_lower_tri_matrix_multiply( matrix, decay_chain_comp );
    for( int n=0; n < num_isotopes; n++ ){
      X_comp[ composition_map_[i][n] ] = decay_chain_comp_final[n];
    }
  }
}

// This calculates the vector of decay energies (in [ergs/g]) emitted in the time interval t_1 < t < t_2, where time is in [s]
// Inputs: the times t1 and t2 in [s]
//         the initial composition X_comp (in dimensionless units of (mass of nuclide) / (total mass of all nuclides) ) at time t = 0
// Outputs: the vector of decay energies of all nuclei in all decay chains (in [ergs/g])
vector<double> radioactive::get_decay_energy_vector( double t1, double t2, vector<double> X_comp ){
  vector<double> E_emit_vec (X_comp.size());
  for( int i=0; i < num_decay_chains_; i++ ){
    int num_isotopes = decay_chains_[i].num_nuclei;
    vector<int> chain_A = decay_chains_[i].chain_A;
    vector<double> decay_chain_comp (num_isotopes); // in units [g^{-1}]
    for( int n=0; n < num_isotopes; n++ ){
      decay_chain_comp[n] = X_comp[ composition_map_[i][n] ] / ( double(chain_A[n]) * pc::m_p ); // in units [g^{-1}]
    }
    vector<vector<double> > matrix = decay_chains_[i].get_Eemit_matrix( t1, t2 );
    vector<double> E_emitted = square_lower_tri_matrix_multiply( matrix, decay_chain_comp );
    for( int n=0; n < num_isotopes; n++ ){
      E_emit_vec[ composition_map_[i][n] ] = E_emitted[n];
    }
  }
  return E_emit_vec; // in units [ergs/g]
}
 
// This calculates the total decay energy (in [ergs/g]) emitted in the time interval t_1 < t < t_2, where time is in [s]
// Inputs: 
//       * the times t1 and t2 in [s]
//       * the initial composition X_comp, in dimensionless units of 
//                (mass of nuclide) / (total mass of all nuclides) ) at time t = 0
//       * the flag use_rproc that determines whether or not to include r-process heating
//       * the initial composition X_rp (in dimensionless units of 
//                (mass of nuclide) / (total mass of all nuclides) ) of r-process nuclei at time t = 0
// Outputs: the total decay energy (in [ergs/g])
double radioactive::get_total_decay_energy( double t1, double t2, vector<double> X_comp, int use_rproc, double X_rp, int make_profile ){

  double E_rp = 0; // in units [ergs/g]
  if( use_rproc ){
    E_rp = X_rp*rprocess_heating_rate( t1 )*(t2-t1); // [erg/g]
  }

  vector<double> E_emit_vec;
  double E_total = E_rp; // in units [ergs/g]
  if( do_isotopic_decay_ ){
    E_emit_vec = get_decay_energy_vector(t1, t2, X_comp); // in units [ergs/g]
    for( int j=0; j < E_emit_vec.size(); j++){
      E_total += E_emit_vec[j];
    }
  }
  return E_total; // in units [ergs/g]
}

// This calculates the vector of decay energy rates (in [ergs/g/s]) emitted instantaneously at time t in [s]
// Inputs: the time t in [s]
//         the initial composition X_comp (in dimensionless units of (mass of nuclide) / (total mass of all nuclides) ) at time t = 0
// Outputs: the vector of decay energy rates of all nuclei in all decay chains (in [ergs/g/s])
vector<double> radioactive::get_decay_energy_rate_vector( double t, vector<double> X_comp ){
  vector<double> L_emit_vec (X_comp.size()); // in units [ergs/g/s]
  for( int i=0; i < num_decay_chains_; i++ ){
    int num_isotopes = decay_chains_[i].num_nuclei;
    vector<int> chain_A = decay_chains_[i].chain_A;
    vector<double> decay_chain_comp (num_isotopes); // in units [g^{-1}]
    for( int n=0; n < num_isotopes; n++ ){
      decay_chain_comp[n] = X_comp[ composition_map_[i][n] ] / ( double(chain_A[n]) * pc::m_p ); // in units [g^{-1}]
    }
    vector< vector<double> > matrix = decay_chains_[i].get_Lemit_matrix( t );
    vector<double> L_emitted = square_lower_tri_matrix_multiply( matrix, decay_chain_comp );
    for( int n=0; n < num_isotopes; n++ ){
      L_emit_vec[ composition_map_[i][n] ] = L_emitted[n];
    }
  }
  return L_emit_vec; // in units [ergs/g/s]
}

// This calculates the total decay energy rate (in [ergs/g/s]) emitted instantaneously at time t in [s]
// Inputs: the time t in [s]
//         the initial composition X_comp (in dimensionless units of (mass of nuclide) / (total mass of all nuclides) ) at time t = 0
//         the flag use_rproc that determines whether or not to include r-process heating
//         the initial composition X_rp (in dimensionless units of (mass of nuclide) / (total mass of all nuclides) ) of r-process nuclei at time t = 0
// Outputs: the total decay energy rate (in [ergs/g/s])
double radioactive::get_total_decay_energy_rate( double t, vector<double> X_comp, int use_rproc, double X_rp ){
  double L_rp = 0; // in units [ergs/g/s]
  if( use_rproc ){
    L_rp = X_rp*rprocess_heating_rate( t ); // in units [ergs/g/s]
  }
  double L_total = L_rp; // in units [ergs/g/s]
  vector<double> L_emit_vec = get_decay_energy_rate_vector(t, X_comp ); // in units [ergs/g/s] ??
  for( int j=0; j < L_emit_vec.size(); j++){
    L_total += L_emit_vec[j];
  }
  return L_total; // in units [ergs/g/s]
}

// This constructs the cdf array, which determines the emission profile in a given zone
// Inputs: the times t1 and t2 in [s]
//         the initial composition X_comp (in dimensionless units of (mass of nuclide) / (total mass of all nuclides) ) at time t = 0
//         the flag use_rproc that determines whether or not to include r-process heating
//         the initial composition X_rp (in dimensionless units of (mass of nuclide) / (total mass of all nuclides) ) of r-process nuclei at time t = 0
// Outputs: none. The function sets the object emission_cdf_
void radioactive::set_emission_cdf( double t1, double t2, vector<double> X_comp, int use_rproc, double X_rp ){
  double E_rp = 0;
  if( use_rproc ){
    E_rp = X_rp*rprocess_heating_rate( t1 )*(t2-t1); 
  }
  double E_tot = E_rp;
  vector<double> decay_energy = get_decay_energy_vector( t1, t2, X_comp );
  int n_atomic = decay_energy.size();
  for( int i=0; i < n_atomic; i++ ) E_tot += decay_energy[i];
  edot_frac_rprocess = E_rp/E_tot;
  if( emission_cdf_.get_size() != n_atomic ) emission_cdf_.resize(n_atomic);
  for( int i=0; i<n_atomic; i++ ){
    emission_cdf_.set_value( i, decay_energy[i] ); 
  }
  emission_cdf_.normalize();
}

// This calculates the matrix product of a square, lower triangular matrix and a vector
// Inputs: the square, lower triangular matrix M
//         the vector v
// Outputs: the vector w = M*v
vector<double> radioactive::square_lower_tri_matrix_multiply( vector<vector<double> > M, vector<double> v){
  int v_dim = v.size();
  double v_elem;
  vector<double> v_product (v_dim);
  for( int i=0; i < v_dim; i++ ){
    v_elem = 0;
    for( int j=0; j < i+1; j++ ){
      v_elem += M[i][j] * v[j];
    }
    v_product[i] = v_elem;
  }
  return v_product;
}

// double radioactive::rprocess_heating_rate(double t, double *gfrac)
double radioactive::rprocess_heating_rate(double t)
{
  // formula from Rosswog et al 2014 MNRAS 439
  //double eps = 0.5-1.0/pc::pi*atan((t - 1.3)/0.11);; //2.0e18*(0.5 - 1.0/pc::pi*atan((t - 1.3)/0.11));

  double td = t/3600.0/24.0;

  // Fit from Lippuner and Roberts 2015 ApJ 815
  // for Ye = 0.13, s = 32, tau = 0.84 ms for
  double A1 = 8.4939E+09;
  double alpha = 1.3642E+00;
  double B1 = 8.3425E+09;
  double beta1 = 3.6280E+00;
  double B2 = 8.8616E+08;
  double beta2 = 1.0847E+01;
  double eps = A1*pow(td,-1.0*alpha) + B1*exp(-1.0*td/beta1) + B2*exp(-1.0*td/beta2);

  // thermalization efficiency from Barnes et al 2016
  double af = 0.56;
  double bf = 0.17;
  double df = 0.74;
  double x = 2*bf*pow(td,df);
  double f = 0.36*(exp(-af*td) + log(1 + x)/x);

  //*gfrac = 0;
  return eps*f;
}

int radioactive::get_radio_index( int atom_id ){
  int chain_id = inverse_composition_map_[atom_id][0];
  int gener_id = inverse_composition_map_[atom_id][1];
  int n_iso = 0;
  for( int i=0; i < chain_id; i++ ){
    n_iso += decay_chains_[i].num_nuclei - 1;
  }
  n_iso += gener_id;
  return n_iso;
}


void radioactive::update_profile( int zone_id, int atom_id, int rproc, double en_packet )
{
  int iso_index;
  if (rproc) iso_index = num_decays_ - 1;
  else iso_index = get_radio_index(atom_id);

  int i_prof = zone_id * num_decays_ + iso_index;
  radioactive_energy_profile_[i_prof] += en_packet;
}

void radioactive::dimensionalize_radioactivity_profile( double dt, int nz)
{
  int ip = 0;
  for( int zi=0; zi < nz; zi++ ){
    for( int ni=0; ni < num_decays_; ni++ ){
      radioactive_energy_profile_[ip] /= dt;
      ip++;
    }
  }
}
// Write out the emission by zone and isotope and
// write out the zone-integated emission by isotope
void radioactive::write_integrated_radio_file( int i_write, double t_write ){
  // set up the integrated file
  FILE * fint = NULL; 
  if (i_write > 1){
    fint = fopen( TIME_RADIOFILE_NAME,"a");
    if (fint==NULL) return; // not sure why this is here but go with it
  }
  else{ 
    fint = fopen( TIME_RADIOFILE_NAME, "w" );
    if (fint == NULL) return;  
    fprintf( fint, "# time\t" );
    int zz, aa;
    int j;
    int ctr = 0;
    for( int i=0; i < num_decay_chains_; i++ ){
      for( j=0; j<decay_chains_[i].num_nuclei-1; j++ ){
	zz = decay_chains_[i].chain_Z[j];
	aa = decay_chains_[i].chain_A[j];
	fprintf( fint, "%d.%d\t", zz, aa );
	ctr++;
      }
    }
    if (ctr < num_decays_) fprintf( fint, "r-proc" );    
    fprintf( fint, "\n" );
  }
  // calculated the total energy per isotope
  double * iso_totals = new double[ num_decays_ ];
  for( int i=0; i<num_decays_; i++ ) iso_totals[i] = 0.0;
  int nar = radioactive_energy_profile_.size();
  int n_z = nar/num_decays_;
  int i_prof;
  double edot;
  for( int i=0; i<n_z; i++ ){
    for( int j=0; j<num_decays_; j++ ){
      i_prof = num_decays_*i + j;
      edot = radioactive_energy_profile_[i_prof];
      iso_totals[j] += edot;
    }
  }
  fprintf( fint, "%8.4e\t", t_write );
  for( int j=0; j<num_decays_; j++ ) fprintf( fint, "%8.4e\t", iso_totals[j] );
  fprintf( fint, "\n" );
  fclose(fint);
  delete[] iso_totals;
}
  
void radioactive::write_radio_file( int i_write, double t_write )
{
  // need number of zones for looping through the array
  int nar = radioactive_energy_profile_.size();
  int n_z = nar/num_decays_;
  char radiofile[1000];
  sprintf( radiofile, "radio_%05d.dat", i_write );
  FILE * outfile;
  outfile = fopen( radiofile,"w" );
  fprintf( outfile, "# t = %8.4e\n", t_write );
  int zz, aa;
  int j;
  int ctr = 0;
  for( int i=0; i < num_decay_chains_; i++ ){
    for( j=0; j<decay_chains_[i].num_nuclei-1; j++ ){
      zz = decay_chains_[i].chain_Z[j];
      aa = decay_chains_[i].chain_A[j];
      fprintf( outfile, "%d.%d\t", zz, aa );
      ctr++;
    }
  } 
  if (ctr < num_decays_) fprintf( outfile, "r-proc" );    
  
  fprintf( outfile,"\n" );
  int i_prof;
  for( int i=0; i<n_z; i++ ){
    for( j=0; j<num_decays_; j++ ){
      i_prof = i*num_decays_ + j;
      fprintf( outfile, "%8.4e\t", radioactive_energy_profile_[i_prof] );
    }
    fprintf(outfile, "\n");
  }
  fclose(outfile);
}

void radioactive::clear_radioactivity_profile()
{
  int nar = radioactive_energy_profile_.size();
  for( int i=0; i<nar; i++ ) radioactive_energy_profile_[i] = 0.0;
  cout << "clearing radiaoctivity profile" << endl;
}
