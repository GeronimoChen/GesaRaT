#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#include <iostream>
//#include <vector>
#include "hdf5.h"
#include "hdf5_hl.h"
#include "decay_chain.h"
#include "physical_constants.h"
#include "sedona.h"

#ifdef MPI_PARALLEL
#include <mpi.h>
#endif

namespace pc = physical_constants;
using std::vector;
using std::cout;
using std::endl;
using std::cerr;

// Decay chain class
// The system of decay equations was implemented using the algebraic method developed in the following reference:
// Algebraic approach to the radioactive decay equations, L. Moral and A. F. Pacheco, Am. J. Phys, 71, 684 (2003)

// Default constructor
decay_chain::decay_chain()
{
  num_nuclei = 0;
  parent_Z = 0;
  parent_A = 0;
}

// This initializes the decay chain object
// Inputs: the nuclear data file name
//         the Z and A of the parent of the decay chain
//         the maximum half life value (in [s]) that determines what nuclei to include in the decay chain
// Outputs: 1 if the initialization is successful, -1 if it failed to find a dataset in the nuclear data file
int decay_chain::init(std::string nuc_data_file_name, int parent_Z_val, int parent_A_val, double half_life_val_max)
{
  // set up verbocity
  int verbose;
#ifdef MPI_PARALLEL
  int my_rank;
  MPI_Comm_rank( MPI_COMM_WORLD, &my_rank );
  verbose = (my_rank == 0);
#else
  verbose = 1;
#endif

  hid_t file_id; // the file id of the nuclear data file
  herr_t status;
  hbool_t check_object_valid = true;

  char nuclide_name[100];
  char dataset_name[1000];

  int Z=parent_Z_val, daughter_Z=parent_Z_val;
  int A=parent_A_val, daughter_A=parent_A_val;

  double half_life_val;
  double decay_E_val, f_lepton_energy_val;

  int n_gammas;

  double *data_vector_double;

  vector<double> gamma_ens; // vector of gamma ray energies
  vector<double> gamma_ins; // vector of gamma ray intensities
  vector<vector<double> > gamma_intensities;

  parent_Z = parent_Z_val;
  parent_A = parent_A_val;

  num_nuclei = 0;

  // Read in and initialize the nuclear data

  // open hdf5 file
  file_id = H5Fopen(nuc_data_file_name.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
  if(file_id == -1){
    if(verbose) cerr << "Can't open nuclear datafile " << nuc_data_file_name << "; exiting" << endl;
    exit(1);
  }

  sprintf(nuclide_name, "%d.%d", Z, A);

  // check for the parent nuclide
  status = H5LTpath_valid(file_id, nuclide_name, check_object_valid);
  if(!status){
    if(verbose) cout << "# Can't find nuclide Z.A = " << nuclide_name << " in nuclear datafile " << nuc_data_file_name << ", exiting" << endl;
    exit(1);
  }

  // get the half-life of the parent
  sprintf(dataset_name, "%s/%s", nuclide_name, "t_halflife_in_s");
  status = H5LTpath_valid(file_id, dataset_name, check_object_valid);
  if(status) status = H5LTread_dataset_double(file_id, dataset_name, &half_life_val);
  else{
    if(verbose) cout << "# Can't find dataset " << dataset_name << " in nuclear datafile " << nuc_data_file_name << ", exiting" << endl;
    exit(1);
  }

  while(half_life_val < half_life_val_max){

    sprintf(dataset_name, "%s/%s", nuclide_name, "e_decay_in_keV");
    status = H5LTpath_valid(file_id, dataset_name, check_object_valid);
    if(status) status = H5LTread_dataset_double(file_id, dataset_name, &decay_E_val);
    else{
      if(verbose) cout << "# Can't find dataset " << dataset_name << " in nuclear datafile " << nuc_data_file_name << ", exiting" << endl;
      exit(1);
    }
    // store decay energy in ergs
    decay_E_val *= pc::kev_to_ergs;

    sprintf(dataset_name, "%s/%s", nuclide_name, "f_lepton_KE");
    status = H5LTpath_valid(file_id, dataset_name, check_object_valid);
    if(status) status = H5LTread_dataset_double(file_id, dataset_name, &f_lepton_energy_val);
    else{
      if(verbose) cout << "# Can't find dataset " << dataset_name << " in nuclear datafile " << nuc_data_file_name << ", exiting" << endl;
      exit(1);
    }

    sprintf(dataset_name, "%s/%s", nuclide_name, "n_gamma");
    status = H5LTpath_valid(file_id, dataset_name, check_object_valid);
    if(status) status = H5LTread_dataset_int(file_id, dataset_name, &n_gammas);
    else{
      if(verbose) cout << "# Can't find dataset " << dataset_name << " in nuclear datafile " << nuc_data_file_name << ", exiting" << endl;
      exit(1);
    }

    data_vector_double = new double[n_gammas];

    sprintf(dataset_name, "%s/%s", nuclide_name, "q_gamma_in_keV");
    status = H5LTpath_valid(file_id, dataset_name, check_object_valid);
    if(status) status = H5LTread_dataset_double(file_id, dataset_name, data_vector_double);
    else{
      if(verbose) cout << "# Can't find dataset " << dataset_name << " in nuclear datafile " << nuc_data_file_name << ", exiting" << endl;
      exit(1);
    }
    gamma_ens.resize(n_gammas);
    for(int i=0; i<n_gammas; i++){
      // store gamma energies in MeV
      gamma_ens[i] = data_vector_double[i] * pc::kev_to_Mev;
    }

    sprintf(dataset_name, "%s/%s", nuclide_name, "i_gamma");
    status = H5LTpath_valid(file_id, dataset_name, check_object_valid);
    if(status) status = H5LTread_dataset_double(file_id, dataset_name, data_vector_double);
    else{
      if(verbose) cout << "# Can't find dataset " << dataset_name << " in nuclear datafile " << nuc_data_file_name << ", exiting" << endl;
      exit(1);
    }
    gamma_ins.resize(n_gammas);
    for(int i=0; i<n_gammas; i++){
      gamma_ins[i] = data_vector_double[i];
    }

    delete[] data_vector_double;

    sprintf(dataset_name, "%s/%s", nuclide_name, "daughter_Z");
    status = H5LTpath_valid(file_id, dataset_name, check_object_valid);
    if(status) status = H5LTread_dataset_int(file_id, dataset_name, &daughter_Z);
    else{
      if(verbose) cout << "# Can't find dataset " << dataset_name << " in nuclear datafile " << nuc_data_file_name << ", exiting" << endl;
      exit(1);
    }

    sprintf(dataset_name, "%s/%s", nuclide_name, "daughter_A");
    status = H5LTpath_valid(file_id, dataset_name, check_object_valid);
    if(status) status = H5LTread_dataset_int(file_id, dataset_name, &daughter_A);
    else{
      if(verbose) cout << "# Can't find dataset " << dataset_name << " in nuclear datafile " << nuc_data_file_name << ", exiting" << endl;
      exit(1);
    }

    // Update the parameters and arrays for this nuclide

    num_nuclei++;

    chain_Z.push_back(Z);
    chain_A.push_back(A);

    lambda.push_back(log(2)/half_life_val);
    decay_E.push_back(decay_E_val);
    f_lepton_energy.push_back(f_lepton_energy_val);

    num_gammas.push_back(n_gammas);
    gamma_energies.push_back(gamma_ens);
    gamma_intensities.push_back(gamma_ins);

    // Load the Z, A, and half-life for the daughter nuclide

    // update Z and A to the daughter nuclide
    Z = daughter_Z;
    A = daughter_A;

    sprintf(nuclide_name, "%d.%d", daughter_Z, daughter_A);

    // check for the daughter nuclide
    status = H5LTpath_valid(file_id, nuclide_name, check_object_valid);
    if(!status){
      if(verbose) cout << "# Can't find nuclide Z.A = " << nuclide_name << " in nuclear datafile " << nuc_data_file_name << ", exiting" << endl;
      exit(1);
    }

    // get the half-life of the daughter
    sprintf(dataset_name, "%s/%s", nuclide_name, "t_halflife_in_s");
    status = H5LTpath_valid(file_id, dataset_name, check_object_valid);
    if(status) status = H5LTread_dataset_double(file_id, dataset_name, &half_life_val);
    else{
      if(verbose) cout << "# Can't find dataset " << dataset_name << " in nuclear datafile " << nuc_data_file_name << ", exiting" << endl;
      exit(1);
    }

  }

  num_nuclei++;

  chain_Z.push_back(Z);
  chain_A.push_back(A);

  lambda.push_back(0);
  decay_E.push_back(0);
  f_lepton_energy.push_back(0);

  num_gammas.push_back(0);
  gamma_ens.resize(n_gammas);
  gamma_energies.push_back(gamma_ens);
  gamma_ins.resize(n_gammas);
  gamma_intensities.push_back(gamma_ins);

  // initialize the S and T matrices
  initialize_time_independent_matrices();



  // close hdf5 file
  H5Fclose (file_id);

  // set up cdf_arrays
  for( int i=0; i<(num_nuclei-1);i++){
    n_gammas = num_gammas[i];
    cdf_array<double> cdf_gamma;
    cdf_gamma.resize( n_gammas );
    double weighted_energy;
    for( int n=0; n<n_gammas; n++ ){
      weighted_energy = gamma_energies[i][n] * gamma_intensities[i][n];
      cdf_gamma.set_value( n, weighted_energy );
    }
    cdf_gamma.normalize();
    gammaray_cdfs_.push_back( cdf_gamma );
  }
  return 1;
}


// This checks if the nucleus Z.A is in the decay chain
// Output: returns 1 if Z.A is in the decay chain, and returns 0 if it isn't
int decay_chain::includes_isotope(int Z, int A)
{
  int contains = 0;
  for(int i=0; i<num_nuclei; i++){
    if((chain_Z[i]==Z) && (chain_A[i]==A)){
      contains = 1;
    }
  }
  return contains;
}

// This initializes the S and T matrices
int decay_chain::initialize_time_independent_matrices()
{
  S.resize(num_nuclei);
  T.resize(num_nuclei);
  for(int i=0; i<num_nuclei; i++){
    S[i].resize(i+1, 0);
    T[i].resize(i+1, 0);
  }

  for(int i=0; i<num_nuclei; i++){
    S[i][i] = 1;
    T[i][i] = 1;
    for(int j=0; j<i; j++){
      S[i][j] = 1;
      T[i][j] = 1;
      for(int k=j; k<i; k++){
        S[i][j] *= lambda[k] / (lambda[k+1] - lambda[j]);
        T[i][j] *= lambda[k] / (lambda[k] - lambda[i]);
      }
    }
  }

  return 0;
}

// This calculates the matrix needed to evolve the composition from time=0 to time=t, where time is in [s]
// Inputs: the time t in [s]
// Outputs: a lower triangular matrix (the upper triangular part is not defined) that is dimensionless
vector< vector<double> > decay_chain::get_Xcomp_matrix(double t)
{
  vector< vector<double> > L(num_nuclei);
  for(int i=0; i<num_nuclei; i++){
    L[i].resize(i+1, 0);
  }

  for(int i=0; i<num_nuclei; i++){
    for(int j=0; j<i+1; j++){
      for(int k=j; k<i+1; k++){
        L[i][j] += S[i][k]*T[k][j]*exp(-1*lambda[k]*t);
      }
    }
  }
  return L;
}

// This calculates the matrix needed to determine the instantaneous decay energy rate (in [ergs/s]) at time t, where time is in [s]
// This a lower triangular matrix and is time-dependent
// Inputs: the time t in [s]
// Outputs: a lower triangular matrix (the upper triangular part is not defined) with units [ergs/s]
vector< vector<double> > decay_chain::get_Lemit_matrix(double t)
{
  vector< vector<double> > L = get_Xcomp_matrix(t);

  vector< vector<double> > Lemit_matrix(num_nuclei);
  for(int i=0; i<num_nuclei; i++){
    Lemit_matrix[i].resize(i+1, 0);
  }

  for(int i=0; i<num_nuclei; i++){
    for(int j=0; j<i+1; j++){
      Lemit_matrix[i][j] = decay_E[i]*lambda[i]*L[i][j];
    }
  }

  return Lemit_matrix;
}

// This calculates the matrix needed to determine the number of nuclei that decay in the time interval t_1 < t < t_2, where time is in [s]
// Inputs: the times t1 and t2 in [s]
// Outputs: a lower triangular matrix (the upper triangular part is not defined) that is dimensionless
vector< vector<double> > decay_chain::get_deltaN_matrix(double t1, double t2)
{
  vector< vector<double> > M(num_nuclei);
  for(int i=0; i<num_nuclei; i++){
    M[i].resize(i+1, 0);
  }

  for(int i=0; i<num_nuclei; i++){
    for(int j=0; j<i+1; j++){
      for(int k=j; k<i+1; k++){
        if(k!=num_nuclei-1){
          M[i][j] += S[i][k]*T[k][j]*(-1/lambda[k])*( exp(-1*lambda[k]*t2) - exp(-1*lambda[k]*t1) );
        }
      }
      M[i][j] = lambda[i]*M[i][j];
    }
  }

  return M;
}

// This calculates the matrix needed to determine the decay energy (in [ergs]) emitted by the nuclei that decay in the time interval t_1 < t < t_2, where time is in [s]
// Inputs: the times t1 and t2 in [s]
// Outputs: a lower triangular matrix (the upper triangular part is not defined) with units [ergs]
vector< vector<double> > decay_chain::get_Eemit_matrix(double t1, double t2)
{
  vector< vector<double> > M = get_deltaN_matrix(t1, t2);

  vector< vector<double> > Eemit_matrix(num_nuclei);
  for(int i=0; i<num_nuclei; i++){
    Eemit_matrix[i].resize(i+1, 0);
  }

  for(int i=0; i<num_nuclei; i++){
    for(int j=0; j<i+1; j++){
      Eemit_matrix[i][j] = decay_E[i]*M[i][j];
    }
  }

  return Eemit_matrix;
}

// This prints the information about the decay chains in the simulation to output
void decay_chain::print_chain_summary(){
  printf( "# Decay chain: %d.%d\n#  ", parent_Z, parent_A );
  for( int i=0; i < num_nuclei-1; i++ ){
    //for(int j=0; j<i+1; j++) printf("\t");
    printf( "Generation %d: %d.%d", i, chain_Z[i], chain_A[i] );
    printf( " (T_1/2 = %.3e s and Q = %.3f MeV)\n", (log(2.0)/lambda[i]), decay_E[i]/pc::Mev_to_ergs );
    printf( "#  " );
    for( int j=0; j<i; j++ ) printf("     ");
    printf("|\n");
    printf( "#  " );
    for( int j=0; j<i; j++ ) printf("     ");
    printf( "---> ");			       
  }
  //  for( int j=0; j<num_nuclei; j++ ) printf("\t");
  int fin = num_nuclei-1;
  printf( "Generation %d: %d.%d (stable daughter)\n", fin, chain_Z[fin], chain_A[fin] );
}