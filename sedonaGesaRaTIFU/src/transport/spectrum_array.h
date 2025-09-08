#ifndef _SPECTRUM_H
#define _SPECTRUM_H 1

#include <string>
#include <vector>
#include <cassert>
#include "particle.h"
#include "locate_array.h"
// gesa add include vector cassert
using std::string;
using std::vector;
// default values
#define DEFAULT_NAME "spectrum"

class spectrum_array {

private:

  // MPI
  int nproc, my_rank;
  // spectrum name
  char name[1000];

   // bin arrays
  locate_array time_grid;
  locate_array wave_grid;
  locate_array mu_grid;
  locate_array phi_grid;

  // counting arrays
  std::vector<double> flux;
  // This is the average number of clicks per rank. The quantity output in
  // the print method is the total number of clicks over all ranks.
  std::vector<double>    click;
  // these arrays used for polarization
  std::vector<double> Q_;
  std::vector<double> U_;
  std::vector<double> V_;
  int use_polarization_;

  // Indexing
  int n_elements;
  int a1, a2, a3;
  int index(int,int,int,int);

public:

  // constructors
  spectrum_array();

  // Initialize
  void init(std::vector<double>,std::vector<double>,int,int);
  void set_name(std::string);
  void use_polarization();

  // Count a packets
  void count(double t, double w, double E, double *D, double *I);
  // gesa also count an ibt pack
  void count_ibt(double t, int xInd, int yInd, vector<double> IL ,vector<double> IR ,vector<double> U , vector<double> V);// TODO: Use the pointer to possible reduce the memory suage. 
  //  void normalize();
  void rescale(double);
  void wipe();

  // MPI functions
  void MPI_average();

  // Print out
  void print(int);

  void writeCheckpointSpectrum(std::string fname, std::string spectrum_name);
  void readCheckpointSpectrum(std::string fname, std::string n);

  bool is_equal(spectrum_array sa, bool complain);
};

#endif
