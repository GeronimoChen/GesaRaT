#ifndef _IBTPACK_H
#define _IBTPACK_H

#include <math.h>
#include <stdio.h>
#include <vector>
using std::vector;

// particle properties

//enum ParticleFate  {moving, stopped, escaped, absorbed};

// particle class
class ibtpack
{
 public:
  double    x[3];         // x,y,z position
  double    D[3];         // direction vector, Dx,Dy,Dz
  vector<double> IL;       // polarizations
  vector<double> IR;
  vector<double> U;
  vector<double> V;
  
  int        ind;         // index of the zone in grid where we are
  int   ibtindex;         // index of the ibt viewing direction
  double       t;         // current time

  double   gamma;         // lorentz factor
  double   dshift;        // doppler shift
  double   dvds;          // directional velocity derivative

  ParticleFate fate;

  double r()
  { return sqrt(x[0]*x[0] + x[1]*x[1] + x[2]*x[2]); }

   double x_dot_d()
  {return x[0]*D[0] + x[1]*D[1] + x[2]*D[2]; }

  double mu()
  {return x_dot_d()/r(); }

  void print()
  {
    printf("%10.e | %10.3e %10.3e %10.3e %6d | %10.3e %10.3e %10.3e | %10.3e %10.3e\n",
	   t,x[0],x[1],x[2],ind,D[0],D[1],D[2]);
  }

};

#endif
