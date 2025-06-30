-- model type and file
grid_type    = "grid_1D_sphere"
model_file   = "def_2014_n10def_sedona.mod" 
hydro_module = "homologous"

-- defaults and atomic data files
sedona_home        = os.getenv('SEDONA_HOME')
defaults_file      = sedona_home.."/defaults/sedona_defaults.lua"
data_atomic_file   = "/scratch/user/u.xc93602/DLTD/SedonaData/cmfAll_Mod14Mod20Mod16.hdf5" ----

-- helper variable
days = 3600.0*24

-- total number of particles used initially
particles_n_initialize       = 5e4
-- number of particles emitted per time step from radioactivity
particles_n_emit_radioactive = 5e4

-- time start/stop and stepping
tstep_time_start             = 1*days
tstep_time_stop              = 60*days
tstep_max_dt                 = 0.3*days
tstep_max_delta              = 0.02

-- frequency grid to calculate and store opacities
nu1 = 5e13
nu2 = 5e15
transport_nu_grid   = {nu1,nu2,0.002,1}

-- frequency grid to calculate output spectrum
nu1_spec = nu1
spectrum_nu_grid   = {nu1_spec,nu2,0.002,1}
spectrum_time_grid = {0*days,60*days,1.0*days}
output_time_write  = 1*days
output_write_radiation = 1

-- opacity settings
opacity_grey_opacity         = 0.0
opacity_epsilon              = 1.0
opacity_electron_scattering  = 1
opacity_free_free            = 1
opacity_bound_bound          = 0
opacity_bound_free           = 1
opacity_line_expansion       = 1
opacity_fuzz_expansion       = 0
opacity_use_nlte             = 1
opacity_atoms_in_nlte        = {14,16,20}
opacity_use_collisions_nlte  = 1 -- only matters if use_nlte == 1

-- transport settings
transport_steady_iterate        = 0
transport_radiative_equilibrium = 1

-- output files
output_write_radiation = 1
transport_store_Jnu=1
spectrum_suppress_txt = 1

