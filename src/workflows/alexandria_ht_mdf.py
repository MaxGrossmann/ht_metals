"""
This workflow is designed to calculate the dielectric function for metals from the Alexandria database.
and performs multiple steps.
    - First, we run a simple convergence algorithm to converge 
      the plane-wave cutoff and the number of k-points for a given material using SG15 PBE PPs. 
      This convergence is in regards to the total energy per atom in the unit cell.
    - Second, we calculate the dielectric function using the obtained parameters and
      converge it with respect to the density of the k-point grid.
    - Afterwards we save the results in a JSON file in the respective database directory.
    - At the end we delete all unnecessary calculation files.
"""

"""
Initialization
"""

# external imports
import os
import sys
import time
import json
import shutil
import numpy as np

# local imports
import src.utils.qe_write as qe_write
import src.utils.qe_helper as qe_helper
import src.utils.qe_runner as qe_runner
from src.utils.calc_data_class import calc_data
from src.utils.basic_utils import ev2ha, get_kpt_grid, get_job_id, NumpyEncoder

# base directory
base_dir = str(sys.argv[1])

# number of cores
ncores = int(sys.argv[2])

# get the id from the args that are called with this script
id = str(sys.argv[3])

# database directory
database_dir = str(sys.argv[4])

# check if a local calculation is requested
# get the job id (this is useful to find the temporary directory on the current node)
if len(sys.argv) == 6:
    job_id = 0
else:
    job_id = get_job_id()

# parameter dictionary
param_dict = {
    "id": id,
    "ncores": ncores,
}

# data dictionary
data_dict = {}

# start timing
start_time = time.time()

"""
QE Convergence
"""

# initialize structure for a QuantumEspresso calculation
cse, structure, ibrav = qe_helper.qe_init_structure(id, base_dir)

# print the composition of the structure
print(f"\n{id:s} [{structure.composition}]\n", flush=True)

# log message
print("Starting QE convergence:", flush=True)

# some sensible hyperparameters for high-throughput calculation
maxiter = 20
delta_kppa = 1500
delta_cutoff = 5
conv_thresh = 0.04  # eV/atom, set for "chemical accuracy", e.g., 1kcal/mol
conv_thresh = ev2ha(conv_thresh)
conv_thresh = conv_thresh * len(structure.sites)

# update the parameter dictionary
param_dict.update(
    {
        "qe_conv_maxiter": maxiter,
        "qe_delta_kppa": delta_kppa,
        "qe_delta_cutoff": delta_cutoff,
        "qe_conv_thresh": conv_thresh,
    }
)

# create dummy scf calculation (useful to check k-grid later)
calc_data0 = calc_data(
    structure,
    id=id,
    ibrav=ibrav,
    job_id=job_id,
    calc_type="scf",
    kppa=1500,
    pseudo=os.path.join(base_dir, "pseudo", "sg15"),
)

# extract the initial parameters and create a calculation which is changed later on
structure = calc_data0.structure
id = calc_data0.id
ibrav = calc_data0.ibrav
pw_cutoff = calc_data0.pw_cutoff
kppa = calc_data0.kppa
pseudo = calc_data0.pseudo
calc_data_curr = calc_data(
    structure,
    id=id,
    ibrav=ibrav,
    job_id=job_id,
    pw_cutoff=pw_cutoff,
    kppa=kppa,
    pseudo=pseudo,
)

# collect file names
fn = []

# run the initial calculation
filename = qe_runner.qe_pw_run(
    calc_data_curr, qe_write.write_pw, ncores, kwargs={"disk_io": "low"}
)
fn.append(filename)

# list of convergence parameters (cutoff, kppa, total energy)
curr_energy = qe_helper.qe_read_tot_energy(calc_data_curr)
qe_conv_steps = [[pw_cutoff, kppa, curr_energy]]

# log message
print(f"convergence threshold = {conv_thresh:.4f} Ha (equivalent to 1 kcal/mol for this structure)", flush=True)
print("cutoff (Ry)  kppa   total energy (Ha)", flush=True)
print(f"{qe_conv_steps[-1][0]:<11d}  {qe_conv_steps[-1][1]:<5d}  {qe_conv_steps[-1][2]:.6f}", flush=True)

# cutoff convergence
iter = 0

# increase cutoff and create a new calculation class object
pw_cutoff += delta_cutoff
calc_data_curr = calc_data(
    structure,
    id=id,
    ibrav=ibrav,
    job_id=job_id,
    pw_cutoff=pw_cutoff,
    kppa=kppa,
    pseudo=pseudo,
    degauss=calc_data_curr.degauss,
)

# run a calculation with an increased cutoff energy
filename = qe_runner.qe_pw_run(
    calc_data_curr, qe_write.write_pw, ncores, kwargs={"disk_io": "low"}
)
fn.append(filename)
iter += 1

# read out energy from output file, print it and add it to the energies list
curr_energy = qe_helper.qe_read_tot_energy(calc_data_curr)
qe_conv_steps.append([pw_cutoff, kppa, curr_energy])

# log message
print(f"{qe_conv_steps[-1][0]:<11d}  {qe_conv_steps[-1][1]:<5d}  {qe_conv_steps[-1][2]:.6f}", flush=True)

# while the energy difference is below the convergence threshold, repeat the above steps
while abs(qe_conv_steps[-1][-1] - qe_conv_steps[-2][-1]) > conv_thresh:
    # increase the cutoff energy
    pw_cutoff += delta_cutoff
    calc_data_curr = calc_data(
        structure,
        id=id,
        ibrav=ibrav,
        job_id=job_id,
        pw_cutoff=pw_cutoff,
        kppa=kppa,
        pseudo=pseudo,
        degauss=calc_data_curr.degauss,
    )

    # run calculation with higher cutoff energy
    filename = qe_runner.qe_pw_run(
        calc_data_curr, qe_write.write_pw, ncores, kwargs={"disk_io": "low"}
    )
    fn.append(filename)
    iter += 1

    # read out energy from output file, print it and add it to the energies list
    curr_energy = qe_helper.qe_read_tot_energy(calc_data_curr)
    qe_conv_steps.append([pw_cutoff, kppa, curr_energy])
    
    # log message
    print(f"{qe_conv_steps[-1][0]:<11d}  {qe_conv_steps[-1][1]:<5d}  {qe_conv_steps[-1][2]:.6f}", flush=True)

    # safety feature
    if iter >= maxiter:
        print(
            f"Cutoff not converged after {maxiter} iterations. Proceeding to k-point convergence...\n",
            flush=True,
        )
        raise Exception("k-point density not converged...\n")

# k-point convergence
iter = 0

# increase k-point density, run calculation again etc.
calc_data0 = calc_data_curr

# check whether any k_points were actually added
# if not, increase kppa again
while calc_data_curr.k_points_grid == calc_data0.k_points_grid:
    calc_data0 = calc_data_curr
    kppa += delta_kppa
    calc_data_curr = calc_data(
        structure,
        id=id,
        ibrav=ibrav,
        job_id=job_id,
        pw_cutoff=pw_cutoff,
        kppa=kppa,
        pseudo=pseudo,
        degauss=calc_data_curr.degauss,
    )

# run a calculation with a finer k-point grid
filename = qe_runner.qe_pw_run(
    calc_data_curr, qe_write.write_pw, ncores, kwargs={"disk_io": "low"}
)
fn.append(filename)
iter += 1

# read out energy from output file, print it and add it to the energies list
curr_energy = qe_helper.qe_read_tot_energy(calc_data_curr)
qe_conv_steps.append([pw_cutoff, kppa, curr_energy])

# log message
print(f"{qe_conv_steps[-1][0]:<11d}  {qe_conv_steps[-1][1]:<5d}  {qe_conv_steps[-1][2]:.6f}", flush=True)

# compare energies between coarse and finer k-point grid
# while energy difference is above threshold, make k-point grid finer, repeat calculation etc.
while abs(qe_conv_steps[-1][-1] - qe_conv_steps[-2][-1]) > conv_thresh:
    calc_data0 = calc_data_curr
    # check whether any k_points were actually added
    while calc_data_curr.k_points_grid == calc_data0.k_points_grid:
        calc_data0 = calc_data_curr
        kppa += delta_kppa
        calc_data_curr = calc_data(
            structure,
            id=id,
            ibrav=ibrav,
            job_id=job_id,
            pw_cutoff=pw_cutoff,
            kppa=kppa,
            pseudo=pseudo,
            degauss=calc_data_curr.degauss,
        )
        
    # start calculation with finer k_point_grid
    filename = qe_runner.qe_pw_run(
        calc_data_curr, qe_write.write_pw, ncores, kwargs={"disk_io": "low"}
    )
    fn.append(filename)
    iter += 1
    
    # read out energy from output file, print it and add it to the energies list
    curr_energy = qe_helper.qe_read_tot_energy(calc_data_curr)
    qe_conv_steps.append([pw_cutoff, kppa, curr_energy])

    # log message
    print(f"{qe_conv_steps[-1][0]:<11d}  {qe_conv_steps[-1][1]:<5d}  {qe_conv_steps[-1][2]:.6f}", flush=True)

    # safety feature
    if iter >= maxiter:
        print(
            f"k-point density not converged after {maxiter} iterations.\n",
            flush=True,
        )
        raise Exception("k-point density not converged...\n")

# log message 
print("Convergence reached.", flush=True)

# calculation time for the QE convergence
qe_conv_time = time.time() - start_time

# save the converged parameters and steps in the parameter dictionary
param_dict.update(
    {
        "qe_conv_steps": qe_conv_steps,
        "qe_conv_time": qe_conv_time,
    }
)

# keep the final input/output files in case one wants to check them
# but delete all other files
for f in fn[:-1]:
    os.remove(f + ".in")
    os.remove(f + ".out")

# log message
print("QE convergence files cleaned up.\n", flush=True)

"""
SIMPLE Convergence
"""

# log message
print("Starting SIMPLE convergence:", flush=True)

# number of frequency points and the frequency maximum of the dielectric function
nw = 2001
wmax = ev2ha(20) # needed in Hartree for the input file

# 2x2x2 nscf k-point grid
kpt_nscf = np.array([2, 2, 2])

# change the calculation type to nscf
calc_data_curr.calc_type = "nscf"

# keep the converged scf k-point grid for the parameter dictionary
kpt_scf = np.array(calc_data_curr.k_points_grid)

# test nscf with a large number of bands to find out how many bands
# are needed to converge the ipa dielectric function until wmax
nbnd_start = int(np.ceil(np.max([qe_helper.qe_get_electrons(calc_data_curr), 8])))
nbnd_step = 50
while True:
    filename = qe_runner.qe_pw_run(
        calc_data_curr,
        qe_write.write_pw,
        ncores,
        kwargs={"disk_io": "low", "n_bands": nbnd_start},
    )
    new_nbnd = qe_helper.qe_get_min_bands(calc_data_curr, wmax)
    if new_nbnd > 1:
        break
    nbnd_start += nbnd_step

# round nbnd_start to an even number (better for parallelization)
if nbnd_start % 2 != 0:
    nbnd_start += 1

# find the number of valence bands
nv = int(np.ceil(qe_helper.qe_get_electrons(calc_data_curr) / 2))

# find the number of conduction bands
nc = new_nbnd - nv

# convert the k-point grid to the correct format for the nscf needed for simple.x
# and use the obtained number of conduction bands for the final nscf calculation
kpt_str = qe_helper.qe_kpt_simple(kpt_nscf)
calc_data_curr.k_points_grid = kpt_str
start_time = time.time()
filename = qe_runner.qe_pw_run(
    calc_data_curr,
    qe_write.write_pw,
    ncores,
    kwargs={
        "disk_io": "low",
        "noinv": True,
        "nosym": True,
        "kpoints_mode": "crystal",
        "n_bands": new_nbnd,
        "output_filename": f"simple_nscf"
        + f"_kpt={kpt_nscf[0]:d}x{kpt_nscf[1]}x{kpt_nscf[2]}"
        + f"_E{int(calc_data_curr.pw_cutoff):d}",
    },
)
nscf_time = time.time() - start_time

# fixed thresholds sb for the simple basis functions
sb = 1e-2

# dictionary to store the convergence parameters
param_dict.update(
    {
        "pseudo": calc_data_curr.pseudo,
        "functional": "pbe",
        "cutoff": calc_data_curr.pw_cutoff,
        "kpt_scf": kpt_scf,
        "kpt_nscf": kpt_nscf,
        "nv": nv,
        "nc": nc,
        "nw": nw,
        "wmax": wmax,
        "sb": sb,
    }
)

# k-point grid parameters:
# we choose a large enough step
# we start at the double of the scf k-point grid
# and approximate this with 8*kppa (scales cubically)
kppa_step = 3000
kppa = 8 * calc_data_curr.kppa
start_kpt_grid = np.array(get_kpt_grid(structure, kppa))

# parameter for the convergence loop
conv_iter = 1
max_iter = 20
df_thr = 0.1  # eV
sc_thr = 0.98  # similarity coefficient
w_range = [1, 20]  # eV

# log message
print(
    f"Starting the k-point grid convergence at kppa = {kppa:d} "
    + f"({start_kpt_grid[0]:d}x{start_kpt_grid[1]:d}x{start_kpt_grid[2]:d})",
    flush=True,
)

# gather the filenames and parameters during the convergence loop
fn = []
fn_ip = []
kppa_vals = []
kpt_grids = []
df_vals = []
sc_vals = []

# starting kppa value and k-point grid
kppa_vals.append(kppa)
kpt_grids.append(start_kpt_grid)

# start timing the convergence loop
start_time = time.time()

# initial calculation and clean to output files
simple_fname, simple_ip_fname, df_init, eps_init = qe_runner.simple_ipa_run(
    calc_data_curr,
    ncores,
    nv,
    nc,
    sb,
    kppa,
    start_kpt_grid,
    wmax,
    nw,
    sigma=0.02205,
)
fn.append(simple_fname)
fn_ip.append(simple_ip_fname)
qe_helper.qe_simple_cleanup_output(id)

# convergence loop
while True:
    # iteration number log message
    print(f"Convergence iteration {conv_iter:d}", flush=True)

    # because we converge the dielectric function averaged over all
    # directions, we want to increase the k-point grid in at least two directions
    # otherwise the dielectric function converges too fast by accident,
    # i.e. in a hexagonal system we would go from a 24x24x12 to a 24x24x14 k-point grid
    kppa += kppa_step
    kpt_temp = np.array(get_kpt_grid(structure, kppa))
    while list(np.abs(kpt_temp - start_kpt_grid)).count(0) > 1:
        kppa += kppa_step
        kpt_temp = np.array(get_kpt_grid(structure, kppa))
    print(
        f"Increased k-point density to kppa = {kppa:d} "
        + f"({kpt_temp[0]:d}x{kpt_temp[1]:d}x{kpt_temp[2]:d})",
        flush=True,
    )

    # append the kppa value and k-point grid
    kppa_vals.append(kppa)
    kpt_grids.append(kpt_temp)

    # run a simple.x ipa calculation
    simple_fname, simple_ip_fname, df, eps = qe_runner.simple_ipa_run(
        calc_data_curr,
        ncores,
        nv,
        nc,
        sb,
        kppa,
        kpt_temp,
        wmax,
        nw,
        sigma=0.02205,
    )
    fn.append(simple_fname)
    fn_ip.append(simple_ip_fname)

    # update the convergence condition
    conv_cond, df_diff, sc = qe_helper.simple_conv_check(
        df, df_init, df_thr, eps, eps_init, sc_thr, w_range
    )

    # append the difference in the drude frequency and the similarity coefficient
    df_vals.append(df_diff)
    sc_vals.append(sc)

    # check if the convergence condition is fulfilled
    if conv_cond:
        print("Convergence reached.", flush=True)
        break

    # clean up the output files
    qe_helper.qe_simple_cleanup_output(id)

    # check if the maximum number of iterations has been reached
    # if so, delete all unnecessary files and raise an exception
    if conv_iter == max_iter:
        # clean up the input and output files for the simple.x calculations
        # (we only keep the last calculation)
        for f in fn[:-1]:
            if os.path.isfile(f + ".in"):
                os.remove(f + ".in")
            if os.path.isfile(f + ".out"):
                os.remove(f + ".out")

        # clean up the input and output files for the simple.x ipa calculations
        # (we only keep the last calculation)
        for f in fn_ip[:-1]:
            if os.path.isfile(f + ".in"):
                os.remove(f + ".in")
            if os.path.isfile(f + ".out"):
                os.remove(f + ".out")

        # clean up the output files
        qe_helper.qe_simple_cleanup_output(id)

        # stop the script
        raise Exception("Maximum number of iterations reached.\n")

    # prepare for the next iteration
    conv_iter += 1
    start_kpt_grid = kpt_temp
    df_init = df
    eps_init = eps

# end timing the convergence loop
conv_time = time.time() - start_time

# update the dictionary with the convergence parameters
param_dict.update(
    {
        "df_thr": df_thr,
        "sc_thr": sc_thr,
        "w_range": w_range,
        "conv_iter": conv_iter,
        "kppa_vals": kppa_vals,
        "kpt_grids": kpt_grids,
        "df_vals": df_vals,
        "sc_vals": sc_vals,
        "kppa": kppa,
        "kpt": kpt_temp,
        "df_diff": df_diff,
        "sc": sc,
        "nscf_time": nscf_time,
        "conv_time": conv_time,
    }
)

# gather the final output data
df_data_dict = qe_helper.qe_simple_save_output(id, simple_ip_fname)
data_dict.update(df_data_dict)

# update the dictionary and the cse object with the parameters and data
cse.parameters.update(param_dict)
cse.data.update(data_dict)

# remove the QE output directory (only needed for local calculations)
if job_id == 0:
    shutil.rmtree(calc_data_curr.temp_dir)

# create the database entry, i.e. save the computed structure entry in a json file
database_path = os.path.join(base_dir, database_dir)
if not os.path.exists(database_path):
    os.makedirs(database_path)
with open(database_path + f"/{id}.json", "w") as f:
    json_dict = cse.as_dict()
    json.dump(json_dict, f, cls=NumpyEncoder)

# clean up the input and output files for the simple.x calculations
# (we only keep the last calculation)
for f in fn[:-1]:
    if os.path.isfile(f + ".in"):
        os.remove(f + ".in")
    if os.path.isfile(f + ".out"):
        os.remove(f + ".out")

# clean up the input and output files for the simple.x ipa calculations
# (we only keep the last calculation)
for f in fn_ip[:-1]:
    if os.path.isfile(f + ".in"):
        os.remove(f + ".in")
    if os.path.isfile(f + ".out"):
        os.remove(f + ".out")

# clean up the output files
qe_helper.qe_simple_cleanup_output(id)

# delete the dielectric function files for all but the last k-point grid
for kppa in kppa_vals[:-1]:
    os.remove(f"{id}_kppa={kppa:d}.dat")

# log message
print("SIMPLE convergence files cleaned up.\n", flush=True)