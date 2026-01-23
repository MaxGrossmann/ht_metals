"""
This script will restart failed calculations.
To use this, you must have run the notebook "ht_control.ipynb" in the analysis directory.
We ignore out of memory errors and only restart calculations that failed due to an I/O error.
Do not stop this script while it is running, as it will not be able to restart the calculations
that were running at that time.
"""

# external imports
import os
import re
import time
import shutil
import pickle
import numpy as np

# local imports
import src.utils.basic_utils as basic_utils

# load a list of the materials that failed and which we want to restart
# (run the notebook "ht_control.ipynb" in the analysis directory to create this list)
restart_mats = set(np.loadtxt("analysis/errors/recalc_ids.txt", dtype=str))

# number of cores per job
ncores = 16

# requested job memory
memory = 64000  # MB

# calculation workflow defined through script names (see "/src/workflows")
script_names = [
    "alexandria_ht_mdf",
]

# name of the calculation directory
calc_dir = "calc"

# tag for the jobs
job_tag = "Alexandria"

# LSF file name
lsf_name = "alexandria_job"

# get the base directory so each script knows where the source directory is
base_dir = os.getcwd()

# get a list of the names of all files with structures from the alexandria database
metal_files = [data for data in os.listdir("alexandria") if data.endswith(".pkl")]

# sort the list by the number of sites in the unit cell and then by the part number
metal_files.sort(key=lambda x: [int(m) for m in re.findall(r"\d+", x)])

# large loop over all site groups
for file in metal_files:

    # list of material structures from the file
    with open(os.path.join("alexandria", file), "rb") as f:
        materials = pickle.load(f)

    # number of materials in the group
    num_mats = len(materials)
    
    # database directory name
    matches = re.findall(r"\d+", file)
    num_sites = int(matches[0])
    part = int(matches[1])
    database_dir = f"database_nsite_{num_sites:d}_part_{part:d}"

    # loop over all materials in each site group
    curr_idx = 0
    while curr_idx < num_mats:

        # to keep track of the current material
        cse = materials[curr_idx]
        
        # material id
        material_id = cse.data["mat_id"]

        # check if we want to restart this calculation
        if material_id not in restart_mats:
            curr_idx += 1
            continue

        # check for control instructions
        if os.path.isfile("control/stop"):
            print("Stopping!")
            break
        if os.path.isfile("control/pause"):
            print("Paused!")
            time.sleep(60)
            continue

        # print the current calculation number and material
        with open("control/current_idx", "w") as f:
            f.write(f"{material_id:s}: {curr_idx + 1:d} of {num_mats:d} with {num_sites:d} sites (part {part:d})\n")
            f.write(f"Writing results into database_nsite_{num_sites:d}_part_{part:d}...")

        # total number of cores we want/can use
        ncores_total = np.loadtxt("control/ncores")

        # find out if any jobs can be started
        # (this only works for our IBM LSF job system..)
        ncores_curr = os.popen(f"bjobs -sum -J {job_tag:s}").read()
        ncores_curr = ncores_curr.split("\n")
        ncores_curr = ncores_curr[1].split()
        ncores_curr = sum(int(x) for x in ncores_curr)

        # check and print the current status
        max_jobs = int(ncores_total / ncores)
        curr_jobs = int(ncores_curr / ncores)
        print(
            f"Currently {curr_jobs:d} out of {max_jobs:d} possible jobs are running.\n",
            flush=True,
        )

        # start a calculation if possible
        if curr_jobs < max_jobs:
            # check if a calculation directory for this material exists, if so delete it
            if os.path.exists(os.path.join(calc_dir, material_id)):
                print(f"Deleting previous calculation of {material_id:s}.")
                shutil.rmtree(os.path.join(calc_dir, material_id))
            # start the calculation (create a new directory and a new lsf file for the calculation)
            basic_utils.start_calc(
                base_dir,
                job_tag,
                lsf_name,
                calc_dir,
                database_dir, 
                script_names, 
                ncores,
                memory,
                material_id, 
                cse, 
            )
            curr_idx += 1
        else:
            print(
                "All slots are filled, waiting for calculations to finish...\n", flush=True
            )
            time.sleep(60)