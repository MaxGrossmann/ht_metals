"""
This script can start calculations for some simple (elemental) metals 
with different interband broadenings (100 meV, 200 meV, and 300 meV).
"""

# external imports
import os
import json
import time
import numpy as np
from pymatgen.entries.computed_entries import ComputedStructureEntry

# local imports
import src.utils.basic_utils as basic_utils

# number of cores per job
ncores = 16

# requested job memory
memory = 64000 # MB

# calculation workflow defined through script names (see "/src/workflows")
# possible workflows differ in their interband broadening:
#   "alexandria_ht_mdf_100meV"
#   "alexandria_ht_mdf_200meV"
#   "alexandria_ht_mdf_300meV"
script_names = ["alexandria_ht_mdf_100meV"]

# name of the calculation directory
calc_dir = "calc_simple_metals_100meV"

# tag for the jobs
job_tag = "simple_metals_100meV"

# LSF file name
lsf_name = "simple_metals_job_100meV"

# get the base directory so each script knows where the source directory is
base_dir = os.getcwd()

# get a list of the names of simple metals
metal_files = [data for data in os.listdir("simple_metals") if data.endswith(".json")]
num_mats = len(metal_files)

# name of the database directory
database_dir = "database_simple_metals_100meV"
os.makedirs(database_dir, exist_ok=True)

# loop over all materials in each site group
curr_idx = 0
while curr_idx < num_mats:

    # to keep track of the current material
    filepath = os.path.join("simple_metals", metal_files[curr_idx])
    cse = ComputedStructureEntry.from_dict(json.load(open(filepath)))
    
    # material id
    material_id = metal_files[curr_idx].split(".")[0]

    # check if a calculation directory for this material exists, if so skip it
    if os.path.exists(os.path.join(calc_dir, material_id)):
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
        f.write(f"{material_id:s}: {curr_idx + 1:d} of {num_mats:d}\n")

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
