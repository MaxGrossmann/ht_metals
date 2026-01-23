"""
This script is for testing purposes only.
It will just start a calculation for one material and then stop.
The final output will be saved in a test database directory.
"""

# external imports
import os
import re
import json
import pickle
import shutil
import textwrap


# number of cores (do not exceed the number of cores on your machine)
ncores = 16

# calculation workflow defined through script names (see "/src/workflows")
script_names = ["alexandria_ht_mdf"]

# name of the calculation directory
calc_dir = "calc"

# get the base directory so each script knows where the source directory is
base_dir = os.getcwd()

# get a list of the names of all files with structures from the alexandria database
metal_files = [data for data in os.listdir("alexandria") if data.endswith(".pkl")]

# sort the list by the number of sites in the unit cell and then by the part number
metal_files.sort(key=lambda x: [int(m) for m in re.findall(r"\d+", x)])

# we just use the first file for the test script
file = metal_files[0]

# list of material structures from the file
with open(os.path.join("alexandria", file), "rb") as f:
    materials = pickle.load(f)

# database directory name
database_dir = f"test_database"

# we just use a random material for the test script
cse = materials[0]

# material id
material_id = cse.data["mat_id"]

# log message
print(f"\nStarting calculation for material {material_id:s}", flush=True)

# check if a calculation directory exists for this material, if so, delete it
# this is only necessary for testing purposes, otherwise we would skip this material.
if os.path.exists(os.path.join(calc_dir, material_id)):
    shutil.rmtree(os.path.join(calc_dir, material_id))

# setup the directory
if not os.path.exists(os.path.join(calc_dir, material_id)):
    # create directory
    os.makedirs(os.path.join(calc_dir, material_id))

# save the computed structure to a file in the calculation directory
if not os.path.exists(os.path.join(calc_dir, material_id, "cse.pkl")):
    # save the structure to a file inside the calculation directory
    with open(os.path.join(calc_dir, material_id, "cse.json"), "w") as f:
        json_dict = cse.as_dict()
        json.dump(json_dict, f)

# go to the calculation directory
os.chdir(os.path.join(base_dir, calc_dir, material_id))

# we create a bash script for the job
f = open("alexandria_job.bash", "w")
f.write(
    textwrap.dedent(
        f"""\
    #!/bin/bash
    pwd
    date
    """
    )
)
# we don't do 'conda activate base' here as it is already loaded in your terminal on the cluster
f.write(f'export PYTHONPATH="{base_dir:s}"\n')
for wf in script_names:
    f.write(
        f"python3 {base_dir:s}/src/workflows/{wf:s}.py {base_dir:s} {ncores:d} {material_id:s} {database_dir:s} local\n"
    )
f.write("date")
f.close()

# run the bash script
os.system(f"bash alexandria_job.bash")

# log message
print(f"Finished calculation for material {material_id:s}\n", flush=True)