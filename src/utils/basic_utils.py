"""
Basic utility functions are generally useful for calculations but not specific to any single code
"""

# external imports
import os
import re
import json
import textwrap
import numpy as np
from pymatgen.io.vasp.inputs import Kpoints


def ev2ha(val):
    return val / 13.6057039763 / 2


def ang2au(val):
    return val / 0.529177249


def au2ang(val):
    return val * 0.529177249


def get_kpt_grid(structure, kppa):
    """
    Generates the k-point-grid for a structure with given k-point density
    INPUT:
        structure:      The structure for which the k-point-grid should be generated
        kppa:           The k-point density in points per inverse Angstrom^3. If equal to 0, return a gamma-only grid
    OUTPUT:
        kgrid:          A 3x1 list which specifies the number of subdivision in reciprocal space in each dimension
                        (i.e., the normal way to format k-grids). The k-grid is rounded up to the nearest even number
                        to ensure good parallelization
    """

    kpts = Kpoints.automatic_density(structure=structure, kppa=kppa, force_gamma=True)
    if kppa == 0:  # for gamma-only calculations
        kgrid = [1, 1, 1]
    else:
        kgrid = [i if i % 2 == 0 else i + 1 for i in kpts.kpts[0]]
    return kgrid


# YOU NEED TO ADJUST THE BATCHJOB PART OF THIS FUNCTION FOR THE SUPERCOMPUTER
# THAT YOU USE, ELSE THIS MAY NOT WORK... THE LOCAL SETUP SHOULD WORK.
def start_calc(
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
):
    """
    Writes the .lsf file for a given workflow.
    INPUT:
        base_dir:       path to the main directory
        job_tag:        tag for the jobs
        lsf_name:       name of the .lsf file
        calc_dir:       name of the calculation directory
        database_dir:   name of the database directory
        script_names:   arrays with names of workflows that will be processed in the given order (must be in workflow dictionary)
        ncores:         number of cores requested
        memory:         maximum required memory
        material_id:    Database ID
        cse:            ComputedStructureEntry object with the material data
    OUTPUT:
        lsf_name:       name of the .lsf file
    """

    # log message
    print(material_id, flush=True)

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

    # our cluster uses the IBM Spectrum LSF system
    # the following lines write the BSUB-lsf file
    # CHANGE THIS ACCORDING TO YOUR OWN SETUP
    f = open(lsf_name + ".lsf", "w")
    f.write(
        textwrap.dedent(
            f"""\
        #!/bin/bash
        #BSUB -q BatchXL
        #BSUB -R "mem > {memory:d} span[hosts=1]"
        #BSUB -oo {material_id:s}_%J.log
        #BSUB -eo {material_id:s}_%J.log
        #BSUB -J {job_tag:s}
        #BSUB -n {ncores:d}
        pwd
        date
        """
        )
    )
    # we don't do 'conda activate base' here as it is already loaded in your terminal on the cluster
    f.write(f'export PYTHONPATH="{base_dir:s}"\n')
    for wf in script_names:
        f.write(
            f"python3 {base_dir:s}/src/workflows/{wf:s}.py {base_dir:s} {ncores:d} {material_id:s} {database_dir:s}\n"
        )
    f.write("date")
    f.close()
    
    # submit the job
    os.system(f"bsub < {lsf_name:s}.lsf")
    
    # go back to the main directory
    os.chdir(base_dir)
    

def get_job_id():
    """
    Get the job ID from the log file of the calculation.
    This function assumes that we are in the calculation directory.
    OUTPUT:
        job_id:         job ID
    """
    
    # get all log file names
    log_files = [f for f in os.listdir() if f.endswith(".log")]
    
    # find the job with the highest ID
    try:
        temp_job_ids = [int(re.findall(r"\d+", f)[-1]) for f in log_files]
        job_id = np.max(temp_job_ids, initial=0)
    except:
        job_id = 0
    print(f"Job ID: {job_id}")
    if job_id == 0:
        print("No log-file found. Temporary files are stored in the calculation directory.", flush=True)
    return job_id


class NumpyEncoder(json.JSONEncoder):
    """
    Special json encoder for numpy types
    """

    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return json.JSONEncoder.default(self, obj)
