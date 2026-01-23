"""
Functions that write input files for QE (but don't actually run them)
"""

# external imports
import textwrap
import numpy as np

# local imports
import src.utils.qe_helper as qe_helper


def write_pw(
    calc_data,
    occupations="smearing",
    disk_io="medium",
    input_dft="pbe",
    noinv=False,
    nosym=False,
    diagonalization="david",
    kpoints_mode="automatic",
    shift=[0, 0, 0],
    n_bands=0,
    output_filename=None,
):
    """
    Writes the input file for a pw.x calculation, optimized for metals.
    It is a bit more sophisticated than the standard pymatgen implementation.
    INPUT:
        calc_data:          calc_data of the calculation which should be run
        For the other inputs, see the pw.x documentation
    OUTPUT:
        output_filename:    Name of the written input file
    """

    if output_filename is None:
        output_filename = (
            "pw_"
            + calc_data.identifier
            + "_"
            + calc_data.calc_type
            + "_k"
            + str(calc_data.kppa)
            + "_E"
            + str(round(calc_data.pw_cutoff))  # cutoff should be an integer
        )
    else:
        output_filename = output_filename
    pseudo = {}
    for elem in calc_data.structure.types_of_species:
        pseudo[elem.name] = elem.name + ".upf"
    k_points_grid = calc_data.k_points_grid
    control = {
        "calculation": calc_data.calc_type,
        "prefix": calc_data.identifier,
        "outdir": calc_data.temp_dir,
        "pseudo_dir": calc_data.pseudo,
        "disk_io": disk_io,
    }
    system = {
        "input_dft": input_dft,
        "ecutwfc": calc_data.pw_cutoff,
        "occupations": occupations,
        "degauss": calc_data.degauss,
        "smearing": "cold",
        "noinv": noinv,
        "nosym": nosym,
    }
    if n_bands == 0:
        system.update(
            {
                "nbnd": int(
                    np.ceil(
                        np.max(
                            [
                                qe_helper.qe_get_electrons(calc_data),
                                8,
                            ]
                        )
                    )
                ),
            }
        )
    else:
        system.update({"nbnd": n_bands})
    if calc_data.ibrav != 0:
        system.update(calc_data.ibrav)    
    # TODO: reduce the convergence threshold for larger unit cells (those with more than 10 atoms)
    electrons = {
        "electron_maxstep": 200,
        "conv_thr": 1e-10,
        "diagonalization": diagonalization,
    }
    electrons.update({"mixing_beta": 0.6})
    if calc_data.calc_type == "nscf":
        electrons.update({"diago_full_acc": True})
        electrons.update({"diago_thr_init": 5e-6})
    input = qe_helper.qe_PWInput(
        calc_data.structure,
        pseudo=pseudo,
        kpoints_grid=k_points_grid,
        control=control,
        system=system,
        electrons=electrons,
        kpoints_mode=kpoints_mode,
        kpoints_shift=shift,
    )
    input.write_file(output_filename + ".in")
    return output_filename


def write_simple(
    calc_data,
    nv,
    nc,
    sb,
    n_kpt,
):
    """
    Writes the input file for a simple.x calculation.
    INPUT:
        calc_data:          calc_data of the calculation which should be run
        nv:                 Number of valence bands
        nc:                 Number of conduction bands
        sb:                 Simple basis functions threshold
        n_kpt:              Number of k-points in each direction (array of length 3)
    OUTPUT:
        output_filename:    Name of the written input file
    """

    output_filename = (
        "simple_" + f"sb={sb:1.0E}_" + f"kpt={n_kpt[0]:d}x{n_kpt[1]:d}x{n_kpt[2]:d}"
    )
    input = textwrap.dedent(
        f"""\
    &inputsimple
    prefix='{calc_data.identifier:s}'
    outdir='{calc_data.temp_dir:s}'
    calc_mode=1
    num_nbndv={nv:d}
    num_val={nv:d}
    num_cond={nc:d}
    s_bands={sb:.6f}
    nkpoints(1)={n_kpt[0]:d}
    nkpoints(2)={n_kpt[1]:d}
    nkpoints(3)={n_kpt[2]:d}
    nonlocal_commutator=.true.
    /
    """
    )
    with open(output_filename + ".in", "w") as f:
        f.write(input)
    return output_filename


def write_simple_ip(
    calc_data,
    sb,
    n_kpt,
    w_max,
    nw,
    sigma=0.00735,
):
    """
    Writes the input file for a simple_ip.x calculation.
    INPUT:
        calc_data:              calc_data of the calculation which should be run
        sb:                     Simple basis functions threshold (only used in the file name)
        n_kpt:                  Number of k-points in each direction (array of length 3)
        w_max:                  Highest frequency point for the dielectric function in Ha
        nw:                     Number of frequency points
        sigma:                  Smearing width for the interband transitions, default is 100 meV
    OUTPUT:
        output_filename:        Name of the written input file
    """

    output_filename = (
        "simple_ip_" + f"sb={sb:1.0E}_" + f"kpt={n_kpt[0]:d}x{n_kpt[1]:d}x{n_kpt[2]:d}"
    )
    input = textwrap.dedent(
        f"""\
    &inputsimpleip
    simpleip_in%prefix = '{calc_data.identifier:s}'
    simpleip_in%outdir = '{calc_data.temp_dir:s}'
    simpleip_in%interp_grid(1) = {n_kpt[0]:d}
    simpleip_in%interp_grid(2) = {n_kpt[1]:d}
    simpleip_in%interp_grid(3) = {n_kpt[2]:d}
    simpleip_in%fermi_degauss = 0.02205
    simpleip_in%fermi_ngauss = -1
    simpleip_in%drude_degauss = 0.00735
    simpleip_in%wmin = 0.0 
    simpleip_in%wmax = {2*w_max:.6f}
    simpleip_in%nw = {nw:d}
    simpleip_in%inter_broadening = {sigma:.5f}	
    simpleip_in%intra_broadening = 0.00735
    simpleip_in%nonlocal_commutator=.true.
    /
    """
    )
    with open(output_filename + ".in", "w") as f:
        f.write(input)
    return output_filename
