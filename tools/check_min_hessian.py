#!/usr/bin/env python
"""
check_min_hessian
-----------------
Phase 6.2, criterion 4: is the minimum of the fitted force field a true
minimum? The script

1. builds calc/prmtop and calc/inpcrd with tleap from the leap input (which
   loads the fitted frcmod);
2. minimizes with sander until the RMS gradient reaches --drms (at most
   --maxcyc cycles), with the fixed atoms restrained as in CDAT, the
   dielectric constant of the QM log, and an ASCII restart file
   (ntxo = 1); it stops unless sander converged (no maxcyc stop, RMS at
   most --rms-limit);
3. writes the minimized coordinates in the format nab's getxyz() reads
   (getxyz() reads an Amber restart file as wrong coordinates, without an
   error) and runs a nab program that reads them, checks the atom count,
   writes the gradient (the RMS over the free atoms must be finite and at
   most --rms-limit, which also confirms that nab's GB settings match
   sander's) and has nmode write the mass-weighted Hessian
   (calc/hessian.mat, cluster nmode patch);
4. takes the free-atom block of the Hessian, projects out the rigid motions
   that the fixed atoms leave free (none for 3 or more non-collinear fixed
   atoms; 3 translations and 3 rotations for none; 3 rotations about the
   atom for one; the rotation about their axis for collinear ones), and
   prints the lowest 10 eigenvalues with their frequencies.

Exit status: 0 when every eigenvalue is finite and > 0, 1 when one is <= 0,
2 when a step failed or the Hessian or its eigenvalues are not finite.
Program output goes to check_min_hessian.log next to the leap
input; the files are calc/check_min.* and calc/check_hessian*.

Usage, in a shell with AmberTools (tleap, sander) and AmberClassic (nab):
    python check_min_hessian.py --leap-in MOL.in --log MOL.log --pdb MOL.pdb \\
        [--fixed-atoms fixedatoms.txt] [--maxcyc 20000] [--drms 1e-4] [--rms-limit 1e-3]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import calculate  # noqa: E402
import constants as co  # noqa: E402
from calculators import AmberCalculator, read_sander_final, run_shell  # noqa: E402
from utilities import AmberUtilities, GaussLog  # noqa: E402

PRMTOP = os.path.join("calc", "prmtop")
INPCRD = os.path.join("calc", "inpcrd")
MIN_IN = os.path.join("calc", "check_min.in")
MIN_ENE = os.path.join("calc", "check_min.ene")
MIN_RST = os.path.join("calc", "check_min.rst")
MIN_XYZ = os.path.join("calc", "check_min.xyz")
GRADIENT = os.path.join("calc", "check_min.grad")
NAB_IN = os.path.join("calc", "check_hessian.nab")
NAB_BIN = os.path.join("calc", "check_hessian")
HESSIAN = os.path.join("calc", "hessian.mat")
LOG = "check_min_hessian.log"

FREQ_FACTOR = 108.587    # cm^-1 per sqrt(kcal/mol/A^2/amu), as in utilities.AmberHess
COLLINEAR_TOL = 1e-3     # A; fixed atoms closer than this to one line are collinear
RANK_TOL = 1e-8          # relative singular value below which a rigid motion is dependent

NAB_PROGRAM = """molecule m;
float x[{size}], g[{size}], energy;
int n, i, iter;
file f;

m = getpdb("{pdb}");
readparm(m, "{prmtop}");
mm_options( "cut=15., ntpr=1, nsnb=99999, gb=1, epsext={epsext:.6f}, rgbmax=15." );
mme_init( m, NULL, "::Z", x, NULL);

getxyz("{xyz}", n, x);
if( n != m.natoms ){{
    printf("getxyz read %d atoms from {xyz}; the molecule has %d\\n", n, m.natoms);
    exit(1);
}}
iter = 1;
energy = mme( x, g, iter );
f = fopen("{gradient}", "w");
for( i = 1; i <= 3*m.natoms; i++ ){{
    fprintf(f, "%.10e\\n", g[i]);
}}
fclose(f);

nmode( x, 3*m.natoms, mme2, 0, 0, 0.0, 0.0, 0);
"""


# -- inputs and file formats -------------------------------------------------

def sander_input(maxcyc, drms, epsilon, fixed_atoms):
    """The CDAT minimization input, with `drms` and an ASCII restart file (ntxo = 1)."""
    text = AmberUtilities.sander_min_input(maxcyc, AmberCalculator.MIN_CYCLES[1], epsilon,
                                           sorted(fixed_atoms) or None)
    return text.replace(" &cntrl\n", " &cntrl\n  ntxo      = 1,\n  drms      = {:g},\n".format(drms), 1)


def nab_program(pdb, prmtop, xyz, gradient, epsilon, natom):
    """The nab program: the energy set up as for CDAT (NAB_HESSIAN), at the coordinates in `xyz`."""
    return NAB_PROGRAM.format(size=3 * natom, pdb=pdb, prmtop=prmtop, xyz=xyz,
                              gradient=gradient, epsext=epsilon)


def read_rst7(path):
    """
    Coordinates (natom x 3) of an ASCII Amber restart file, read in its fixed
    12-character fields: two fields touch when a value is large and negative.
    """
    with open(path) as f:
        lines = f.read().splitlines()
    natom = int(lines[1].split()[0])
    values = []
    for line in lines[2:]:
        values.extend(float(line[i:i + 12]) for i in range(0, len(line), 12)
                      if line[i:i + 12].strip())
        if len(values) >= 3 * natom:
            break
    if len(values) < 3 * natom:
        raise ValueError("{} holds {} coordinates for {} atoms".format(path, len(values), natom))
    return np.array(values[:3 * natom]).reshape(natom, 3)


def write_getxyz(path, coords):
    """
    Write coordinates for nab's getxyz(): the atom count, then one atom per
    line in three 20-character fields (putxyz() writes %20.15f, which takes
    21 characters for values below -1000; %20.10f fits).
    """
    with open(path, "w") as f:
        f.write("{:6d}\n".format(len(coords)))
        for x, y, z in coords:
            f.write("{:20.10f}{:20.10f}{:20.10f}\n".format(x, y, z))


def read_gradient(path, natom):
    """The gradient the nab program wrote, one value per line, as natom x 3."""
    values = np.loadtxt(path, dtype=float).ravel()
    if values.size != 3 * natom:
        raise ValueError("{} holds {} values for {} atoms".format(path, values.size, natom))
    return values.reshape(natom, 3)


def read_prmtop_masses(path):
    """The atomic masses (amu) in the %FLAG MASS section of a prmtop."""
    masses = []
    with open(path) as f:
        section = False
        for line in f:
            if line.startswith("%FLAG"):
                section = line.split()[1] == "MASS"
            elif section and not line.startswith("%"):
                masses.extend(float(x) for x in line.split())
    return np.array(masses)


def read_hessian(path):
    """The mass-weighted Hessian nmode wrote, in kcal/mol/A^2/amu."""
    hessian = AmberUtilities.read_hessian(path).hessian      # kJ/mol/A^2/amu
    return hessian * co.HARTREE_TO_KCALMOL / co.HARTREE_TO_KJMOL


# -- the criterion -----------------------------------------------------------

def free_rms(gradient, fixed_atoms):
    """RMS of the gradient components of the free atoms (fixed: 1-based indices)."""
    free = [i for i in range(len(gradient)) if i + 1 not in fixed_atoms]
    return float(np.sqrt(np.mean(gradient[free] ** 2)))


def rigid_generators(coords, masses, fixed_atoms):
    """
    The rigid motions of the free atoms that the fixed atoms leave free, at
    `coords`, as mass-weighted displacements (sqrt(m) times the Cartesian
    displacement) over the free atoms, one column each: 3 translations and
    3 rotations about the centre of mass without fixed atoms, 3 rotations
    about the fixed atom for one, the rotation about their axis for
    collinear fixed atoms, none otherwise. Returns (matrix, description).
    """
    fixed = sorted(a - 1 for a in fixed_atoms)
    free = [i for i in range(len(coords)) if i + 1 not in fixed_atoms]
    r = coords[free]
    axes = np.eye(3)
    if not fixed:
        centre = np.average(coords, axis=0, weights=masses)
        motions = [np.tile(e, (len(free), 1)) for e in axes] + [np.cross(e, r - centre) for e in axes]
        kind = "no fixed atoms: 3 translations and 3 rotations"
    elif len(fixed) == 1:
        motions = [np.cross(e, r - coords[fixed[0]]) for e in axes]
        kind = "1 fixed atom: 3 rotations about it"
    else:
        points = coords[fixed]
        _, s, vt = np.linalg.svd(points - points.mean(axis=0))
        if s[1] > COLLINEAR_TOL:
            return np.zeros((3 * len(free), 0)), \
                "{} non-collinear fixed atoms: no rigid motion".format(len(fixed))
        motions = [np.cross(vt[0], r - points[0])]
        kind = "{} collinear fixed atoms: 1 rotation about their axis".format(len(fixed))
    sqrt_m = np.sqrt(masses[free])[:, None]
    return np.column_stack([(m * sqrt_m).ravel() for m in motions]), kind


def free_eigenvalues(hessian, coords, masses, fixed_atoms):
    """
    Ascending eigenvalues of the free-atom block H_FF of the mass-weighted
    Hessian with the rigid motions of rigid_generators projected out: those
    of Q^T H_FF Q, with Q an orthonormal basis of their orthogonal
    complement. Returns (eigenvalues, number of motions removed, description).
    """
    free = [i for i in range(len(coords)) if i + 1 not in fixed_atoms]
    idx = np.array([3 * i + k for i in free for k in range(3)])
    h_ff = hessian[np.ix_(idx, idx)]
    h_ff = (h_ff + h_ff.T) / 2.0
    generators, kind = rigid_generators(coords, masses, fixed_atoms)
    if generators.shape[1] == 0:
        return np.linalg.eigvalsh(h_ff), 0, kind
    u, s, _ = np.linalg.svd(generators, full_matrices=True)
    rank = int(np.sum(s > RANK_TOL * s.max()))
    q = u[:, rank:]
    return np.linalg.eigvalsh(q.T.dot(h_ff).dot(q)), rank, kind


def frequencies(eigenvalues):
    """Signed frequencies (cm^-1) of mass-weighted eigenvalues in kcal/mol/A^2/amu."""
    eigenvalues = np.asarray(eigenvalues, dtype=float)
    return np.sign(eigenvalues) * FREQ_FACTOR * np.sqrt(np.abs(eigenvalues))


# -- the run -----------------------------------------------------------------

def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--leap-in", required=True, help="tleap input that loads the fitted frcmod")
    parser.add_argument("--log", required=True, help="Gaussian log of the QM reference (dielectric)")
    parser.add_argument("--pdb", required=True, help="pdb of the molecule for nab's getpdb()")
    parser.add_argument("--fixed-atoms", help="fixed atoms, one 1-based index per line")
    parser.add_argument("--maxcyc", type=int, default=20000)
    parser.add_argument("--drms", type=float, default=1e-4)
    parser.add_argument("--rms-limit", type=float, default=1e-3)
    return parser.parse_args(argv)


def fail(message):
    print("FAILED: " + message, file=sys.stderr)
    return 2


def main(argv=None):
    args = parse_args(argv)
    leap_in = os.path.abspath(args.leap_in)
    work = os.path.dirname(leap_in)
    log_path = os.path.join(work, LOG)
    open(log_path, "w").close()

    def run(command):
        return run_shell(command, work, log_path)

    def path(rel):
        return os.path.join(work, rel)

    def remove(*rels):
        for rel in rels:
            if os.path.isfile(path(rel)):
                os.remove(path(rel))

    epsilon = GaussLog(os.path.abspath(args.log)).solvent_epsilon()
    fixed = set()
    if args.fixed_atoms:
        if not os.path.isfile(args.fixed_atoms):
            return fail("no fixed-atoms file {}".format(args.fixed_atoms))
        fixed = calculate.load_fixed_atoms(os.path.abspath(args.fixed_atoms))
    pdb = os.path.relpath(os.path.abspath(args.pdb), work)
    print("Leap input {}, dielectric constant {:g}, {} fixed atom(s).".format(
        leap_in, epsilon, len(fixed)))

    # 1. topology
    os.makedirs(path("calc"), exist_ok=True)
    remove(PRMTOP, INPCRD)
    run("tleap -f {}".format(os.path.basename(leap_in)))
    if not (os.path.isfile(path(PRMTOP)) and os.path.isfile(path(INPCRD))):
        return fail("tleap did not write {} and {} (see {})".format(PRMTOP, INPCRD, log_path))

    # 2. minimization
    remove(MIN_ENE, MIN_RST)
    with open(path(MIN_IN), "w") as f:
        f.write(sander_input(args.maxcyc, args.drms, epsilon, fixed))
    ref = " -ref {}".format(INPCRD) if fixed else ""
    status = run("sander -O -i {} -o {} -p {} -c {} -r {}{}".format(
        MIN_IN, MIN_ENE, PRMTOP, INPCRD, MIN_RST, ref))
    bomb, capped, final = read_sander_final(path(MIN_ENE))
    if status or bomb or final is None or not np.all(np.isfinite(final)) \
            or not os.path.isfile(path(MIN_RST)):
        return fail("sander crashed or blew up (status {}; see {})".format(status, MIN_ENE))
    if capped or final[1] > args.rms_limit:
        return fail("sander did not converge: {}RMS gradient {:.3e} > {:g} (see {})".format(
            "stopped at maxcyc {}, ".format(args.maxcyc) if capped else "",
            final[1], args.rms_limit, MIN_ENE))
    print("sander: converged, RMS gradient {:.3e} kcal/mol/A.".format(final[1]))

    # 3. nab at the minimized coordinates
    coords = read_rst7(path(MIN_RST))
    masses = read_prmtop_masses(path(PRMTOP))
    if len(masses) != len(coords):
        return fail("{} has {} masses for {} atoms".format(PRMTOP, len(masses), len(coords)))
    write_getxyz(path(MIN_XYZ), coords)
    remove(GRADIENT, HESSIAN)
    with open(path(NAB_IN), "w") as f:
        f.write(nab_program(pdb, "./" + PRMTOP, MIN_XYZ, GRADIENT, epsilon, len(coords)))
    if run("nab -v {} -o {}".format(NAB_IN, NAB_BIN)):
        return fail("nab could not compile {} (see {})".format(NAB_IN, log_path))
    if run("./" + NAB_BIN) or not os.path.isfile(path(GRADIENT)):
        return fail("the nab program failed (see {})".format(log_path))
    rms = free_rms(read_gradient(path(GRADIENT), len(coords)), fixed)
    print("nab: free-atom RMS gradient {:.3e} kcal/mol/A.".format(rms))
    if not np.isfinite(rms) or rms > args.rms_limit:
        return fail("nab's free-atom RMS gradient {:.3e} is not finite or > {:g}: nab did "
                    "not read the minimized coordinates, or its energy differs from sander's"
                    .format(rms, args.rms_limit))
    if not os.path.isfile(path(HESSIAN)):
        return fail("nmode wrote no {} (AmberTools not patched? see {})".format(HESSIAN, log_path))

    # 4. the free-atom Hessian
    try:
        hessian = read_hessian(path(HESSIAN))
        if not np.all(np.isfinite(hessian)):
            return fail("Hessian contains non-finite values (see {})".format(HESSIAN))
        eigenvalues, removed, kind = free_eigenvalues(hessian, coords, masses, fixed)
    except np.linalg.LinAlgError as exc:
        return fail("Hessian diagonalization failed (see {}): {}".format(HESSIAN, exc))
    if not np.all(np.isfinite(eigenvalues)):
        return fail("free-atom Hessian eigenvalues are not finite (see {})".format(HESSIAN))
    print("Free-atom Hessian: {} x {}; {} ({} removed).".format(
        3 * (len(coords) - len(fixed)), 3 * (len(coords) - len(fixed)), kind, removed))
    print("Lowest eigenvalues (kcal/mol/A^2/amu) and frequencies (cm^-1):")
    for i, (value, freq) in enumerate(zip(eigenvalues[:10], frequencies(eigenvalues[:10])), 1):
        print("  {:3d}  {:14.6e}  {:10.2f}".format(i, value, freq))
    negative = int(np.sum(eigenvalues <= 0.0))
    if negative:
        print("NOT A MINIMUM: {} of {} eigenvalues <= 0.".format(negative, len(eigenvalues)))
        return 1
    print("MINIMUM: all {} eigenvalues > 0.".format(len(eigenvalues)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
