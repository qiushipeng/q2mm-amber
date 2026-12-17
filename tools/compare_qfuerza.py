#!/usr/bin/env python3
"""
Select the bond and angle force constants for the two stages of a TSFF fit,
from QFUERZA estimates.

Run src/qfuerza.py on the frcmod twice, with the same MOL2 and Gaussian log:
once as it is (raw) and once with --invert (the TS eigenvalue made positive,
as RDAT -gh -i does). This script lists, for each bond and angle force
constant, the current value and both estimates, and marks the term for the
two stages of the QFUERZA paper (J. Chem. Theory Comput. 2026, 22, 469,
SI section S.4):

Stage 1, unmodified eigenmatrix fitting (RDAT -geigz, CDAT -ageig):
    every term with a custom atom type. With --stage1-min, only the
    custom-type terms whose QFUERZA estimate differs from the current value
    by at least that percent.

Stage 2, modified eigenmode fitting (RDAT -geigz -i 4500, CDAT -ageig):
    the custom-type terms whose inverted and raw estimates differ by at
    least --stage2-min (default 1 mdyn/A for a bond and 1 mdyn A/rad^2 for an
    angle, about 72 in frcmod units). These terms are likely to affect the
    reaction coordinate. Reset them to their inverted estimates after stage 1,
    and fit only them.

qfuerza keeps the input value of a term that it cannot estimate (no
matching interaction in the MOL2, or no valid projection). An estimate
equal to the current value is therefore reported as missing. A term with an
inverted estimate and no raw estimate had no valid raw projection, usually a
negative curvature along the reaction coordinate. It goes to stage 2 for any
--stage2-min. A custom-type term that the criteria cannot decide is CHECK.

--stage2-add and --stage2-remove override the criteria for the terms that
they name, for example the angle at a transferring atom. Without an
inverted file (a minimum), there is no stage 2.

With -m and -gl, the mol2 and Gaussian log of the qfuerza runs, the
ts_per_mdyn column gives the TS-mode sensitivity of each term: the change of
C_11, the MM curvature along QM mode 1 (kJ/mol/A^2/amu), when the force
constant changes by 1 mdyn/A (bond) or 1 mdyn A/rad^2 (angle). C_11 is the
datum that RDAT -geigz -i 4500 adds to the stage-1 data (the modified
eigenmode fitting of SI S.4). Mode 1 comes from calculate.reference_modes,
the modes that CDAT -ageig projects on, so give the --modes of the loop.in
RDAT and CDAT lines. The column is information only: the criteria do not
use it.

Usage:
    python3 compare_qfuerza.py MOL.frcmod MOL_qf_raw.frcmod MOL_qf_inv.frcmod \\
        -a MOL_atom_report.csv [--stage1-min 0] [--stage2-min 1] \\
        [--stage2-units mdyn] [--stage2-add TERM ...] [--stage2-remove TERM ...] \\
        [-m MOL.mol2 -gl MOL.log [--modes printed]] [-o selection.csv]
"""

import argparse
import contextlib
import csv
import logging
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import constants as co  # noqa: E402
from utilities import AmberUtilities, GaussLog, Mol2, is_same_type_DOF  # noqa: E402

FORCE_CONSTANTS = ("bf", "af")
COLUMNS = ("row", "type", "params", "current", "qfuerza_raw", "qfuerza_inv",
           "change_%", "inv_raw_mdyn", "inv_raw_%", "ts_per_mdyn", "custom", "stage1",
           "stage2", "note")

# 1 mdyn/A (bond) or 1 mdyn A/rad^2 (angle) in frcmod units: 143.93 kcal/mol/A^2
# (or kcal/mol/rad^2), halved because Amber writes the energy as K (x - x0)^2.
MDYN = 71.97

# Default criteria: the QFUERZA paper.
STAGE1_MIN = 0.0        # percent; 0 puts every custom-type term in stage 1
STAGE2_MIN = 1.0        # in STAGE2_UNITS
STAGE2_UNITS = "mdyn"
UNITS = {
    "mdyn": "mdyn/A (bond) or mdyn A/rad^2 (angle)",
    "frcmod": "kcal/mol/A^2 (bond) or kcal/mol/rad^2 (angle)",
    "percent": "% of the inverted estimate",
}

# The TS-mode column (-m, -gl). kcal to kJ, with the ratio qfuerza.py uses.
KJ_PER_KCAL = co.HARTREE_TO_KJMOL / co.HARTREE_TO_KCALMOL
# The --modes sources of calculate.py (calculate.MODE_SOURCES).
MODE_SOURCES = ("printed", "archive")
# Mode 1 is a TS mode only below this eigenvalue (AU/amu, about -5 cm^-1), the
# limit that qfuerza.py's --invert also uses.
TS_EIGENVALUE = -1e-6
# An angle whose sine is below this is linear, as in qfuerza.py.
LINEAR_SIN = 1e-8


def read_custom_types(atom_report):
    """Final types of the custom-category atoms in a build_tsff.py atom report."""
    with open(atom_report, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows or not {"category", "final_type"} <= set(rows[0]):
        raise ValueError("{} is not a build_tsff.py atom report".format(atom_report))
    return {r["final_type"] for r in rows if r["category"] == "custom"}


def force_constants(path):
    """{frcmod row: (ptype, atom types, value)} of the bond and angle force constants."""
    return {p.ff_row: (p.ptype, tuple(t.strip() for t in p.atom_types), p.value)
            for p in AmberUtilities.read_frcmod(path).params
            if p.ptype in FORCE_CONSTANTS}


def check_rows(current, estimates, path):
    """The estimate file must have the same force-constant rows and types."""
    if {r: v[:2] for r, v in estimates.items()} != {r: v[:2] for r, v in current.items()}:
        raise ValueError("{} does not have the bond and angle rows of the current frcmod"
                         .format(path))


def select_rows(current, terms, option):
    """frcmod rows named by `terms`: row numbers, or atom types such as YC-YH-XC
    (in either direction)."""
    rows = set()
    for term in terms:
        if term.isdigit():
            matched = {int(term)} & set(current)
        else:
            types = tuple(t.strip() for t in term.split("-"))
            matched = {r for r, (_, t, _) in current.items() if t in (types, types[::-1])}
        if not matched:
            raise ValueError("{} {}: no bond or angle force constant of the current frcmod"
                             .format(option, term))
        rows |= matched
    return rows


def estimate(current, estimates, row):
    """The qfuerza value of `row`, or None where qfuerza kept the input value."""
    if estimates is None or estimates[row][2] == current[row][2]:
        return None
    return estimates[row][2]


def stage1(is_custom, change, minimum):
    """yes, no or CHECK: is the term fitted in stage 1?"""
    if not is_custom:
        return "no"
    if not minimum:
        return "yes"
    if change is None:
        return "CHECK"
    return "yes" if change >= minimum else "no"


def stage2(is_custom, raw_value, inv_value, gap, minimum, units):
    """yes, no or CHECK: is the term refitted in stage 2? `gap` is |inv - raw|."""
    if not is_custom:
        return "no"
    if inv_value is None:
        return "CHECK"
    if raw_value is None:
        return "yes"
    size = {"mdyn": gap / MDYN, "frcmod": gap,
            "percent": gap / abs(inv_value) * 100}[units]
    return "yes" if size >= minimum else "no"


def bond_b_row(a, b):
    """d r / d x of the bond length r = |a - b| for the atoms at a and b (2 x 3)."""
    u = (a - b) / np.linalg.norm(a - b)
    return np.array([u, -u])


def angle_b_row(a, b, c):
    """d theta / d x (rad/A) of the angle a-b-c at b for the atoms at a, b and c
    (3 x 3), or None for a linear angle, where theta has no derivative."""
    e1, e2 = a - b, c - b
    l1, l2 = np.linalg.norm(e1), np.linalg.norm(e2)
    e1, e2 = e1 / l1, e2 / l2
    cos, sin = float(np.dot(e1, e2)), float(np.linalg.norm(np.cross(e1, e2)))
    if sin < LINEAR_SIN:
        return None
    da = (cos * e1 - e2) / (l1 * sin)
    dc = (cos * e2 - e1) / (l2 * sin)
    return np.array([da, -da - dc, dc])


@contextlib.contextmanager
def _warnings_to_stderr():
    """Let the src readers send only warnings, to stderr. They log their
    progress at INFO, which LOG_SETTINGS would also write to root.log here."""
    root = logging.getLogger()
    handlers = root.handlers[:]
    handler = logging.StreamHandler(sys.stderr)
    handler.setLevel(logging.WARNING)
    root.handlers = [handler]
    try:
        yield
    finally:
        root.handlers = handlers


def read_ts_mode(mol2_path, log_path, modes):
    """Mode 1 of the log as Cartesian displacements d (N x 3, amu^-1/2), the
    mol2 structure, and the mode-1 eigenvalue (kJ/mol/A^2/amu).

    Mode 1 and its eigenvalue are those of CDAT -ageig and RDAT -geigz with the
    same --modes (printed or archive): the mode comes from
    calculate.reference_modes, which also stops on a mol2 in another frame.
    That mode is weighted with the co.MASSES of the log's elements (isotope
    masses), and d divides them out again, so d^T H d is the curvature along
    the mode. nab weights the -ageig MM Hessian with the prmtop masses
    (standard atomic weights), so the -ageig curvature is lower by the mass
    ratio: 0.02-0.08 % for H, C, N and O, 0.3 % for S, 1.4 % for Cl."""
    import calculate  # only this column needs it; its import configures logging
    with _warnings_to_stderr():
        structures = Mol2(mol2_path).structures
        if len(structures) != 1:
            raise ValueError("{} must hold one structure.".format(mol2_path))
        mode = np.asarray(calculate.reference_modes(log_path, mol2_path, modes=modes)[0],
                          dtype=float)
        # The archive's atoms (dummies left out) give the masses. -geigz reads the
        # eigenvalues from the archive with --modes archive, and from the
        # frequency section with --modes printed.
        evals, _, atoms = calculate._archive_modes(log_path)
        if modes == "printed":
            evals = np.asarray(GaussLog(log_path).evals, dtype=float) * co.HESSIAN_CONVERSION
    structure = structures[0]
    if mode.size != 3 * len(structure.atoms):
        raise ValueError("{} has {} atoms, but the normal modes of {} have {}."
                         .format(mol2_path, len(structure.atoms), log_path, mode.size // 3))
    assert mode.size == 3 * len(atoms), "the modes and the archive of one log disagree"
    eigenvalue = float(evals[0])
    if not eigenvalue < TS_EIGENVALUE * co.HESSIAN_CONVERSION:
        raise ValueError("{}: mode 1 has the eigenvalue {:.1f} kJ/mol/A^2/amu, so the log is "
                         "not a transition state, which the ts_per_mdyn column needs."
                         .format(log_path, eigenvalue))
    masses = np.array([co.MASSES[atom.element] for atom in atoms])   # amu
    return mode.reshape(-1, 3) / np.sqrt(masses)[:, None], structure, eigenvalue


def ts_mode_sensitivity(current, structure, displacement):
    """{frcmod row: (sensitivity, linear angles skipped)}. The sensitivity is
    the change of the MM curvature along `displacement` (kJ/mol/A^2/amu) when
    the force constant changes by 1 mdyn/A or 1 mdyn A/rad^2, summed over its
    interactions in `structure`, or None without one.

    An Amber term K (q - q0)^2 adds 2 K b b^T to the Hessian, with b the Wilson
    B row of q, so the curvature along d changes by 2 (b . d)^2 per unit of K.
    The term 2 (q - q0) d^T (d^2 q / dx^2) d is left out: it is zero where q is
    at its equilibrium value, and the result is never negative. On
    HT1_SVP_GAS the term changes no custom-type value of 1 or more by more
    than 0.1 %."""
    coords = np.array([atom.coords for atom in structure.atoms], dtype=float)
    types = structure.get_DOF_atom_types_dict()
    result = {}
    for row, (ptype, atom_types, _) in current.items():
        total, matched, linear = 0.0, 0, 0
        for dof in structure.bonds if ptype == "bf" else structure.angles:
            if not is_same_type_DOF(list(atom_types), types[dof]):
                continue
            index = [n - 1 for n in dof.atom_nums]
            b = (bond_b_row if ptype == "bf" else angle_b_row)(*coords[index])
            if b is None:
                linear += 1
                continue
            total += 2.0 * float(np.sum(b * displacement[index])) ** 2
            matched += 1
        result[row] = (total * KJ_PER_KCAL * MDYN if matched else None, linear)
    return result


def compare(current, raw, inverted, custom, stage1_min=STAGE1_MIN, stage2_min=STAGE2_MIN,
            stage2_units=STAGE2_UNITS, added=(), removed=(), sensitivity=None):
    """One dict per force constant, in frcmod order, keyed by COLUMNS.
    `sensitivity` is the result of ts_mode_sensitivity, or None for an empty
    ts_per_mdyn column."""
    result = []
    for row, (ptype, types, value) in sorted(current.items()):
        is_custom = any(t in custom for t in types)
        raw_value = estimate(current, raw, row)
        inv_value = estimate(current, inverted, row)
        best = inv_value if inverted is not None else raw_value
        if best is None:
            change = None
        else:
            change = abs(best - value) / abs(value) * 100 if value else float("inf")
        gap = None
        if raw_value is not None and inv_value is not None:
            gap = abs(inv_value - raw_value)

        notes = []
        if not is_custom:
            notes.append("standard types")
        if raw_value is None and inv_value is None:
            notes.append("no QFUERZA estimate")
        elif raw_value is None and inverted is not None:
            notes.append("no valid raw projection")
        elif inv_value is None and inverted is not None:
            notes.append("no valid inverted projection")
        ts_value, linear = (None, 0) if sensitivity is None else sensitivity[row]
        if sensitivity is not None and ts_value is None and not linear:
            notes.append("no mol2 interaction")
        if linear:
            notes.append("linear angle skipped")
        if inverted is None:
            in_stage2 = "no"
        else:
            in_stage2 = stage2(is_custom, raw_value, inv_value, gap, stage2_min, stage2_units)
        if row in added:
            in_stage2 = "yes"
            notes.append("--stage2-add")
        elif row in removed:
            in_stage2 = "no"
            notes.append("--stage2-remove")

        result.append({
            "row": row, "type": ptype, "params": "-".join(types),
            "current": "{:.2f}".format(value),
            "qfuerza_raw": "" if raw_value is None else "{:.1f}".format(raw_value),
            "qfuerza_inv": "" if inv_value is None else "{:.1f}".format(inv_value),
            "change_%": "" if change is None else "{:.0f}".format(change),
            "inv_raw_mdyn": "" if gap is None else "{:.2f}".format(gap / MDYN),
            "inv_raw_%": "" if gap is None else "{:.0f}".format(gap / abs(inv_value) * 100),
            "ts_per_mdyn": "" if ts_value is None else "{:.2f}".format(ts_value),
            "custom": "yes" if is_custom else "no",
            "stage1": stage1(is_custom, change, stage1_min),
            "stage2": in_stage2,
            "note": "; ".join(notes),
        })
    return result


def summary(rows, stage1_min, stage2_min, stage2_units, inverted, ts_mode=None):
    """The criteria and the selected rows, for standard error. `ts_mode`
    describes the TS mode of the ts_per_mdyn column, if it was filled."""
    custom = [r for r in rows if r["custom"] == "yes"]
    stage1_rows = [r["row"] for r in rows if r["stage1"] == "yes"]
    stage2_rows = [r["row"] for r in rows if r["stage2"] == "yes"]
    check = [r["row"] for r in rows if "CHECK" in (r["stage1"], r["stage2"])]
    lines = ["{} custom-type terms, {} standard-type terms (always fixed)."
             .format(len(custom), len(rows) - len(custom))]
    if stage1_min:
        rule = "custom-type terms with a QFUERZA estimate {:g} % or more from the current value" \
               .format(stage1_min)
    else:
        rule = "all custom-type terms"
    lines.append("Stage 1 ({}): {} terms.".format(rule, len(stage1_rows)))
    if inverted:
        lines.append("Stage 2 (custom-type terms with |inverted - raw| >= {:g} {}, or no valid "
                     "raw projection): {} terms, rows {}."
                     .format(stage2_min, UNITS[stage2_units], len(stage2_rows),
                             " ".join(map(str, stage2_rows)) or "none"))
    else:
        lines.append("Stage 2: none (no inverted file).")
    if ts_mode:
        lines.append(ts_mode)
        outside = sorted(((float(r["ts_per_mdyn"]), r["params"]) for r in custom
                          if r["ts_per_mdyn"] and r["stage2"] != "yes"), reverse=True)[:5]
        if outside:
            lines.append("Most TS-sensitive custom-type terms outside stage 2 (kJ/mol/A^2/amu "
                         "per mdyn): {}.".format(", ".join("{} {:.2f}".format(params, value)
                                                            for value, params in outside)))
    if check:
        lines.append("CHECK: rows {}.".format(" ".join(map(str, check))))
    if not custom:
        lines.append("WARNING: no bond or angle uses a custom type; check the custom types.")
    unmatched = sum("no mol2 interaction" in r["note"] and bool(r["qfuerza_raw"] or r["qfuerza_inv"])
                    for r in custom)
    if unmatched:
        lines.append("WARNING: {} custom-type term{} with a QFUERZA estimate match{} no "
                     "interaction of the -m mol2. A .leap.mol2 leaves out the forming TS "
                     "bond; give -m the mol2 of the qfuerza.py runs."
                     .format(unmatched, "" if unmatched == 1 else "s",
                             "es" if unmatched == 1 else ""))
    missing = sum("no QFUERZA estimate" in r["note"] for r in custom)
    if missing:
        lines.append("WARNING: qfuerza kept the input value of {} custom-type terms in all "
                     "runs. Its log gives the reason; 'no matching interactions' means the "
                     "MOL2 atom types do not match the frcmod.".format(missing))
    return "\n".join(lines)


def nonnegative(text):
    value = float(text)
    if not value >= 0:
        raise argparse.ArgumentTypeError("must be 0 or more: {}".format(text))
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("current", help="frcmod with the current values (the qfuerza -i input)")
    parser.add_argument("raw", help="qfuerza output without --invert")
    parser.add_argument("inverted", nargs="?",
                        help="qfuerza output with --invert; omit it for a minimum")
    types = parser.add_mutually_exclusive_group(required=True)
    types.add_argument("-a", "--atom-report",
                       help="build_tsff.py <prefix>_atom_report.csv; its custom-category types are used")
    types.add_argument("-c", "--custom-types", nargs="+", metavar="TYPE",
                       help="the custom atom types, instead of --atom-report")
    first = parser.add_argument_group("stage 1 criteria")
    first.add_argument("--stage1-min", type=nonnegative, default=STAGE1_MIN, metavar="PERCENT",
                       help="fit only the custom-type terms whose QFUERZA estimate (inverted, "
                            "if given) differs from the current value by at least PERCENT "
                            "(default {:g}: all custom-type terms)".format(STAGE1_MIN))
    second = parser.add_argument_group("stage 2 criteria")
    second.add_argument("--stage2-min", type=nonnegative, default=STAGE2_MIN, metavar="VALUE",
                        help="smallest |inverted - raw| of a stage-2 term (default {:g})"
                             .format(STAGE2_MIN))
    second.add_argument("--stage2-units", choices=sorted(UNITS), default=STAGE2_UNITS,
                        help="units of --stage2-min: mdyn (mdyn/A or mdyn A/rad^2), frcmod "
                             "(kcal/mol/A^2 or kcal/mol/rad^2) or percent (of the inverted "
                             "estimate). Default {}.".format(STAGE2_UNITS))
    second.add_argument("--stage2-add", nargs="+", default=[], metavar="TERM",
                        help="put these terms in stage 2: frcmod rows, or atom types such as "
                             "YC-YH-XC")
    second.add_argument("--stage2-remove", nargs="+", default=[], metavar="TERM",
                        help="keep these terms out of stage 2")
    ts = parser.add_argument_group("TS-mode sensitivity (information only)")
    ts.add_argument("-m", "--mol", metavar="MOL2",
                    help="the mol2 of the qfuerza.py runs; with -gl, fill the ts_per_mdyn "
                         "column")
    ts.add_argument("-gl", "--log", metavar="LOG",
                    help="the Gaussian frequency log of the TS; with -m, fill the "
                         "ts_per_mdyn column")
    ts.add_argument("--modes", choices=MODE_SOURCES,
                    help="where mode 1 comes from: the --modes of the loop.in RDAT -geigz "
                         "and CDAT -ageig lines (default printed)")
    parser.add_argument("-o", "--out", help="output CSV (default: standard output)")
    args = parser.parse_args(argv)

    inputs = [p for p in (args.current, args.raw, args.inverted, args.mol, args.log) if p]
    try:
        if args.out and os.path.realpath(args.out) in {os.path.realpath(p) for p in inputs}:
            raise ValueError("--out {} is also an input file".format(args.out))
        if bool(args.mol) != bool(args.log):
            raise ValueError("-m/--mol and -gl/--log go together")
        if args.modes and not args.mol:
            raise ValueError("--modes needs -m and -gl")
        custom = (set(args.custom_types) if args.custom_types
                  else read_custom_types(args.atom_report))
        current = force_constants(args.current)
        if not current:
            raise ValueError("{} has no bond or angle force constants after "
                             "'# Q2MM' / '# OPT'".format(args.current))
        raw = force_constants(args.raw)
        check_rows(current, raw, args.raw)
        inverted = None
        if args.inverted:
            inverted = force_constants(args.inverted)
            check_rows(current, inverted, args.inverted)
        elif args.stage2_add:
            raise ValueError("--stage2-add needs the inverted file")
        added = select_rows(current, args.stage2_add, "--stage2-add")
        removed = select_rows(current, args.stage2_remove, "--stage2-remove")
        if added & removed:
            raise ValueError("rows {} are in --stage2-add and --stage2-remove"
                             .format(" ".join(map(str, sorted(added & removed)))))
        sensitivity = ts_line = None
        if args.mol:
            modes = args.modes or "printed"
            displacement, structure, eigenvalue = read_ts_mode(args.mol, args.log, modes)
            sensitivity = ts_mode_sensitivity(current, structure, displacement)
            ts_line = ("TS mode: mode 1 of {} (--modes {}), eigenvalue {:.1f} kJ/mol/A^2/amu."
                       .format(os.path.basename(args.log), modes, eigenvalue))
        rows = compare(current, raw, inverted, custom, args.stage1_min, args.stage2_min,
                       args.stage2_units, added, removed, sensitivity)
        with (open(args.out, "w", newline="") if args.out
              else contextlib.nullcontext(sys.stdout)) as fh:
            writer = csv.DictWriter(fh, COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(summary(rows, args.stage1_min, args.stage2_min, args.stage2_units,
                  inverted is not None, ts_line), file=sys.stderr)
    return rows


if __name__ == "__main__":
    main()
