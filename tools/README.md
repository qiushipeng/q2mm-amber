# `tools/`

This directory has four scripts:

| script | purpose |
|---|---|
| [`build_tsff.py`](#build_tsffpy-source-resolved-hybrid-force-fields) | Builds the initial TSFF: the re-typed mol2, the frcmod, the LEaP files, and CSV reports of the TS terms to fit. |
| [`check_min_hessian.py`](#check_min_hessianpy-is-the-minimum-a-true-minimum) | Minimizes the molecule with a fitted frcmod and examines the eigenvalues of the free-atom Hessian at the minimum. |
| [`compare_qfuerza.py`](#compare_qfuerzapy-select-the-terms-to-fit) | Compares the bond and angle force constants of a frcmod with the `src/qfuerza.py` estimates, and selects the terms for stage 1 and stage 2 of the fit. |
| [`extract_swarm.py`](#extract_swarmpy-read-a-hybr-history) | Reads the `HYBR` history of a run from `root.log` and from the particle directories. |

---

# `build_tsff.py`: source-resolved hybrid force fields

`build_tsff.py` makes one topology-specific AMBER frcmod from these inputs:

* a RESP mol2
* a published parameter set
* ff19SB
* GAFF2
* optional custom parameters, inline or in a custom frcmod

The example uses the published parameters of a cofactor (`COF`). The builder
does not change the input coordinates, atom names, connectivity or RESP
charges.

## Usage

```bash
source $AMBERHOME/amber.sh
python build_tsff.py atom_mapping.txt -o output_prefix [options]
```

The script finds `tleap` and `parmchk2` in `$AMBERHOME/bin`, or on `PATH`.

| argument | meaning |
|---|---|
| `atom_mapping.txt` (required) | the mapping file (refer to "Mapping file") |
| `-o`, `--out` (required) | the output prefix. `-o MOL` writes `MOL.mol2`, `MOL.frcmod`, and the other outputs. |
| `--no-verify` | write the outputs, but do not run `tleap` |
| `--allow-ts-seeds` | make flagged initial angle and torsion seeds when a custom TS term has no source parameter (refer to "TS seeds") |
| `--ts-equilibria` | take the equilibrium values of the reaction-center bonds and angles from the input TS geometry (refer to "TS equilibria") |
| `--add-missing-impropers [gaff2\|custom]` | add an improper at each planar center that no source covers. `gaff2`, the value when you give the option alone, writes the GAFF2 row. `custom` stops until `[CUSTOM_PARAMETERS]` has a row for each center. Without this option, the builder only warns (refer to "Missing impropers"). |

## Resolution rules

Atom type and parameter source are two different concepts. Each atom has:

* one **final type**, which the builder writes to the output mol2
* one **category**, which describes the region of the atom in the reports
* one or more **source aliases**, which the builder uses only to find
  parameters

The resolver tries the sources in the order of `[PRIORITY]`. `custom` is
always first. Sources that `[PRIORITY]` does not list go to the end. The
example order is `custom > published > ff19sb > gaff2`.

A bonded term can use a source only when each atom in that term has an alias
for that source. The resolver never makes one term from types of different
sources.

The `published` source is the published frcmod overlay from the mapping
file, plus its ff19SB dependency. In the example, `frcmod.COF` wins for the
published cofactor terms and for the terms at the boundary between the
published part and the rest of the cofactor. For the usual terms of the
rest, the CSV report shows ff19SB as the source of the numbers.

The script rejects these terms:

* unresolved bonds, angles and proper torsions
* `parmchk2` rows marked `ATTN, need revision`. Those zero values are
  diagnostics, not parameters.

The builder includes an improper torsion when a source matches it. For a
three-bonded center that no source covers, refer to "Missing impropers".

Without `--allow-ts-seeds`, each unsupported term is an error, and the
builder makes no new terms from the TS geometry. With that option, the
builder can make a small set of reported initial seeds for the Q2MM fit
(refer to "TS seeds").

The builder copies all Fourier rows of a matched proper torsion. Thus a
multi-term torsion stays multi-term.

## Mapping file

The input is a plain text file with these sections:

```text
[FILES]
MOL2 molecule_resp.mol2
PUBLISHED_LIB COF.lib
PUBLISHED_FRCMOD frcmod.COF
FF19SB leaprc.protein.ff19SB
GAFF2 leaprc.gaff2

[PRIORITY]
custom
published
ff19sb
gaff2

[FF19SB_TEMPLATES]
# library       residue unit  target anchor
amino19.lib     HIP           C30
amino19.lib     GLU           C40
amino19.lib     LYS           N50
amino19.lib     ASP           C60

[TS_BONDS]
# target atom names; both bonds remain covalent
O1   H1    breaking
H1   O2    forming

[CUSTOM_PARAMETERS]
# section  exact final-type key  numerical values
ANGLE YO-YH-XO 50.0000 170.0000

[ATOMS]
# name category final_type source:type [source:type ...]
C1  published    PA  published:PA
C2  published    PB  published:PH
C6  ff19sb  auto  published:CT ff19sb:auto
C30 ff19sb  auto  ff19sb:auto
C16 custom   QX  gaff2:c3
C13 gaff2    original gaff2:original
```

### `[FILES]`

The paths in `[FILES]` are relative to the mapping file. You can give a
leaprc by name or by path.

`[FILES]` can also have an optional `CUSTOM_FRCMOD <file>` line. The builder
adds the terms of that file to the `custom` source. A custom frcmod is not
necessary. You can write custom values directly in `[CUSTOM_PARAMETERS]`.

### `[ATOMS]`

Each mol2 atom must occur exactly once in `[ATOMS]`, with its unique atom
name. The four categories are `custom`, `published`, `ff19sb` and `gaff2`.
They describe the atom in the figure. They do not force each term that
touches the atom to use that source.

The third column in `[ATOMS]` is an AMBER **atom type**, not a mol2 atom
name. A custom final type changes the type label of the atom. The terms of
that type then become independent parameters that Q2MM can optimize. By
default, all initial parameters come from the declared aliases. For example,
`O1 custom YO gaff2:oh` writes `YO` to the output mol2. Where no exact custom
term exists, the builder uses the GAFF2 `oh` values. The atom name `O1` and
the RESP charge do not change.

You can use `original` as a final type or as an alias. It expands to the
type in the input mol2. `auto` for an ff19SB atom first uses a matched
residue template. If the atom is outside those templates, the builder uses
conservative rules for saturated C, O and H environments, for example in a
sugar ring.

Aliases must be chemically intentional. These are examples from the mapping
above:

* `PB` has `published:PH`. Thus the PB label in the figure is an exact alias
  of the published PH type.
* `C6`, a saturated carbon at the boundary of the published part, has
  `published:CT` and `ff19sb:auto`. Automatic environment typing gives `CT`
  as the final type and as the ff19SB type. The published alias lets the
  published boundary terms win.
* Custom `QX` has `gaff2:c3`. This alias gives a parent for the initial
  values where no exact custom QX term exists.
* Custom `XC` and `XO`, on a Glu side chain, use `ff19sb:auto`. The GLU
  template match sets their parent aliases to `CO` and `O2`. Their final
  custom names do not change.

The builder graph-matches `COF.lib` against the mol2 and checks each
declared `published:` alias. This check finds a published type on the wrong
atom. It does not change the RESP charges in the mol2.

### `[CUSTOM_PARAMETERS]`

This section is optional. Use it to replace an inherited value for an exact
combination of final atom types. You do not need a separate frcmod for this.
The supported section names and value columns are:

| Section | Row after the section name |
|---|---|
| `MASS` | `TYPE mass [polarizability]` |
| `NONBON` | `TYPE radius epsilon [screen]` |
| `BOND` | `TYPE-TYPE force_constant equilibrium_distance` |
| `ANGLE` | `TYPE-TYPE-TYPE force_constant equilibrium_angle` |
| `DIHE` | `TYPE-TYPE-TYPE-TYPE idivf barrier phase periodicity` |
| `IMPROPER` | `TYPE-TYPE-TYPE-TYPE barrier phase periodicity` |

The O-H-O example above replaces only `YO-YH-XO`. Other terms that contain
YO, YH or XO still get their parameters through their aliases. To give more
than one Fourier term, write more than one `DIHE` row. If an inline custom
bonded term spans a declared `[TS_BONDS]` pair, the TS fit report includes
it.

### `[FF19SB_TEMPLATES]`

Each row gives an Amber library, a residue unit, and one unique atom name in
the target mol2. The anchor selects the correct fragment. The graph matcher
assigns the atom types of the residue. The atom names and the atom numbers do
not have to agree. For example, `HIP C30` assigns
`CC/CW/CR/NA/H/H4/H5/CT/HC` across a truncated histidine fragment. The Glu,
Lys and Asp rows work in the same way. The run log reports, for each residue
template, the number of heavy atoms and the total number of atoms that it
matched.

### `[TS_BONDS]`

This section lists the reaction-coordinate bonds that stay covalent in the
TS topology. The builder keeps their available GAFF2 parameters as initial
values. The parameter report labels them `ts_initial_breaking` or
`ts_initial_forming`, so that you include them in the Q2MM fit.

In some TS topologies, a hydrogen has bonds to both the donor and the
acceptor. For this case, the builder writes a `.leap.mol2` loading copy. The
LEaP input then adds the forming bond again under the temporary perturbation
override of LEaP. After LEaP saves the prmtop, the builder compares the bond
graph of the prmtop with the complete output mol2. This check prevents a
silent loss of the bond to a two-coordinate hydride.

## Outputs

For `-o MOL`, the script writes these files:

| File | Purpose |
|---|---|
| `MOL.mol2` | the molecule with the final atom types and the unchanged RESP charges |
| `MOL.leap.mol2` | a LEaP loading copy. The builder writes it when a transferring H with two bonds needs its forming bond back after loading. |
| `MOL.frcmod` | all parameters that this topology needs. It has no Q2MM header (refer to "Next step"). |
| `MOL_atomtypes.leap` | LEaP definitions (`addAtomTypes`) for each final type in the topology. The generated LEaP inputs do not load this file (refer to the note below). |
| `MOL_parameter_report.csv` | the source, source file, aliases, values, region and atom instances of each parameter in the frcmod |
| `MOL_ts_seed_report.csv` | the generated TS seed terms. Q2MM must optimize them. |
| `MOL_ts_fit_report.csv` | the breaking and forming bonds, the inline reaction-center overrides, and the coupled seed terms. Select these terms for the Q2MM fit. |
| `MOL_atom_report.csv` | the input type, final type, category, aliases, assignment method and charge of each atom |
| `MOL.leap.in` | the production LEaP input. It loads GAFF2, ff19SB and the generated frcmod, with absolute paths. |
| `MOL.standalone.leap.in` | the completeness check. It loads only the generated frcmod, without GAFF2 or ff19SB. |
| `MOL.prmtop`, `MOL.inpcrd` | the topology and coordinates from the production LEaP check |
| `MOL.standalone.prmtop`, `MOL.standalone.inpcrd` | the topology and coordinates from the standalone check |

If you do not give `--no-verify`, both LEaP inputs must finish with zero
errors. The standalone run shows that the frcmod contains each numerical
parameter that this mol2 uses. The builder also checks the impropers of each
prmtop. Each improper of the frcmod must be on the expected atoms, in the
atom order of its row, and the prmtop must have no other improper. LEaP can show a close-contact warning for a
TS geometry. This warning can be physically correct.

> **Note: the atom-types file.** The two generated LEaP inputs do not load
> `MOL_atomtypes.leap`. Thus tleap does not know the elements of the
> custom atom types. It gives them no element, or a wrong element, in the
> prmtop. For example, a custom type whose name starts with `B`, such as
> `BX`, gets boron. tleap sets
> the GB radius and the GB screening factor of each atom from its element. The
> Q2MM fit uses these values in its GB electrostatics. For a QM reference in a
> solvent (ε > 1), wrong elements give wrong Born radii. QM/MM and other
> element-based tools also use the elements. To get the correct elements, put
> `source MOL_atomtypes.leap` after the two `source leaprc` lines.
> Refer to [`OPTIMIZATION.md`](../OPTIMIZATION.md) §2 and §4.

## TS seeds (`--allow-ts-seeds`)

Use `--allow-ts-seeds` for an initial TSFF with unsupported terms that
involve custom atoms.

* Terms with a GAFF2 parent still get the GAFF2 values. For example, if the
  GAFF2 parents of a transferring H and of its two O neighbours are `ho` and
  `oh`, both of its bonds (`YO-YH` and `YH-XO`) get the `ho-oh` bond values.
* If an angle has no source parameter, its equilibrium angle comes from the
  input TS geometry. Its initial force constant is 50 kcal/mol/rad².
* An unsupported proper torsion gets a zero barrier.

The frcmod marks each such term `GENERATED_TS_SEED`, and
`_ts_seed_report.csv` lists it. Q2MM must fit these terms. They are not final
parameters. A missing standard term still stops the build.

## TS equilibria (`--ts-equilibria`)

`--ts-equilibria` keeps each resolved force constant. It replaces the
equilibrium length or angle of each reaction-center bond and angle with the
value measured in the input TS geometry.

* A term is a reaction-center term when each instance of its final-type key
  involves a `custom` atom. Thus the keys of the host region never change.
* If a key has more than one instance, the builder uses their mean.
* The frcmod comment (`TS_GEOMETRY_EQ was ... n=...`) and the `equilibrium`
  column of the report record the old value, the number of instances and the
  range.
* The builder does not change explicit `[CUSTOM_PARAMETERS]` values or
  generated seeds.

Use this option when a Q2MM step fits only force constants to the TS
Hessian. A ground-state reference value puts strain on its term at the TS.
The bond tension in the MM Hessian then goes into distorted force constants,
because the fit has no other way to absorb it.

## Missing impropers (`--add-missing-impropers`)

An improper comes from a source only when that source has a matching row.
Thus a published frcmod without an `IMPROPER` section gives no improper to
its planar atoms. The builder finds these centers with GAFF2. A center is
missing an improper when all of these are true:

* It has exactly three bonds in the TS topology.
* No declared source and no `[CUSTOM_PARAMETERS]` row has an improper for
  it.
* GAFF2 has an improper for the GAFF2 types of the input mol2: `gaff2.dat`
  or the `parmchk2` run of the builder. They have rows only for the
  three-bonded sp2 types that `parmchk2` marks for impropers.

The option sets what the builder does with these centers:

| Option | Result |
|---|---|
| (not given) | The builder adds no improper and prints a warning that lists the centers. The outputs do not change. |
| `--add-missing-impropers` or `--add-missing-impropers gaff2` | The builder writes the GAFF2 row of each center. |
| `--add-missing-impropers custom` | The builder adds no GAFF2 value. It stops and lists each center that has no `[CUSTOM_PARAMETERS]` row. |

For each center, the list gives the GAFF2 row and its values, the final
types and the atom names in the order of that row, the distance from planar
in the input geometry, and the comment of the row. For a `parmchk2` row, the
comment gives the analogy and its penalty score.

With `gaff2`:

* The builder writes the row with the final types, in the atom order of the
  GAFF2 row. A `parmchk2` row lists its three outer types in alphabetical
  order. The atom in position 2 sets the axis of an improper. Thus this
  order can differ from the order of a `parm19.dat` row with the same PK,
  and the same PK can then give a different stiffness.
* The parameter report gives the row the status `generated_improper` and
  the source `gaff2`. Its `earlier_attempts` column gives the GAFF2 types
  and the comment of the row. The frcmod title records the option.
* The builder stops at a center in `[TS_BONDS]`. Give the improper of that
  center in `[CUSTOM_PARAMETERS]`, with a PK of 0 for no improper.
* An atom with four bonds gets no improper, as before.
* Examine each analogy with a high penalty. For example, `parmchk2` can
  copy `X -X -cc-X` (PK 10.5) to an aromatic `ca` carbon whose hydrogen is
  `h4`. The GAFF2 row for `ca` with `ha` (`X -X -ca-ha`) has a PK of 1.1.

To give your own value, write the row in `[CUSTOM_PARAMETERS]`. A custom row
always comes before a GAFF2 row:

```text
[CUSTOM_PARAMETERS]
# carbonyl C (QC), O (QO) in position 4, as X -X -C -O of parm19.dat
IMPROPER QN-QA-QC-QO 10.5 180.0 2.0
```

* Put the center in position 3.
* To transfer a standard PK, use the order that LEaP gives the source row.
  The typed atoms of the row stay in their positions, and the X positions
  take their atoms in atom-index order.
* LEaP applies the row to each center whose types fit it.

`_ts_seed_report.csv` never lists an improper. `_ts_fit_report.csv` lists
an improper only when it is an inline custom row that contains both atoms of
a `[TS_BONDS]` pair. Thus a parameter file made from those reports keeps
each other improper fixed at its built value.

## Next step: prepare the fit

`loop.py` cannot use the builder outputs without changes. Do these steps.
[`OPTIMIZATION.md`](../OPTIMIZATION.md) §2 and §3 give the details.

1. Add the Q2MM header to the frcmod. Put `# Q2MM` and then `# OPT`, each
   on its own line, after the title line and before `MASS`. Without the
   header, Q2MM reads 0 parameters and gives no error.
2. Write the tleap script `MOL.in` for the fit. It must save `calc/prmtop`
   and `calc/inpcrd`, and it must use relative file names. Do not use
   `MOL.leap.in` without changes, because it uses absolute paths.
   Put `source MOL_atomtypes.leap` after the two `source leaprc`
   lines (refer to the note above).
3. If the builder wrote a `.leap.mol2`, copy its `loadmol2` line into
   `MOL.in`. Also copy the `set … pert` and `bond` lines after it.
4. In the parameter file, select the terms in `_ts_fit_report.csv` and in
   `_ts_seed_report.csv`.

## Diagnosing a failure

An unresolved-term error prints the final types, the atom names, the declared
aliases, and each source that the builder tried. To resolve the term, do one of
these:

* Add a chemically justified alias.
* Add the exact final-type term as a custom parameter, in
  `[CUSTOM_PARAMETERS]` or in the custom frcmod.

Do not add an alias only to stop the error. An alias states that the atom
really has that identity in that parameter source.

If LEaP reports a missing term that the CSV lists, examine the rendered key
in the frcmod. The builder keeps the numerical parameter text. It moves the
numerical citation fields of Amber `.dat` files into comments, so that cloned
keys stay valid.

---

# `check_min_hessian.py`: is the minimum a true minimum?

`check_min_hessian.py` minimizes the molecule with a fitted frcmod, then
calculates the Hessian at the minimum. The force field passes when each
eigenvalue of the free-atom Hessian is finite and positive.

```bash
source /path/to/AmberClassic/AmberClassic.sh    # nab
source $AMBERHOME/amber.sh                       # tleap, sander
python check_min_hessian.py --leap-in MOL.in --log MOL.log --pdb MOL.pdb \
    --fixed-atoms fixedatoms.txt
```

| argument | meaning |
|---|---|
| `--leap-in` (required) | the tleap input of the fit (`MOL.in`). It must load the fitted frcmod and save `calc/prmtop` and `calc/inpcrd`. |
| `--log` (required) | the Gaussian log of the QM reference. The script reads the dielectric constant from it. |
| `--pdb` (required) | the pdb of the molecule, for nab |
| `--fixed-atoms` | the `FXATM` file: one 1-based atom index on each line. sander restrains these atoms, and the eigenvalues leave them out. |
| `--maxcyc` | the largest number of sander cycles. The default is 20000. |
| `--drms` | the RMS gradient at which sander stops, in kcal/mol/Å. The default is 1e-4. |
| `--rms-limit` | the largest RMS gradient that the script accepts, from sander and from nab. The default is 1e-3. |

The script does these steps in the directory of `--leap-in`:

1. It runs tleap.
2. It minimizes with sander. It stops if sander crashed, stopped at
   `--maxcyc`, or ended with an RMS gradient above `--rms-limit`.
3. It writes the minimized coordinates in the format that nab's `getxyz()`
   reads. (`getxyz()` reads an Amber restart file as wrong coordinates, and
   gives no error.) A nab program writes the gradient at these coordinates,
   then the mass-weighted Hessian (`calc/hessian.mat`, from the patched
   `nmode`). The script stops if the RMS gradient of the free atoms is above
   `--rms-limit`. This check also shows that the GB settings of nab agree
   with those of sander.
4. It takes the free-atom block of the Hessian and removes the rigid motions
   that the fixed atoms do not stop: 3 translations and 3 rotations for no
   fixed atom, 3 rotations for one, 1 rotation for collinear fixed atoms, and
   none for 3 or more fixed atoms that are not collinear. Then it prints the
   lowest 10 eigenvalues and their frequencies.

| exit status | last line | meaning |
|---|---|---|
| 0 | `MINIMUM` | each eigenvalue is finite and positive |
| 1 | `NOT A MINIMUM` | one or more eigenvalues are 0 or negative |
| 2 | `FAILED: ...` | a step failed, or the Hessian or its eigenvalues are not finite. The message gives the reason and the file to examine. |

The program output goes to `check_min_hessian.log`, next to the leap input.
The new files are `calc/check_min.*` and `calc/check_hessian*`. The script
also writes `calc/prmtop`, `calc/inpcrd` and `calc/hessian.mat`. Thus do not
run it in the directory of a fit that is running.

---

# `compare_qfuerza.py`: select the terms to fit

`compare_qfuerza.py` compares the bond and angle force constants of a frcmod
with the Seminario/FUERZA estimates of
[`src/qfuerza.py`](../README.md#seeding-force-constants--qfuerzapy). It
selects the terms for the two stages of the TSFF fit in the QFUERZA paper
(J. Chem. Theory Comput. 2026, 22, 469, SI section S.4). Use the selection
for the `PARM` file of each stage.

| stage | fit | terms (default criteria) |
|---|---|---|
| 1 | unmodified eigenmatrix: `RDAT -geigz MOL.log`, `CDAT -ageig` | all custom-type terms |
| 2 | modified eigenmode: `RDAT -geigz MOL.log -i 4500`, `CDAT -ageig` | the custom-type terms whose inverted and raw estimates differ by 1 mdyn/Å (1 mdyn·Å/rad² for an angle) or more |

Stage 2 starts from the force field of stage 1. Reset the stage-2 terms to
their inverted estimates, and fit only these terms. The SI says that these
terms are likely to affect the reaction coordinate: the inversion of the TS
eigenvalue changes them by a large amount.

First, run `qfuerza.py` two times on the same frcmod, mol2 and Gaussian log:
once as it is, and once with the TS eigenvalue inverted.

```bash
python ../src/qfuerza.py -i MOL.frcmod -o MOL_qf_raw.frcmod -m MOL.mol2 -gl MOL.log
python ../src/qfuerza.py -i MOL.frcmod -o MOL_qf_inv.frcmod -m MOL.mol2 -gl MOL.log --invert 4500
```

The frcmod must have the Q2MM header (refer to "Next step: prepare the fit").
Use the mol2 that `build_tsff.py` wrote, with the TS bonds. Do not use the
RESP mol2: its GAFF2 types do not match the custom types in the frcmod, and
`qfuerza.py` then keeps the input value of each custom term.

Then select the terms with the default criteria:

```bash
python compare_qfuerza.py MOL.frcmod MOL_qf_raw.frcmod MOL_qf_inv.frcmod \
    -a MOL_atom_report.csv -o MOL_selection.csv
```

Or set your own criteria, for example a lower stage-2 limit, one more
stage-2 term, and one less:

```bash
python compare_qfuerza.py MOL.frcmod MOL_qf_raw.frcmod MOL_qf_inv.frcmod \
    -a MOL_atom_report.csv --stage2-min 0.5 --stage2-add YC-YH-XC \
    --stage2-remove 87 -o MOL_selection.csv
```

| argument | meaning |
|---|---|
| `current` (required) | the frcmod with the current values: the `qfuerza.py -i` input |
| `raw` (required) | the `qfuerza.py` output without `--invert` |
| `inverted` | the `qfuerza.py` output with `--invert`. Omit it for a minimum. There is then no stage 2. |
| `-a`, `--atom-report` | the `_atom_report.csv` of `build_tsff.py`. The types of its `custom` atoms are the custom types. |
| `-c`, `--custom-types` | the custom types, instead of `-a` |
| `--stage1-min PERCENT` | put in stage 1 only the custom-type terms whose estimate (the inverted estimate, if given) differs from the current value by PERCENT or more. The default is 0: all custom-type terms. |
| `--stage2-min VALUE` | the smallest \|inverted − raw\| of a stage-2 term. The default is 1. |
| `--stage2-units` | the units of `--stage2-min`: `mdyn` (mdyn/Å or mdyn·Å/rad², the default), `frcmod` (kcal/mol/Å² or kcal/mol/rad²) or `percent` (of the inverted estimate). 1 mdyn/Å is 71.97 kcal/mol/Å² in frcmod units. |
| `--stage2-add TERM ...` | put these terms in stage 2 for all criteria. A term is a frcmod row number, or atom types such as `YC-YH-XC` in either direction. |
| `--stage2-remove TERM ...` | keep these terms out of stage 2 for all criteria |
| `-m`, `--mol` | the mol2 of the `qfuerza.py` runs. With `-gl`, it fills the `ts_per_mdyn` column. |
| `-gl`, `--log` | the Gaussian frequency log of the TS. Give `-m` and `-gl` together. |
| `--modes` | where QM mode 1 comes from: `printed` (the default) or `archive`. Use the `--modes` of the `RDAT -geigz` and `CDAT -ageig` lines in `loop.in`. |
| `-o`, `--out` | the output CSV. The default is standard output. |

The default criteria are the constants `STAGE1_MIN`, `STAGE2_MIN` and
`STAGE2_UNITS` at the top of the script.

The output has one line for each bond and angle force constant:

| column | meaning |
|---|---|
| `row`, `type` | the frcmod line and `bf` (bond) or `af` (angle), as in the `PARM` file |
| `params` | the atom types of the term |
| `current` | the value in the current frcmod: kcal/mol/Å² or kcal/mol/rad² |
| `qfuerza_raw`, `qfuerza_inv` | the two estimates. A cell is empty if `qfuerza.py` kept the input value. |
| `change_%` | \|estimate − current\| / current × 100, with the inverted estimate if given: the stage-1 criterion |
| `inv_raw_mdyn`, `inv_raw_%` | \|inverted − raw\| in mdyn/Å or mdyn·Å/rad², and in percent of the inverted estimate: the stage-2 criterion |
| `ts_per_mdyn` | only with `-m` and `-gl`: the change of `C_11`, the MM curvature along QM mode 1 in kJ/mol/Å²/amu, when the force constant changes by 1 mdyn/Å or 1 mdyn·Å/rad². No criterion uses it. |
| `custom` | `yes` if the term has a custom type |
| `stage1`, `stage2` | `yes`, `no` or `CHECK` |
| `note` | why an estimate is missing, or which option added or removed the term. With `-m` and `-gl`, also `no mol2 interaction` (`ts_per_mdyn` is empty) or `linear angle skipped` (the value leaves out a linear angle). |

The script marks each term with these rules:

* A term with only standard types is in no stage, unless `--stage2-add`
  names it.
* `qfuerza.py` keeps the input value when no interaction in the mol2
  matches the term, or when the term has no valid projection. Thus the
  script reports an estimate that is equal to the current value as missing,
  not as a difference of 0 %. The `qfuerza.py` log gives the reason.
* A custom-type term with an inverted estimate and no raw estimate had no
  valid raw projection. This is usually a negative curvature along the
  reaction coordinate. The term goes to stage 2 for all values of
  `--stage2-min`.
* A custom-type term is `CHECK` when a missing estimate stops the criteria.

The script writes the criteria, the number of terms in each stage, and the
stage-2 rows to standard error.

The criteria do not know the reaction coordinate. Examine the terms just
below the stage-2 limit, for example the angle at a transferring atom. Use
`--stage2-add` to put such a term in stage 2.

The `ts_per_mdyn` column helps to find these terms. `RDAT -geigz -i 4500`
adds one datum to the stage-1 data: `C_11`, the MM curvature along QM
mode 1 (the TS mode). The column gives the change of `C_11` when the force
constant of a term changes by 1 mdyn/Å or 1 mdyn·Å/rad². The script also
writes to standard error the 5 custom-type terms outside stage 2 that have
the largest values. Give the mol2 and the Gaussian log of the `qfuerza.py`
runs:

```bash
python compare_qfuerza.py MOL.frcmod MOL_qf_raw.frcmod MOL_qf_inv.frcmod \
    -a MOL_atom_report.csv -m MOL.mol2 -gl MOL.log -o MOL_selection.csv
```

If a custom-type term has a QFUERZA estimate but no interaction in the `-m`
mol2, the script writes a warning to standard error. A `.leap.mol2` gives
this warning, because it leaves out the forming TS bond. In `HT1_SVP_GAS`,
`HT1.leap.mol2` gives it for 5 terms: `AC-HT` and the 4 angles that contain
it.

For scale: the `-i 4500` target of `C_11` is 4500 kJ/mol/Å²/amu. In
`HT1_SVP_GAS`, the column is 312.2 for `AC-HT`, 270.9 for `DC-HT` and 65.5
for `HD-DC-HT`. It is less than 9 for each custom-type term outside stage 2.

Mode 1 comes from `calculate.reference_modes`, the modes that `CDAT -ageig`
projects on. Thus the script stops when the mol2 and the modes are in
different frames, as `-ageig` does. It also stops when mode 1 of the log is
not imaginary. The value is 2 (b·d)², summed over the bonds or angles of
the term in the mol2. Here b is the Wilson B row of the bond or angle, and
d is mode 1 as a Cartesian displacement. The value has three small errors:

* It leaves out the term 2 (q − q0) dᵀ(∂²q/∂x²)d, so it is never negative.
  In `HT1_SVP_GAS`, this term changes no custom-type value of 1 or more by
  more than 0.1 %.
* It uses the isotope masses of `co.MASSES`. nab uses the prmtop masses
  (standard atomic weights), so the `-ageig` value is lower by 0.02–0.08 %
  for H, C, N and O, by 0.3 % for S and by 1.4 % for Cl.
* It uses the mol2 coordinates (4 decimals). nab uses the pdb coordinates
  (3 decimals). In `HT1_SVP_GAS`, a coordinate change of 0.0005 Å changes
  the value of `HD-DC-HT` by 0.3 %.

---

# `extract_swarm.py`: read a HYBR history

`extract_swarm.py` gets swarm data from the log and the particle directories
of a `HYBR` run.

```bash
python3 extract_swarm.py <run_dir> [-o out.npz]
```

The script prints a summary. With `-o`, it also writes the data to an `.npz`
file.

It reads three sources:

* **The gbest trajectory**: the `Iter: N, Best fit: Y at [X]` lines in
  `root.log`.
* **The taper schedule**: the `cp: ... w: ... cg ...` lines in `root.log`.
* **The last position of each particle**:
  `swarm_particles/p_NNN/<ff>.frcmod` (parallel runs only). Each file
  contains the last position that the particle evaluated.

Use the script in these two cases:

1. **Runs from before the history dump.** `loop.py` now writes
   `hybrid_opt_history.bin` at the end of each `HYBR` cycle. Older runs do
   not have this file.
2. **The gbest trajectory.** `hybrid_opt_history.bin` keeps only the final
   best position. The log records the best position at each iteration.

The per-iteration positions and scores of the whole swarm are only in
`hybrid_opt_history.bin`. Q2MM never records pbest.

The script reads the frcmod files that q2mm-amber wrote. Their columns are
wider than in a typical hand-made frcmod. `parse_frcmod` uses constant column
offsets. They are correct for that layout, but not for arbitrary input.
