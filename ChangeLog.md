Change log
==========

Unreleased
----------

- MAINT: the neighbour list is now computed by
  [matscipy-neighbours](https://github.com/libAtoms/matscipy-neighbours), a new dependency;
  matscipy's own C implementation is removed. `matscipy.neighbours.neighbour_list` keeps its
  signature and wraps `matscipy_neighbours.neighbour_list`; `first_neighbours`,
  `get_jump_indicies` and `triplet_list` also come from matscipy-neighbours. For GPU neighbour
  lists, use `matscipy_neighbours` directly.
  **Behaviour changes:** indices and shifts are int64 (were int32);
  `matscipy._matscipy.neighbour_list`, `first_neighbours`, `triplet_list` and
  `get_jump_indicies` (the C entry points) are gone; `first_neighbours` raises on an index
  array that is not sorted, where it returned wrong offsets.
  `matscipy.rings.distances_on_graph` and `find_sp_rings` are Python functions; the C
  routines in `matscipy.ffi` now take the seed array of `first_neighbours` as an argument.
  Planar and single-atom configurations without a cell, and zero cell vectors along
  non-periodic directions, now work (#7, #348); a per-type cutoff matrix that the atomic
  numbers cannot index raises (#6). matscipy-neighbours runs systems of 512 atoms or more
  in parallel with OpenMP; when running several processes per node (e.g. `pytest -n`),
  `OMP_NUM_THREADS=1` is still fastest. It needs matscipy-neighbours 1.1.1, which no
  longer hangs in a process forked after a parallel search (e.g. `multiprocessing` and
  PyTorch `DataLoader` workers).
- BUG: `MolecularNeighbourhood.get_triplets` returned triplets not sorted by their first
  pair, so the triplet offsets of the many-body calculator (`first_neighbours(nb_pairs, ij_t)`)
  were wrong for molecular neighbourhoods; they are now sorted.
- BUG: the many-body calculator with `MolecularNeighbourhood` and an angle potential gave a
  wrong Hessian (and so wrong dynamical matrices and elastic constants): the Hessian's
  neighbourhood counted every angle twice, and the angle-derived pairs lacked their reverse
  pairs. With more than one angle type, angles were also given the wrong types (wrong
  energies and forces), because the triplets were sorted without their types.
- BUG: `CubicCrystalCrack` warns when the crack front is not normal to an elastic mirror
  plane (e.g. <112> or <111> fronts in a cubic crystal; <100> and <110> fronts are fine).
  The near-tip fields of Sih, Paris and Irwin (`RectilinearAnisotropicCrack`) assume that
  in-plane and out-of-plane deformation decouple; otherwise u_z is missing and the in-plane
  fields and the K-G relation are approximate (for Cu, G at a given K is 2-12% too high).
  New `out_of_plane_coupling` measures the coupling from the crack-frame elastic constants
  (#357).
- BUG: `Quadrupole.build_quadrupole` returned a bulk cell that was not a lattice cell (atoms
  too close at the cell faces) whenever the rhomboid needed an odd number of unit cells along
  the glide direction: odd `glide_separation` for fcc and diamond, and `BCCEdge100Dislocation`
  (including the default `glide_separation=4`), which received a shift meant only for bcc
  screw and mixed dislocations. The rhomboid is now sheared by half a unit cell vector
  exactly when needed, for every dislocation (#352).
- BUG: `Quadrupole.build_quadrupole` displacement field is now periodic, and the dislocated
  cell accommodates the slip of the dipoles (Cai et al., Philos. Mag. 83, 539 (2003)): the
  spurious linear term of the image sum is removed, and the structure and its cell are
  mapped by the plastic distortion of the dipoles, stored in
  `disloc.info["plastic_distortion"]` (new argument `plastic_distortion`). Before, the cell
  carried GPa shear stresses that drove the cores together, and fixed-cell relaxation
  annihilated them. Cells are now right-handed. Glide images and kink structures share the
  cell of their first structure (#351).
- BUG: thin-strip energy release rate. `strain_to_G` / `G_to_strain` use the plane-strain
  modulus E / (1 - nu^2), which assumes sigma_xx = 0; far ahead of a thin-strip crack the strip
  is in uniaxial strain (eps_xx = eps_zz = 0), so G = M strain^2 h / 2 with M = C'_yyyy, the
  stiffness rotated into the crack frame. The old form underestimates G by more than 20% for
  Si(110)[1-10] with `nu` = `PoissonRatio_yx` (Stillinger-Weber: 131.8 against 170.4 GPa,
  confirmed by the strain energy of uniaxially strained Si). New `thin_strip_modulus`,
  `thin_strip_G` and `thin_strip_strain`; `get_energy_release_rate` uses
  `atoms.info['ThinStripModulus']` and warns when it falls back to the old form;
  `staging/fracture_mechanics/make_crack_thin_strip.py` stores and uses the new modulus.
- BUG: `BroydenCorrector.refresh` with no B yet and a sparse surrogate Jacobian stored the bare
  sparse matrix, which the bordered solves cannot use; it now starts a `LowRankJacobian` with
  the corrector's new `max_rank` (`trace_s_curve` passes `TraceSettings.max_rank`). A refresh
  with no previous surrogate Jacobian (`Js=None`) keeps a dense B instead of failing on
  `Jn - Js`.
- ENH: `trace_s_curve` with a sparse corrector Jacobian for large clusters
  (`TraceSettings(surrogate="sparse")`, default `"dense"`): the surrogate Hessian stays sparse
  (`HessianSurrogate.jac_sparse`, H-cap springs included; a surrogate's `jac` may return a
  dense or a `scipy.sparse` matrix) and the Broyden updates are a low-rank correction
  (`LowRankJacobian`, truncated to `max_rank` terms at each refresh, with the same refresh
  rules); bordered solves use one sparse LU per refresh plus Woodbury. The same Jacobian to
  round-off: SW 110_110 clusters of 864 and 1536 atoms give the dense folds to 5e-8 with the
  same force calls, 1.3-1.8 times faster with 0.3-0.5 of the memory; 3456 atoms trace both
  folds (K+ 1.5754, K- 0.5805) in 456 s and 0.9 GB. `HessianSurrogate.calibrate` uses the
  sparse Jacobian. A problem with `hvp(x, v)` (exact force derivative) gives Newton-Krylov its
  matrix-vector products instead of finite differences.
- BUG: `trace_s_curve` counted a turn in k at the first point after the start as a fold; the
  start is relaxed only to ftol, so on large clusters the first corrected point can lie below
  it in k.
- BUG: `trace_s_curve` stalled on clusters of more than ~1300 atoms (repeated rejected
  steps, then `ds_min`). A point accepted at max|F| < ftol lies |H^-1 F| off the curve along
  the soft modes, comparable to ds on large clusters, so the secant predictor pointed far off
  the curve and was never corrected. The predictor is now the null vector of the corrector's
  Jacobian, bordered by and oriented along the secant (`TraceSettings.tangent="jacobian"`,
  the new default; `"secant"` restores the old one), and a surrogate refresh adds its change
  only off the span of the recent Broyden updates (`TraceSettings.refresh="projected"`, the new
  default; `"carry"` is the old rule, which counted the change twice there and near a fold made
  the trace retrace the stable branch). **Results change**: the SW reference trace keeps its
  folds within 2e-3; a soft-start test (start offset along the softest in-plane mode) now
  follows the exact tangent. The same fix in the crackcell driver traced SW clusters of up to
  3456 atoms through both folds.
- BUG: `SinclairCrack.u_cle` ignored its `kI` and `kII` arguments and always used the
  current values; it now uses the arguments when given. **Results change** for
  `SinclairCrack.fit_cle(variable_k=True)` (the default), which now actually fits k; before,
  k stayed at its starting value. Calls of `u_cle()` without arguments are unchanged.
- ENH: `clusters.clamped_cluster`, `clusters.cluster_like` and `clusters.centred_shift`:
  clamped K-field crack clusters (diamond and zincblende lattices) with optional H caps
  on cut bonds, and a reference cluster's topology on another material's lattice.
- ENH: `fracture_mechanics.continuation`: force-only pseudo-arclength tracing of clamped
  crack clusters (`trace_s_curve`), with a many-body Hessian surrogate and bordered
  Broyden/Newton-Krylov correctors, for lattice-trapping S-curves with any ASE calculator.
- ENH: `SinclairCrack(energy="total")` uses the total energy of the cluster, for clamped
  clusters and calculators without per-atom energies; `regions_from_groups` maps a
  clamped cluster's groups to Sinclair regions.

- BUG: `SinclairCrack` now passes the deformation gradient to the multilattice
  Cauchy-Born corrector as F_ab = dx_a/dX_b; it previously passed the
  transpose. **Results change** for flexible-boundary Sinclair crack runs that
  use a Cauchy-Born corrector (e.g. Si with Stillinger-Weber): the predicted
  shifts were evaluated at a rotated strain and rotated the wrong way, an error
  first order in the local lattice rotation (up to ~1e-2 Å at K = K_G in mixed
  mode). `CubicCrystalCrack.deformation_gradient` itself is unchanged. (#329)

v1.2.0 (18Nov2025)
------------------

- MAINT: Dropped support for numpy < 2
- MAINT: Dropped support for Python < 3.9
- BUG: Fixed bug in rectilinear anisotropic crack

v1.1.1 (16Oct24)
----------------

- Optionally return the dislocation core fit error. by @imaliyov in #247
- WIP: Disloc kink structure generation by @thomas-rocke in #244
- Disloc self_consistency bugfix & generalised kink mapping by @thomas-rocke in #266
- MAINT: Upper bound numpy version <2.0.0 by @thomas-rocke in #270

v1.1.0 (9Aug24)
---------------

- DOC: Changed isbn to correct issn by @pastewka in #230
- DOC: Removed duplicate Jana2019 entry by @pastewka in #231
- JOSS: Fix affiliation for Lei Zhang by @jameskermode in #232
- DOC: Fixed references by @pastewka in #233
- Use UTF-8 instead of inline Math by @xuanxu in #235
- DOC: minor fixes in paper by @threich in #237
- DOC: Typos, reference fixes by @pastewka in #236
- DOC: typos by @threich in #238
- Create CITATION.cff by @threich in #239
- Add JOSS badge and citation guide by @threich in #240
- Hotfix for quadrupoles of CCDDs with no partial distance by @thomas-rocke in #241
- Configure Renovate by @renovate in #250
- DOC: update reference in non-reactive potential files by @threich in #242
- Update dependency docs/nglview to v3.1.2 by @renovate in #251
- Update dependency nglview to v3.1.2 by @renovate in #252
- Update softprops/action-gh-release action to v2 by @renovate in #260
- Update mikepenz/action-junit-report action to v4 by @renovate in #259
- Update actions/upload-artifact action to v4 by @renovate in #258
- Update actions/setup-python action to v5 - autoclosed by @renovate in #257
- Update actions/checkout action to v4 by @renovate in #256
- Update pypa/cibuildwheel action to v2.19.2 - autoclosed by @renovate in #255
- Modernization: CI and numpy 2.0 by @pastewka in #254
- DOC: fixes the interactive visualisations by @pgrigorev in #262

v1.0.0 (24Jan24)
----------------

- JOSS paper!
- Significant updates documentation packages
- Displacement field and associated deformation tensors for dislocations in anisotropic elastic media
- Multiple improvements to arc-length continuation for flexible boundary conditions (NCFlex): Mode II fracture,
  mixed mode I/II fracture, parallel calculations
- Tools for generation of stacking fault & gamma surface (generalised stacking fault) images
- Committees of models as a calculator
- Compatibility with recent ASE and scipy versions
- Scripts are now an installable command-line interface; experimental scripts remain in a "staging" subdirectory
- Updated documentation packages
- Added tool for generating dislocation quadrupoles for any `CubicCrystalDislocation` or `CubicCrystalDissociatedDislocation`
- Refactor of dislocation internals & testing to allow for easy integration of new dislocation types and displacement solver methods.

v0.8.0 (12Apr23) 
----------------

- Calculator for traditional Ewald summation 
- Analytic computation of Hessian and zero-temperature elastic constants for potentials with electrostatic interaction
- Writing and reading inhomogenous (and non numeric) data with savetbl/readtbl
- Hessian-based preconditioner
- Changed build system to Meson
- Removed `contact_mechanics` submodule. Stable alternatives:
  [ContactMechanics](https://github.com/ContactEngineering/ContactMechanics) or
  [Tamaas](https://gitlab.com/tamaas/tamaas)
- New interface for `ManybodyCalculator`, which simplifies definition of
  manybody potential and derivatives

v0.7.0 (29Jul21)
----------------

- Calculator for Manybody potentials e.g. Stillinger-Weber and Bond-order
- Specific parametrizations for Tersoff-Brenner potentials, Stillinger-Weber and Kumagai 
- Analytic computation of Hessian matrix for manybody potentials
- Analytic computation of zero-temperature elastic constants for pair potential and manybody potentials
- CLI for electrochemistry functions
- Proper molecular id numbering in electrochemistry
- Generation of dislocations

v0.6.0 (10Sep20)
----------------

- Numerical computation of the Hessian matrix 
- Calculator for polydisperse systems in which particles interact via a pair potential 
- Analytic computation of Hessian for polydisperse systems
- Bug fix in tests eam_calculator_forces_hessian 

v0.5.1, v0.5.2 (4Sep20)
-----------------------

- Enabling automatic publishing on PyPI

v0.5.0 (4Sep20)
---------------

- Sinclair flexible boundary conditions for cracks and arc-length continuation
- Bug fix in neighbour list search that lead to occasional segfaults

v0.4.0 (5May20)
---------------

- Analytic computation of Hessian for EAM potentials
- Neighbor list can be used without ASE
- Python-3 compatibilty for CASTEP socket calculator
- Electrochemistry module with Poisson-Nernst-Planck solver
- Barostat for sliding systems (Tribol. Lett. 39, 49 (2010))
- Support for kinks in screw dislocations

v0.3.0 (4May19)
---------------

- Analytic computation of Hessian matrix for pair potentials
- Creation of screw and edge dislocation, visualization of dislocations
  dislocation barrier calculation.

v0.2.0 (10May18)
----------------

- QM/MM calculator.
- Neighbor list now accepts dictionary that describes cutoff distances.

v0.1.4 (4Oct17)
---------------

- Compatibility with MS C++ compiler.

v0.1.3 (4Oct17)
--------------

- Regression fix: Add C++11 compiler flag for C extension modules.

v0.1.2 (29Sep17)
----------------

- First release of matscipy: Neighbour list, elastic constants, cracks and more
