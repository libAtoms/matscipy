#
# Copyright 2014-2015, 2017-2021 Lars Pastewka (U. Freiburg)
#           2020 Jonas Oldenstaedt (U. Freiburg)
#           2014 James Kermode (Warwick U.)
#
# matscipy - Materials science with Python at the atomic-scale
# https://github.com/libAtoms/matscipy
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 2 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.
#

# ======================================================================
# matscipy - Python materials science tools
# https://github.com/libAtoms/matscipy
#
# Copyright (2014) James Kermode, King's College London
#                  Lars Pastewka, Karlsruhe Institute of Technology
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 2 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.
# ======================================================================

import os.path
import unittest

import ase
import ase.io as io
import ase.lattice.hexagonal
import matscipytest
import numpy as np
import pytest
from ase.build import bulk, molecule

from matscipy.fracture_mechanics.idealbrittlesolid import \
    triangular_lattice_slab
from matscipy.molecules import Molecules
from matscipy.neighbours import (CutoffNeighbourhood, MolecularNeighbourhood,
                                 first_neighbours, get_jump_indicies, mic,
                                 neighbour_list, triplet_list)

###


class TestNeighbours(matscipytest.MatSciPyTestCase):

    def test_neighbour_list(self):
        for pbc in [True, False, [True, False, True]]:
            a = io.read(f"{os.path.dirname(__file__)}/aC.cfg")
            a.set_pbc(pbc)
            j, dr, i, abs_dr, shift = neighbour_list("jDidS", a, 1.85)

            self.assertTrue((np.bincount(i) == np.bincount(j)).all())

            r = a.get_positions()
            dr_direct = mic(r[j] - r[i], a.cell)
            self.assertArrayAlmostEqual(r[j] - r[i] + shift.dot(a.cell), dr_direct)

            abs_dr_from_dr = np.sqrt(np.sum(dr * dr, axis=1))
            abs_dr_direct = np.sqrt(np.sum(dr_direct * dr_direct, axis=1))

            self.assertTrue(np.all(np.abs(abs_dr - abs_dr_from_dr) < 1e-12))
            self.assertTrue(np.all(np.abs(abs_dr - abs_dr_direct) < 1e-12))

            self.assertTrue(np.all(np.abs(dr - dr_direct) < 1e-12))

    def test_neighbour_list_atoms_outside_box(self):
        for pbc in [True, False, [True, False, True]]:
            a = io.read(f"{os.path.dirname(__file__)}/aC.cfg")
            a.set_pbc(pbc)
            a.positions[100, :] += a.cell[0, :]
            a.positions[200, :] += a.cell[1, :]
            a.positions[300, :] += a.cell[2, :]
            j, dr, i, abs_dr, shift = neighbour_list("jDidS", a, 1.85)

            self.assertTrue((np.bincount(i) == np.bincount(j)).all())

            r = a.get_positions()
            dr_direct = mic(r[j] - r[i], a.cell)
            self.assertArrayAlmostEqual(r[j] - r[i] + shift.dot(a.cell), dr_direct)

            abs_dr_from_dr = np.sqrt(np.sum(dr * dr, axis=1))
            abs_dr_direct = np.sqrt(np.sum(dr_direct * dr_direct, axis=1))

            self.assertTrue(np.all(np.abs(abs_dr - abs_dr_from_dr) < 1e-12))
            self.assertTrue(np.all(np.abs(abs_dr - abs_dr_direct) < 1e-12))

            self.assertTrue(np.all(np.abs(dr - dr_direct) < 1e-12))

    def test_neighbour_list_triangular(self):
        a = triangular_lattice_slab(1.0, 2, 2)
        i, j, D, S = neighbour_list("ijDS", a, 1.2)
        D2 = a.positions[j] - a.positions[i] + S.dot(a.cell)
        self.assertArrayAlmostEqual(D, D2)

    def test_shift_non_periodic(self):
        # Issue #313: shifts must be zero for non-periodic systems, even when
        # an atom lies outside the (shrink-wrapped or supplied) cell.
        positions = np.array([[0.0, 0.0, 0.0], [1.1, 1.2, 1.3]])
        for cell in (None, np.eye(3), np.diag([1.1, 1.2, 1.3])):
            i, j, S, D = neighbour_list(
                "ijSD", cutoff=5.0, positions=positions,
                cell=cell, pbc=[False, False, False])
            self.assertTrue(len(i) > 0)            # the pair is within cutoff
            self.assertArrayAlmostEqual(S, np.zeros_like(S))
            # D must equal the direct difference for a non-periodic system
            self.assertArrayAlmostEqual(D, positions[j] - positions[i])

    def test_small_cell(self):
        a = ase.Atoms("C", positions=[[0.5, 0.5, 0.5]], cell=[1, 1, 1], pbc=True)
        i, j, dr, shift = neighbour_list("ijDS", a, 1.1)
        assert np.bincount(i)[0] == 6
        assert (dr == shift).all()

        i, j = neighbour_list("ij", a, 1.5)
        assert np.bincount(i)[0] == 18

        a.set_pbc(False)
        i = neighbour_list("i", a, 1.1)
        assert len(i) == 0

        a.set_pbc([True, False, False])
        i = neighbour_list("i", a, 1.1)
        assert np.bincount(i)[0] == 2

        a.set_pbc([True, False, True])
        i = neighbour_list("i", a, 1.1)
        assert np.bincount(i)[0] == 4

    def test_out_of_cell_small_cell(self):
        a = ase.Atoms(
            "CC",
            positions=[[0.5, 0.5, 0.5], [1.1, 0.5, 0.5]],
            cell=[1, 1, 1],
            pbc=False,
        )
        i1, j1, r1 = neighbour_list("ijd", a, 1.1)
        a.set_cell([2, 1, 1])
        i2, j2, r2 = neighbour_list("ijd", a, 1.1)

        self.assertArrayAlmostEqual(i1, i2)
        self.assertArrayAlmostEqual(j1, j2)
        self.assertArrayAlmostEqual(r1, r2)

    def test_out_of_cell_large_cell(self):
        a = ase.Atoms(
            "CC",
            positions=[[9.5, 0.5, 0.5], [10.1, 0.5, 0.5]],
            cell=[10, 10, 10],
            pbc=False,
        )
        i1, j1, r1 = neighbour_list("ijd", a, 1.1)
        a.set_cell([20, 10, 10])
        i2, j2, r2 = neighbour_list("ijd", a, 1.1)

        self.assertArrayAlmostEqual(i1, i2)
        self.assertArrayAlmostEqual(j1, j2)
        self.assertArrayAlmostEqual(r1, r2)

    def test_hexagonal_cell(self):
        for sx in range(3):
            a = ase.lattice.hexagonal.Graphite(
                "C", latticeconstant=(2.5, 10.0), size=[sx + 1, sx + 1, 1]
            )
            i = neighbour_list("i", a, 1.85)
            self.assertTrue(np.all(np.bincount(i) == 3))

    def test_first_neighbours(self):
        i = [1, 1, 1, 1, 3, 3, 3]
        self.assertArrayAlmostEqual(first_neighbours(5, i), [-1, 0, 4, 4, 7, 7])
        i = [0, 1, 2, 3, 4, 5]
        self.assertArrayAlmostEqual(first_neighbours(6, i), [0, 1, 2, 3, 4, 5, 6])
        i = [0, 1, 2, 3, 5, 6]
        self.assertArrayAlmostEqual(first_neighbours(8, i), [0, 1, 2, 3, 4, 4, 5, 6, 6])
        i = [0, 1, 2, 3, 3, 5, 6]
        self.assertArrayAlmostEqual(first_neighbours(8, i), [0, 1, 2, 3, 5, 5, 6, 7, 7])

    def test_multiple_elements(self):
        a = molecule("HCOOH")
        a.center(vacuum=5.0)
        i = neighbour_list("i", a, 1.85)
        self.assertArrayAlmostEqual(np.bincount(i), [2, 3, 1, 1, 1])

        cutoffs = {(1, 6): 1.2}
        i = neighbour_list("i", a, cutoffs)
        self.assertArrayAlmostEqual(np.bincount(i), [0, 1, 0, 0, 1])

        cutoffs = {(6, 8): 1.4}
        i = neighbour_list("i", a, cutoffs)
        self.assertArrayAlmostEqual(np.bincount(i), [1, 2, 1])

        cutoffs = {("H", "C"): 1.2, (6, 8): 1.4}
        i = neighbour_list("i", a, cutoffs)
        self.assertArrayAlmostEqual(np.bincount(i), [1, 3, 1, 0, 1])

    def test_noncubic(self):
        a = bulk("Al", cubic=False)
        i, j, d = neighbour_list("ijd", a, 3.1)
        self.assertArrayAlmostEqual(np.bincount(i), [12])
        self.assertArrayAlmostEqual(d, [2.86378246] * 12)

    def test_out_of_bounds(self):
        nat = 10
        atoms = ase.Atoms(
            numbers=range(nat),
            cell=[(0.2, 1.2, 1.4), (1.4, 0.1, 1.6), (1.3, 2.0, -0.1)],
        )
        atoms.set_scaled_positions(3 * np.random.random((nat, 3)) - 1)

        for p1 in range(2):
            for p2 in range(2):
                for p3 in range(2):
                    atoms.set_pbc((p1, p2, p3))
                    i, j, d, D, S = neighbour_list(
                        "ijdDS", atoms, atoms.numbers * 0.2 + 0.5
                    )
                    c = np.bincount(i, minlength=nat)
                    atoms2 = atoms.repeat((p1 + 1, p2 + 1, p3 + 1))
                    i2, j2, d2, D2, S2 = neighbour_list(
                        "ijdDS", atoms2, atoms2.numbers * 0.2 + 0.5
                    )
                    c2 = np.bincount(i2, minlength=nat)
                    c2.shape = (-1, nat)
                    dd = d.sum() * (p1 + 1) * (p2 + 1) * (p3 + 1) - d2.sum()
                    # dr = np.linalg.solve(
                    #     atoms.cell.T, (atoms.positions[1] - atoms.positions[0]).T
                    # ).T + np.array([0, 0, 3])
                    self.assertTrue(abs(dd) < 1e-10)
                    self.assertTrue(not (c2 - c).any())

    @pytest.mark.skip(reason="Test intentionally raises TypeError which crashes pytest-xdist workers in matrix jobs")
    def test_integer_cutoff(self):
        # issue #95: an integer global cutoff used to raise a TypeError
        a = bulk("Cu", cubic=True) * 2
        i_float = neighbour_list("i", a, 5.0)
        for cutoff in (5, np.int64(5), np.float32(5.0)):
            self.assertArrayAlmostEqual(neighbour_list("i", a, cutoff), i_float)
        self.assertArrayAlmostEqual(
            neighbour_list("i", a, np.full(len(a), 2, dtype=int)),
            neighbour_list("i", a, np.full(len(a), 2.0)))

    def test_wrong_number_of_cutoffs(self):
        nat = 10
        atoms = ase.Atoms(
            numbers=range(nat),
            cell=[(0.2, 1.2, 1.4), (1.4, 0.1, 1.6), (1.3, 2.0, -0.1)],
        )
        atoms.set_scaled_positions(3 * np.random.random((nat, 3)) - 1)
        exception_thrown = False
        try:
            i, j, d, D, S = neighbour_list("ijdDS", atoms, np.ones(len(atoms) - 1))
        except TypeError:
            exception_thrown = True
        self.assertTrue(exception_thrown)

    def test_shrink_wrapped_direct_call(self):
        a = io.read(f"{os.path.dirname(__file__)}/aC.cfg")
        r = a.positions
        j, dr, i, abs_dr, shift = neighbour_list("jDidS", positions=r, cutoff=1.85)

        self.assertTrue((np.bincount(i) == np.bincount(j)).all())

        dr_direct = r[j] - r[i]
        abs_dr_from_dr = np.sqrt(np.sum(dr * dr, axis=1))
        abs_dr_direct = np.sqrt(np.sum(dr_direct * dr_direct, axis=1))

        self.assertTrue(np.all(np.abs(abs_dr - abs_dr_from_dr) < 1e-12))
        self.assertTrue(np.all(np.abs(abs_dr - abs_dr_direct) < 1e-12))

        self.assertTrue(np.all(np.abs(dr - dr_direct) < 1e-12))


class TestTriplets(matscipytest.MatSciPyTestCase):

    def test_get_jump_indicies(self):
        first_triplets = get_jump_indicies(
            [0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4]
        )
        first_triplets_comp = [0, 3, 8, 11, 15, 19]
        assert np.all(first_triplets == first_triplets_comp)
        first_triplets = get_jump_indicies([0])
        first_triplets_comp = [0, 1]
        # print(first_triplets, first_triplets_comp)
        assert np.all(first_triplets == first_triplets_comp)

    def test_triplet_list(self):
        ij_t_comp = [
            0,
            0,
            1,
            1,
            2,
            2,
            3,
            3,
            4,
            4,
            5,
            5,
            6,
            6,
            7,
            7,
            8,
            8,
            9,
            9,
            10,
            10,
            11,
            11,
        ]
        ik_t_comp = [
            1,
            2,
            0,
            2,
            0,
            1,
            4,
            5,
            3,
            5,
            3,
            4,
            7,
            8,
            6,
            8,
            6,
            7,
            10,
            11,
            9,
            11,
            9,
            10,
        ]
        i_n = [0] * 2 + [1] * 4 + [2] * 4

        first_i = get_jump_indicies(i_n)
        ij_t_comp = [
            0,
            1,
            2,
            2,
            2,
            3,
            3,
            3,
            4,
            4,
            4,
            5,
            5,
            5,
            6,
            6,
            6,
            7,
            7,
            7,
            8,
            8,
            8,
            9,
            9,
            9,
        ]
        ik_t_comp = [
            1,
            0,
            3,
            4,
            5,
            2,
            4,
            5,
            2,
            3,
            5,
            2,
            3,
            4,
            7,
            8,
            9,
            6,
            8,
            9,
            6,
            7,
            9,
            6,
            7,
            8,
        ]

        a = triplet_list(first_i)
        assert np.all(a[0] == ij_t_comp)
        assert np.all(a[1] == ik_t_comp)

        first_i = np.array([0, 2, 6, 10], dtype="int32")
        a = triplet_list(first_i, [2.2] * 4 + [3.0] * 2 + [2.0] * 4, 2.6)
        ij_t_comp = [0, 1, 2, 3, 6, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9]
        ik_t_comp = [1, 0, 3, 2, 7, 8, 9, 6, 8, 9, 6, 7, 9, 6, 7, 8]
        assert np.all(a[0] == ij_t_comp)
        assert np.all(a[1] == ik_t_comp)

        first_i = np.array([0, 2, 6, 10], dtype="int32")
        a = triplet_list(first_i)
        ij_t_comp = [
            0,
            1,
            2,
            2,
            2,
            3,
            3,
            3,
            4,
            4,
            4,
            5,
            5,
            5,
            6,
            6,
            6,
            7,
            7,
            7,
            8,
            8,
            8,
            9,
            9,
            9,
        ]
        ik_t_comp = [
            1,
            0,
            3,
            4,
            5,
            2,
            4,
            5,
            2,
            3,
            5,
            2,
            3,
            4,
            7,
            8,
            9,
            6,
            8,
            9,
            6,
            7,
            9,
            6,
            7,
            8,
        ]
        assert np.all(a[0] == ij_t_comp)
        assert np.all(a[1] == ik_t_comp)

    def test_triplet_list_with_cutoff(self):
        first_i = np.array([0, 2, 6, 10], dtype="int32")
        a = triplet_list(first_i, [2.2] * 9 + [3.0], 2.6)
        ij_t_comp = [0, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 7, 7, 8, 8]
        ik_t_comp = [1, 0, 3, 4, 5, 2, 4, 5, 2, 3, 5, 2, 3, 4, 7, 8, 6, 8, 6, 7]
        assert np.all(a[0] == ij_t_comp)
        assert np.all(a[1] == ik_t_comp)

        first_i = np.array([0, 2, 6, 10], dtype="int32")
        a = triplet_list(first_i, [2.2] * 4 + [3.0] * 2 + [2.0] * 4, 2.6)
        ij_t_comp = [0, 1, 2, 3, 6, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9]
        ik_t_comp = [1, 0, 3, 2, 7, 8, 9, 6, 8, 9, 6, 7, 9, 6, 7, 8]
        assert np.all(a[0] == ij_t_comp)
        assert np.all(a[1] == ik_t_comp)


class TestNeighbourhood(matscipytest.MatSciPyTestCase):
    theta0 = np.pi / 3
    atoms = ase.Atoms(
        "H2O",
        positions=[[-1, 0, 0], [0, 0, 0], [np.cos(theta0), np.sin(theta0), 0]],
        cell=ase.cell.Cell.fromcellpar([10, 10, 10, 90, 90, 90]),
    )
    molecules = Molecules(
        bonds_connectivity=[[0, 1], [2, 1], [0, 2]],
        bonds_types=[1, 2, 3],
        angles_connectivity=[
            [0, 1, 2],
            [2, 0, 1],
            [1, 0, 2],
        ],
        angles_types=[1, 2, 3],
    )

    cutoff = CutoffNeighbourhood(cutoff=10.0)
    molecule = MolecularNeighbourhood(molecules)

    def test_pairs(self):
        cutoff_d = self.cutoff.get_pairs(self.atoms, "ijdD")
        molecule_d = self.molecule.get_pairs(self.atoms, "ijdD")
        mask_extra_bonds = self.molecule.connectivity["bonds"]["type"] >= 0

        # Lexicographic sort of pair indices, as in cutoff neighborhood
        p = CutoffNeighbourhood.lexsort(np.asarray(molecule_d[0:2]).T[mask_extra_bonds])

        # print("CUTOFF", cutoff_d)
        # print("MOLECULE", molecule_d)

        for c, m in zip(cutoff_d, molecule_d):
            print("c =", c)
            print("m =", m[mask_extra_bonds][p])
            self.assertArrayAlmostEqual(c, m[mask_extra_bonds][p], tol=1e-10)

    def test_triplets(self):
        cutoff_pairs = np.array(self.cutoff.get_pairs(self.atoms, "ij")).T
        molecules_pairs = np.array(self.molecule.get_pairs(self.atoms, "ij")).T
        cutoff_d = self.cutoff.get_triplets(self.atoms, "ijk")
        molecule_d = self.molecule.get_triplets(self.atoms, "ijk")

        # We compare:
        # - i_p[ij_t], j_p[ij_t]
        # - i_p[ik_t], j_p[ik_t]
        # - i_p[jk_t], j_p[jk_t]
        sort_cutoff, sort_molecules = [], []
        for c, m in zip(cutoff_d, molecule_d):
            sort_cutoff.append(CutoffNeighbourhood.lexsort(cutoff_pairs[c]))
            sort_molecules.append(CutoffNeighbourhood.lexsort(molecules_pairs[m]))
            cpairs = cutoff_pairs[c][sort_cutoff[-1]]
            mpairs = molecules_pairs[m][sort_molecules[-1]]

            print("c =", cpairs)
            print("m =", mpairs)
            self.assertArrayAlmostEqual(cpairs[:, 0], mpairs[:, 0], tol=1e-10)
            self.assertArrayAlmostEqual(cpairs[:, 1], mpairs[:, 1], tol=1e-10)

        # Testing computed distances and vectors
        cutoff_d = self.cutoff.get_triplets(self.atoms, "dD")
        molecule_d = self.molecule.get_triplets(self.atoms, "dD")

        for c, m, pc, pm in zip(cutoff_d, molecule_d, sort_cutoff, sort_molecules):
            self.assertArrayAlmostEqual(c[pc], m[pm], tol=1e-10)

    def test_pair_types(self):
        pass



def _brute_force_pairs(positions, cutoff, cell=None, pbc=(False, False, False)):
    """Directed pairs (i, j, shift) within cutoff, by enumerating images"""
    positions = np.asarray(positions)
    shifts = [np.zeros(3, dtype=int)]
    if any(pbc):
        ranges = [range(-2, 3) if p else range(1) for p in pbc]
        shifts = [np.array([r[k] for r, k in zip(ranges, idx)])
                  for idx in np.ndindex(*(len(r) for r in ranges))]
    pairs = set()
    for s in shifts:
        offset = s @ cell if cell is not None else np.zeros(3)
        d = np.linalg.norm(positions[None, :, :] + offset - positions[:, None, :], axis=-1)
        for i, j in zip(*np.nonzero(d < cutoff)):
            if i != j or s.any():
                pairs.add((int(i), int(j), tuple(int(x) for x in s)))
    return pairs


def _pairs(i, j, S=None):
    if S is None:
        S = np.zeros((len(i), 3), dtype=int)
    return set(zip(i.tolist(), j.tolist(), map(tuple, S.tolist())))


@pytest.mark.parametrize("tilt", [0, 1e-12])
def test_planar_molecule_without_cell(tilt):
    """Planar molecules, also planar only up to round-off, need no cell (#348)"""
    benzene = molecule("C6H6")
    benzene.rotate(tilt, "x")
    benzene.rotate(tilt, "y")
    i, j = neighbour_list("ij", positions=benzene.positions, cutoff=3.0)
    assert _pairs(i, j) == _brute_force_pairs(benzene.positions, 3.0)
    assert len(i) == 78


def test_single_atom_without_cell():
    i, j = neighbour_list("ij", positions=np.zeros((1, 3)), cutoff=3.0)
    assert len(i) == 0 and len(j) == 0


def test_far_from_origin_without_cell():
    """The binning cell follows the atoms, wherever they are"""
    water = molecule("H2O")
    water.positions += 1000.0
    i, j = neighbour_list("ij", water, 2.0)
    assert _pairs(i, j) == _brute_force_pairs(water.positions, 2.0)


def test_zero_cell_vector_non_periodic():
    """Zero cell vectors are allowed along non-periodic directions (#7, #348)"""
    slab = bulk("Cu", "fcc", a=3.6, cubic=True) * (2, 2, 2)
    slab.positions += [0.3, -0.2, 5.0]
    cell = slab.cell.array.copy()
    cell[2] = 0.0
    i, j, S = neighbour_list("ijS", positions=slab.positions, cell=cell,
                             pbc=[True, True, False], cutoff=3.0)
    assert _pairs(i, j, S) == _brute_force_pairs(slab.positions, 3.0, cell, (True, True, False))

    with pytest.raises(ValueError):
        neighbour_list("ij", positions=slab.positions, cell=cell,
                       pbc=[True, True, True], cutoff=3.0)


def test_cutoff_matrix_requires_matching_numbers():
    """A per-type cutoff matrix must be indexable by the atomic numbers (#6)"""
    a = bulk("Si", cubic=True)
    with pytest.raises(ValueError):
        neighbour_list("ij", a, np.full((2, 2), 3.0))


def test_defaultdict_cutoff():
    """A defaultdict cutoff stands for its default as a global cutoff"""
    from collections import defaultdict
    a = bulk("Si", cubic=True)
    i, j = neighbour_list("ij", a, defaultdict(lambda: 2.5))
    i_ref, j_ref = neighbour_list("ij", a, 2.5)
    np.testing.assert_array_equal(i, i_ref)
    np.testing.assert_array_equal(j, j_ref)


def test_molecular_triplets_sorted():
    """Triplets of a molecular neighbourhood are sorted by their first pair,
    and jk_t points to bond (j, k)"""
    neigh = TestNeighbourhood.molecule
    atoms = TestNeighbourhood.atoms
    i_p, j_p = neigh.get_pairs(atoms, "ij")
    ij_t, ik_t, jk_t = neigh.get_triplets(atoms, "ijk")
    assert np.all(np.diff(ij_t) >= 0)
    np.testing.assert_array_equal(i_p[ij_t], i_p[ik_t])
    np.testing.assert_array_equal(i_p[jk_t], j_p[ij_t])
    np.testing.assert_array_equal(j_p[jk_t], j_p[ik_t])


if __name__ == "__main__":
    unittest.main()
