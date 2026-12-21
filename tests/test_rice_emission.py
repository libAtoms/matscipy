#
# Copyright 2026 James Kermode (Warwick U.)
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

"""
Tests for Rice-Thompson dislocation emission criterion methods
on RectilinearAnisotropicCrack and CubicCrystalCrack.

References:
    J. R. Rice, JMPS (1992)
    G. E. Beltz and J. R. Rice, JMPS (1994)
    P. Andric and W. A. Curtin, JMPS (2017)
"""

import itertools
import unittest

import numpy as np

from matscipy.fracture_mechanics.crack import (
    RectilinearAnisotropicCrack,
    CubicCrystalCrack,
    barnett_lothe_L,
    hill_poisson_ratio,
    fcc_leading_partials,
    fcc_slip_systems,
)


class TestRiceEmissionEnergies(unittest.TestCase):
    """Test the g1e and g1e_fcc energy release rate methods."""

    def setUp(self):
        self.crack = RectilinearAnisotropicCrack()

    def test_g1e_returns_max_gamma(self):
        """g1e should simply return the unstable stacking fault energy."""
        for gamma in [0.1, 0.5, 1.0, 2.5]:
            self.assertAlmostEqual(self.crack.g1e(gamma), gamma)

    def test_g1e_fcc_low_surface_energy(self):
        """When surface_energy <= 3.45 * max_gamma, g1e_fcc = max_gamma."""
        max_gamma = 1.0
        # At the boundary: surface_energy = 3.45 * max_gamma
        self.assertAlmostEqual(self.crack.g1e_fcc(3.45, max_gamma), max_gamma)
        # Below the boundary
        self.assertAlmostEqual(self.crack.g1e_fcc(3.0, max_gamma), max_gamma)
        self.assertAlmostEqual(self.crack.g1e_fcc(1.0, max_gamma), max_gamma)

    def test_g1e_fcc_high_surface_energy(self):
        """When surface_energy > 3.45 * max_gamma,
        g1e_fcc = 0.145 * surface_energy + 0.5 * max_gamma (Andric & Curtin)."""
        max_gamma = 1.0
        surface_energy = 4.0  # > 3.45
        expected = 0.145 * surface_energy + 0.5 * max_gamma
        self.assertAlmostEqual(
            self.crack.g1e_fcc(surface_energy, max_gamma), expected
        )

    def test_g1e_fcc_continuity_at_boundary(self):
        """Check that the two branches are close at the transition point."""
        max_gamma = 1.0
        # Just below boundary
        se_below = 3.45 * max_gamma
        g_below = self.crack.g1e_fcc(se_below, max_gamma)
        # Just above boundary
        se_above = 3.45 * max_gamma + 0.01
        g_above = self.crack.g1e_fcc(se_above, max_gamma)
        # The Andric-Curtin formula is designed to be approximately continuous
        self.assertAlmostEqual(g_below, g_above, places=2)


class TestRiceEmissionK1e(unittest.TestCase):
    """Test k1e_iso and k1e_aniso, the critical stress intensity factors for
    dislocation emission, against Rice's isotropic result and k1g."""

    E, nu = 100.0, 0.3  # GPa
    angles = [(theta, phi) for theta in (np.pi / 6, np.pi / 4, np.radians(70.5))
              for phi in (0.0, np.pi / 6)]

    def _make_isotropic_crack(self, E, nu):
        """Create a CubicCrystalCrack for an isotropic material."""
        K = E / (3.0 * (1 - 2 * nu))
        C44 = E / (2.0 * (1 + nu))
        C11 = K + 4.0 * C44 / 3.0
        C12 = K - 2.0 * C44 / 3.0
        return CubicCrystalCrack([1, 0, 0], [0, 1, 0], C11, C12, C44)

    def test_hill_poisson_ratio(self):
        crack = self._make_isotropic_crack(self.E, self.nu)
        self.assertAlmostEqual(hill_poisson_ratio(crack.C), self.nu, places=10)
        # orientation independent for an anisotropic crystal
        nus = [hill_poisson_ratio(CubicCrystalCrack(s, f, 243., 145., 116.).C)
               for s, f in (([1, 1, 0], [0, 0, 1]), ([1, 1, 1], [1, -1, 0]))]
        self.assertAlmostEqual(nus[0], nus[1], places=10)

    def test_barnett_lothe_L_isotropic(self):
        """Energy tensor of an isotropic material: mu/(1-nu) for edge, mu for screw."""
        crack = self._make_isotropic_crack(self.E, self.nu)
        mu = self.E / (2 * (1 + self.nu))
        np.testing.assert_allclose(barnett_lothe_L(crack.C),
                                   np.diag([mu / (1 - self.nu)] * 2 + [mu]), rtol=1e-12, atol=1e-10)

    def test_k1e_iso_vs_griffith(self):
        """K1e/K1c must equal sqrt(G_Ie / G_c) with Rice's G_Ie and G_c = 2 gamma_s,
        i.e. k1e_iso is in the same units as k1g."""
        crack = self._make_isotropic_crack(self.E, self.nu)
        gamma = 1.0
        for theta, phi in self.angles:
            G_Ie = 8 * gamma * (1 + (1 - self.nu) * np.tan(phi)**2) / (
                (1 + np.cos(theta)) * np.sin(theta)**2)
            self.assertAlmostEqual(crack.k1e_iso(gamma, phi, theta) / crack.k1g(gamma),
                                   np.sqrt(G_Ie / (2 * gamma)), places=8)

    def test_k1e_iso_plane_strain_isotropic(self):
        """For an isotropic material K = sqrt(G E / (1 - nu^2))."""
        crack = self._make_isotropic_crack(self.E, self.nu)
        theta, phi = np.pi / 4, 0.0
        G_Ie = 8 / ((1 + np.cos(theta)) * np.sin(theta)**2)
        self.assertAlmostEqual(crack.k1e_iso(1.0, phi, theta),
                               np.sqrt(G_Ie * self.E / (1 - self.nu**2)), places=6)

    def test_k1e_aniso_isotropic_limit(self):
        """Beltz-Rice anisotropic result reduces to Rice's isotropic one,
        including for slip directions with a screw component (phi != 0)."""
        crack = self._make_isotropic_crack(self.E, self.nu)
        for theta, phi in self.angles:
            self.assertAlmostEqual(crack.k1e_aniso(1.0, phi, theta) /
                                   crack.k1e_iso(1.0, phi, theta), 1.0, places=6)

    def test_k1e_scales_as_sqrt_gamma(self):
        crack = CubicCrystalCrack([1, 1, 0], [0, 0, 1], 243., 145., 116.)
        theta = np.radians(54.7)
        for k1e in (crack.k1e_iso, crack.k1e_aniso):
            self.assertAlmostEqual(k1e(4.0, 0.0, theta) / k1e(1.0, 0.0, theta), 2.0,
                                   places=8)

    def test_k1e_aniso_depends_on_orientation(self):
        """For an anisotropic (Fe-like, GPa) crystal the Beltz-Rice K1e differs
        between crack systems, while the isotropic estimate does not change
        relative to k1g."""
        theta = np.radians(54.7)
        ratios_aniso, ratios_iso = [], []
        for surface, front in (([1, 1, 0], [0, 0, 1]), ([0, 0, 1], [1, 1, 0])):
            crack = CubicCrystalCrack(surface, front, 243., 145., 116.)
            ratios_aniso.append(crack.k1e_aniso(1.0, 0.0, theta) / crack.k1g(1.0))
            ratios_iso.append(crack.k1e_iso(1.0, 0.0, theta) / crack.k1g(1.0))
        # reference values from the Stroh eigenvector route (agrees with the
        # Barnett-Lothe integral to ~1e-15 where the eigenproblem is well conditioned)
        np.testing.assert_allclose(ratios_aniso, [1.7942, 2.2715], atol=1e-4)
        self.assertAlmostEqual(ratios_iso[0], ratios_iso[1], places=8)

    def test_explicit_nu(self):
        crack = self._make_isotropic_crack(self.E, self.nu)
        self.assertAlmostEqual(crack.k1e_iso(1.0, 0.3, 0.8, nu=self.nu),
                               crack.k1e_iso(1.0, 0.3, 0.8), places=10)

    def test_missing_elastic_constants(self):
        crack = RectilinearAnisotropicCrack()
        with self.assertRaises(ValueError):
            crack.k1e_aniso(1.0, 0.0, np.pi / 4)
        with self.assertRaises(ValueError):
            crack.k1e_iso(1.0, 0.0, np.pi / 4)


class TestFCCLeadingPartials(unittest.TestCase):

    def test_stacking(self):
        """Shifting the layers above a {111} plane by a leading partial must put the first
        of them onto the projected positions of the layer below the plane (intrinsic
        stacking fault), not onto those of the layer directly below (AA stacking)."""
        from ase.build import bulk
        atoms = bulk('Ni', 'fcc', a=1.0, cubic=True).repeat((5, 5, 5))
        r = atoms.positions - atoms.positions[np.argmin(np.linalg.norm(
            atoms.positions - atoms.cell.sum(axis=0) / 2, axis=1))]
        d = 1 / np.sqrt(3)  # {111} interplanar spacing for a = 1
        for n in itertools.product((-1, 1), repeat=3):
            nh = np.array(n) / np.sqrt(3)
            h = r @ nh
            proj = r - np.outer(h, nh)
            above = proj[np.abs(h - d) < 1e-6]
            below = proj[np.abs(h + d) < 1e-6]
            origin = proj[np.abs(h) < 1e-6]
            p = above[np.argmin(np.linalg.norm(above, axis=1))]
            for b in fcc_leading_partials(n):
                self.assertEqual(np.dot(b, n), 0)
                q = p + b / 6
                self.assertLess(np.min(np.linalg.norm(below - q, axis=1)), 1e-6)
                self.assertGreater(np.min(np.linalg.norm(origin - q, axis=1)), 0.1)

    def test_invalid_normal(self):
        with self.assertRaises(ValueError):
            fcc_leading_partials([1, 1, 0])

    def test_slip_systems(self):
        systems = fcc_slip_systems()
        self.assertEqual(len(systems), 4)
        for n, b in systems:
            np.testing.assert_array_equal(b.sum(axis=0), 0)


class TestEmissionSystems(unittest.TestCase):
    """Automatic theta and phi for emission of leading partials in fcc."""

    # Ni, Mishin EAM (GPa) and gamma_usf, gamma_s (0.1 J/m^2 = GPa A),
    # P. Andric and W. A. Curtin, JMPS 106, 315 (2017), Table 4
    C11, C12, C44 = 247.9, 147.8, 124.8
    gamma_usf, gamma_s = 3.68, 16.31

    def crack(self, surface, front, *C):
        return CubicCrystalCrack(surface, front, *(C or (self.C11, self.C12, self.C44)))

    def test_andric_curtin_orientation(self):
        """Andric and Curtin's mode I crack, X = [-1-12], Y = [111], Z = [-110], emits the
        90 degree partial a/6[112] on (11-1), at theta = 70.53 degrees and phi = 0."""
        crack = self.crack([1, 1, 1], [-1, 1, 0])
        np.testing.assert_allclose(crack.third_dir, np.array([-1, -1, 2]) / np.sqrt(6))
        systems = crack.k1e_emission(self.gamma_usf)
        best = systems[0]
        self.assertEqual(best['side'], 'upper')
        np.testing.assert_array_equal(best['burgers'], [1, 1, 2])
        self.assertAlmostEqual(best['theta'], np.arccos(1 / 3), places=10)
        self.assertAlmostEqual(best['phi'], 0.0, places=10)
        self.assertAlmostEqual(best['k1e'],
                               crack.k1e_aniso(self.gamma_usf, 0.0, np.arccos(1 / 3)),
                               places=10)
        # the lower half-line of the same plane emits the 30 degree partials (phi = +-60)
        lower = [s for s in systems if s['side'] == 'lower']
        self.assertEqual(len(lower), 2)
        for s in lower:
            self.assertAlmostEqual(s['theta'], np.arccos(1 / 3) - np.pi, places=10)
            self.assertAlmostEqual(abs(s['phi']), np.pi / 3, places=10)
        # the crack plane (111) is not a slip plane for mode I emission
        for s in systems:
            self.assertGreater(np.linalg.norm(np.cross(s['plane'], [1, 1, 1])), 0)

    def test_andric_curtin_table4(self):
        """The elastic factor o(theta, phi) of K_Ie = sqrt(gamma_usf o) / F12(theta), for
        the automatically found emission system, against Table 4 of Andric and Curtin (2017).
        Cr50 and Cr90 are left out: their tabulated elastic constants do not reproduce the
        tabulated o, for a reason we have not established."""
        table4 = {  # C11, C12, C44, o(theta=70.5, phi=0), all in GPa
            'Al (Mishin)': (113.4, 61.5, 31.6, 87.9), 'Al (Ercolessi)': (118.0, 62.2, 36.7, 97.0),
            'Au': (183.2, 158.7, 45.3, 101.0), 'Ag': (129.1, 91.7, 56.7, 115.4),
            'Cu': (169.9, 122.6, 76.2, 152.1), 'Pd': (221.1, 183.0, 72.6, 152.2),
            'Ni': (247.9, 147.8, 124.8, 249.8), 'Cr10': (301.3, 171.5, 156.7, 311.2),
            'Cr20': (276.6, 165.6, 148.7, 287.5), 'Cr33': (246.6, 158.1, 138.5, 257.8),
            'Cr40': (232.6, 154.7, 133.7, 243.7), 'Cr60': (205.5, 150.3, 124.6, 214.7),
            'Cr70': (204.5, 152.8, 124.6, 212.4), 'Cr80': (211.2, 159.0, 127.9, 218.1),
            'Cr100': (247.3, 182.5, 145.5, 253.3)}
        for name, (C11, C12, C44, o_ref) in table4.items():
            crack = self.crack([1, 1, 1], [-1, 1, 0], C11, C12, C44)
            best = crack.k1e_emission(1.0)[0]
            theta, phi = best['theta'], best['phi']
            self.assertAlmostEqual(theta, np.arccos(1 / 3), places=10, msg=name)
            self.assertAlmostEqual(phi, 0.0, places=10, msg=name)
            S = np.array([[np.cos(theta), np.sin(theta), 0],
                          [-np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
            s = np.array([np.cos(phi), 0, np.sin(phi)])
            o = 2 * s @ S @ barnett_lothe_L(crack.C) @ S.T @ s
            self.assertAlmostEqual(o / o_ref, 1.0, delta=3e-3, msg=name)

    def test_equivalent_descriptions(self):
        """Reversing the crack front (with third_dir, a rotation by pi about y) describes
        the same crack, so the K1e values must agree, although upper and lower half-lines
        swap."""
        k_a = [s['k1e'] for s in self.crack([1, 1, 1], [-1, 1, 0]).k1e_emission(1.0)]
        k_b = [s['k1e'] for s in self.crack([1, 1, 1], [1, -1, 0]).k1e_emission(1.0)]
        np.testing.assert_allclose(k_a, k_b, rtol=1e-10)
        # a cubic symmetry operation on both surface and front changes nothing either
        k_c = [s['k1e'] for s in self.crack([-1, 1, 1], [1, 1, 0]).k1e_emission(1.0)]
        np.testing.assert_allclose(k_a, k_c, rtol=1e-10)

    def test_mirror_symmetry(self):
        """(001)[110] is symmetric under y -> -y, so upper and lower half-lines give the
        same set of (|theta|, |phi|, K1e)."""
        systems = self.crack([0, 0, 1], [1, 1, 0]).k1e_emission(1.0)
        key = lambda s: (round(abs(s['theta']), 8), round(abs(s['phi']), 8),
                         round(s['k1e'], 8))
        upper = sorted(key(s) for s in systems if s['side'] == 'upper')
        lower = sorted(key(s) for s in systems if s['side'] == 'lower')
        self.assertEqual(upper, lower)
        self.assertEqual(len(systems), 6)
        # the obtuse half-line (theta = 125.3 deg) with phi = 0 beats theta = 54.7 deg
        # with phi = +-60 deg in Ni
        self.assertAlmostEqual(abs(systems[0]['theta']), np.pi - np.arccos(1 / np.sqrt(3)),
                               places=10)
        self.assertAlmostEqual(systems[0]['phi'], 0.0, places=10)

    def test_signed_angles_low_symmetry(self):
        """For a general orientation the sign of theta and phi matters; the systems
        returned must give exactly the K1e of k1e_aniso for those signed angles."""
        crack = self.crack([5, -4, 1], [1, 2, 3])
        systems = crack.k1e_emission(1.0)
        self.assertEqual(len(systems), 3)
        for s in systems:
            self.assertAlmostEqual(s['k1e'], abs(crack.k1e_aniso(1.0, s['phi'], s['theta'])),
                                   places=12)
        best = systems[0]
        self.assertEqual(best['side'], 'lower')
        self.assertAlmostEqual(best['theta'], -np.pi / 2, places=10)
        self.assertLess(best['phi'], 0)
        # an unsigned theta (here +90 instead of -90 degrees) would be ~8% off
        self.assertGreater(abs(crack.k1e_aniso(1.0, best['phi'], -best['theta'])
                               / best['k1e'] - 1), 5e-2)

    def test_isotropic(self):
        """Isotropic material: anisotropic and isotropic criteria agree system by system."""
        E, nu = 100.0, 0.3
        K, C44 = E / (3 * (1 - 2 * nu)), E / (2 * (1 + nu))
        crack = self.crack([0, 0, 1], [1, 1, 0], K + 4 * C44 / 3, K - 2 * C44 / 3, C44)
        aniso = crack.k1e_emission(1.0)
        iso = crack.k1e_emission(1.0, method='iso')
        self.assertEqual(len(aniso), len(iso))
        for a, i in zip(aniso, iso):
            self.assertAlmostEqual(a['k1e'] / i['k1e'], 1.0, places=6)

    def test_andric_curtin_g1e(self):
        """Andric-Curtin criterion: K1e from G_Ie = 0.145 gamma_s + 0.5 gamma_usf."""
        crack = self.crack([1, 1, 1], [-1, 1, 0])
        g = crack.crack.g1e_fcc(self.gamma_s, self.gamma_usf)
        self.assertAlmostEqual(g, 0.145 * self.gamma_s + 0.5 * self.gamma_usf)
        self.assertAlmostEqual(crack.k1e_emission(g)[0]['k1e'] /
                               crack.k1e_emission(self.gamma_usf)[0]['k1e'],
                               np.sqrt(g / self.gamma_usf), places=10)

    def test_custom_slip_systems(self):
        """User-given slip systems: a single plane, and either normal sign."""
        crack = self.crack([1, 1, 1], [-1, 1, 0])
        ref = crack.emission_systems()
        for n in ([1, 1, -1], [-1, -1, 1]):
            systems = crack.emission_systems([(n, fcc_leading_partials(n))])
            self.assertEqual(len(systems), len(ref))
            for s, r in zip(systems, ref):
                self.assertAlmostEqual(s['theta'], r['theta'], places=12)
                self.assertAlmostEqual(s['phi'], r['phi'], places=12)
                np.testing.assert_array_equal(s['burgers'], r['burgers'])

    def test_no_slip_plane(self):
        """No {111} plane contains [001]."""
        crack = self.crack([1, 1, 0], [0, 0, 1])
        self.assertEqual(crack.emission_systems(), [])
        with self.assertRaisesRegex(ValueError, 'no slip plane contains the crack front'):
            crack.k1e_emission(1.0)
        with self.assertRaises(ValueError):
            crack.emission_systems('bcc')
        with self.assertRaises(ValueError):
            self.crack([1, 1, 1], [-1, 1, 0]).k1e_emission(1.0, method='foo')

    def test_only_crack_plane_contains_front(self):
        """[11-2] lies in (111) only, which is the crack plane."""
        crack = self.crack([1, 1, 1], [1, 1, -2])
        self.assertEqual(crack.emission_systems(), [])
        with self.assertRaisesRegex(ValueError, 'is the crack plane'):
            crack.k1e_emission(1.0)

    def test_no_burgers_vector_along_shear(self):
        """A pure screw Burgers vector is not driven by mode I loading."""
        crack = self.crack([1, 1, 1], [-1, 1, 0])
        with self.assertRaisesRegex(ValueError, 'no Burgers vector'):
            crack.k1e_emission(1.0, slip_systems=[([1, 1, -1], [[-1, 1, 0], [1, -1, 0]])])


if __name__ == '__main__':
    unittest.main()
