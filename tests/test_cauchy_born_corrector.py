import unittest
import numpy as np
from ase.build import bulk
from ase.lattice.cubic import Diamond
from ase.optimize.precon import PreconLBFGS
from ase.filters import FrechetCellFilter
from matscipy.cauchy_born import CubicCauchyBorn
from matscipy.calculators.manybody.explicit_forms.stillinger_weber import StillingerWeber, Holland_Marder_PRL_80_746_Si
from matscipy.calculators.manybody import Manybody
from scipy.linalg import sqrtm
import ase.io
import matscipytest
from matscipy.elasticity import Voigt_6_to_full_3x3_strain


class TestPredictCauchyBornShifts(matscipytest.MatSciPyTestCase):
    """
    Tests of Cauchy-Born shift prediction in the case of multilattices.

    We test with a cubic Silicon diamond multi-lattice
    """

    def setUp(self):
        el = 'Si'  # chemical element
        si = Diamond(el, latticeconstant=5.43, size=[1, 1, 1],
                     directions=[[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        calc = Manybody(**StillingerWeber(Holland_Marder_PRL_80_746_Si))
        si.calc = calc
        ecf = FrechetCellFilter(si)
        opt = PreconLBFGS(ecf)
        opt.run(fmax=1e-6, smax=1e-6)
        # print(si.get_positions())
        a0 = si.cell[0, 0]
        # print(a0)
        self.cb = CubicCauchyBorn(el, a0, calc, lattice=Diamond)
        self.unit_cell = si

    def test_set_sublattice(self):
        A = np.eye(3)
        self.cb.set_sublattices(self.unit_cell, A)
        assert np.array_equal(self.cb.lattice1mask, np.array(
            [True, False, True, False, True, False, True, False], dtype=bool))
        assert np.array_equal(self.cb.lattice2mask, np.array(
            [False, True, False, True, False, True, False, True], dtype=bool))

    def test_eval_shift_preserves_primitive_basis_change(self):
        unitcell = bulk("Si", "diamond", a=self.cb.a0)
        rebased = unitcell.copy()
        basis_change = np.array([[1, 1, 0], [0, 1, 0], [0, 0, 1]])
        rebased.set_cell(basis_change @ unitcell.cell.array, scale_atoms=False)
        strain = np.array([0.01, -0.01, 0.005, 0.015, -0.02, 0.01])

        expected = self.cb.eval_shift(strain, unitcell)
        actual = self.cb.eval_shift(strain, rebased)

        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-8)

    def test_fit_taylor_model(self):
        self.cb.fit_taylor()
        print(self.cb.grad_f)
        print(self.cb.hess_f)
        grad_f = np.array([0.00000000e+00, 0.00000000e+00, 0.00000000e+00,
                          -5.49975395e-01, 0.00000000e+00, -2.22044605e-12])
        hess_f = np.array([[0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 
                               1.01979464e-01, 1.66533454e-08, 1.66533454e-08],
                           [0.00000000e+00, 0.00000000e+00, 0.00000000e+00,
                               4.56155597e-01, -1.66533454e-08, 0.00000000e+00],
                           [0.00000000e+00, 0.00000000e+00, 0.00000000e+00,
                               4.56155608e-01, 0.00000000e+00, 0.00000000e+00],
                           [1.01979464e-01, 4.56155597e-01, 4.56155608e-01,
                               0.00000000e+00, 0.00000000e+00, 0.00000000e+00],
                           [1.66533454e-08, -1.66533454e-08, 0.00000000e+00,
                               0.00000000e+00, 0.00000000e+00, 0.00000000e+00],
                           [1.66533454e-08, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00]])
        assert np.allclose(self.cb.grad_f, grad_f, atol=1e-6)
        assert np.allclose(self.cb.hess_f, hess_f, atol=1e-6)

    def E_cart3D(self, x, y, z, eps=None):
        eps = np.reshape(eps,[1,6])
        eps_vec = np.repeat(eps,len(x),axis=0)
        E = Voigt_6_to_full_3x3_strain(eps_vec)
        return E

    def E_cylind3D(self, r, theta, z, eps=None):
        eps = np.reshape(eps,[1,6])
        eps_vec = np.repeat(eps,len(r),axis=0)
        E = Voigt_6_to_full_3x3_strain(eps_vec)
        return E

    def F_cart3D(self, x, y, z, eps=None):
        eps = np.reshape(eps,[1,6])
        eps_vec = np.repeat(eps,len(x),axis=0)
        E = Voigt_6_to_full_3x3_strain(eps_vec)
        U = np.zeros_like(E)
        for i in range(np.shape(E)[0]):
            U[i, :, :] = sqrtm((2*E[i, :, :])+np.eye(3))
        return U  # with no rigid rotation, U is F

    def F_cylind3D(self, r, theta, z, eps=None):
        eps = np.reshape(eps,[1,6])
        eps_vec = np.repeat(eps,len(r),axis=0)
        E = Voigt_6_to_full_3x3_strain(eps_vec)
        U = np.zeros_like(E)
        for i in range(np.shape(E)[0]):
            U[i, :, :] = sqrtm((2*E[i, :, :])+np.eye(3))
        return U  # with no rigid rotation, U is F

    def model_prediction(self, dirs, eps, method, E_func=None, F_func=None, coordinates='cart3D', atol=1.5e-5, returnvals=False):
        # print(dirs,coordinates)
        # Get rotation matrix from dirs (A)
        A = np.zeros([3, 3])
        for i, direction in enumerate(dirs):
            direction = np.array(direction)
            direction = (1/np.linalg.norm(direction))*direction
            A[:, i] = direction

        # generate rotated unitcell (according to dirs)
        atoms = Diamond(self.cb.el, latticeconstant=self.cb.a0,
                        size=[1, 1, 1], directions=dirs)
        atoms.set_pbc([True, True, True])
        atoms.calc = self.cb.calc
        atoms_copy = atoms.copy()
        self.cb.set_sublattices(atoms, A)
        shift_diff_true = self.cb.eval_shift(
            eps, atoms)  # lab frame shift diff
        if E_func is not None:
            shifts = self.cb.predict_shifts(
                A, atoms, E_func=E_func, eps=eps, method=method, coordinates=coordinates)
            shift_diff_predicted = shifts[0, :]
        elif F_func is not None:
            shifts = self.cb.predict_shifts(
                A, atoms, F_func=F_func, eps=eps, method=method, coordinates=coordinates)
            shift_diff_predicted = shifts[0, :]
        # print(shift_diff_predicted,shift_diff_true)
        # print(shift_diff_predicted-shift_diff_true)
        assert np.allclose(shift_diff_predicted, shift_diff_true, atol=atol)
        if returnvals:
            return atoms_copy, shifts, np.linalg.norm(shift_diff_predicted-shift_diff_true), A

    def test_taylor_model_E(self):
        self.cb.fit_taylor()
        eps_vals = [np.array([0, 0, 0, 0.0001, 0, 0]),
                    np.array([0.0001, 0, 0.0001, 0.0001, 0.0001, 0]),
                    np.array([0, 0, 0, 0.0001, 0, 0]),
                    np.array([0, 0, 0, 0.0001, 0, 0])]

        dir_vals = [[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                    [[1, 1, 0], [-1, 1, 0], np.cross([1, 1, 0], [-1, 1, 0])],
                    [[1, 1, 1], [-2, 1, 1], np.cross([1, 1, 1], [-2, 1, 1])],
                    [[1, 1, 0], [-1, 1, 0], np.cross([1, 1, 0], [-1, 1, 0])]]

        funcs = [self.E_cart3D, self.E_cart3D, self.E_cart3D, self.E_cylind3D]
        coords = ['cart3D', 'cart3D', 'cart3D', 'cylind3D']
        for i in range(len(funcs)):
            self.model_prediction(
                dir_vals[i], eps_vals[i], method='taylor', E_func=funcs[i], coordinates=coords[i], atol=1e-7)

    def test_taylor_model_F(self):
        self.cb.fit_taylor()
        eps_vals = [np.array([0, 0, 0, 0.0001, 0, 0]),
                    np.array([0.0001, 0, 0.0001, 0.0001, 0.0001, 0]),
                    np.array([0, 0, 0, 0.0001, 0, 0]),
                    np.array([0, 0, 0, 0.0001, 0, 0])]

        dir_vals = [[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                    [[1, 1, 0], [-1, 1, 0], np.cross([1, 1, 0], [-1, 1, 0])],
                    [[1, 1, 1], [-2, 1, 1], np.cross([1, 1, 1], [-2, 1, 1])],
                    [[1, 1, 0], [-1, 1, 0], np.cross([1, 1, 0], [-1, 1, 0])]]

        funcs = [self.F_cart3D, self.F_cart3D, self.F_cart3D, self.F_cylind3D]
        coords = ['cart3D', 'cart3D', 'cart3D', 'cylind3D']
        for i in range(len(funcs)):
            self.model_prediction(
                dir_vals[i], eps_vals[i], method='taylor', F_func=funcs[i], coordinates=coords[i], atol=1e-7)

    def test_fit_regression_model(self):
        self.cb.initial_regression_fit()

    def test_regression_model_E(self):
        self.cb.initial_regression_fit()
        eps_vals = [np.array([0, 0, 0, 0.0001, 0, 0]),
                    np.array([0.0001, 0, 0.0001, 0.0001, 0.0001, 0]),
                    np.array([0, 0, 0, 0.0001, 0, 0]),
                    np.array([0, 0, 0, 0.0001, 0, 0])]

        dir_vals = [[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                    [[1, 1, 0], [-1, 1, 0], np.cross([1, 1, 0], [-1, 1, 0])],
                    [[1, 1, 1], [-2, 1, 1], np.cross([1, 1, 1], [-2, 1, 1])],
                    [[1, 1, 0], [-1, 1, 0], np.cross([1, 1, 0], [-1, 1, 0])]]

        funcs = [self.E_cart3D, self.E_cart3D, self.E_cart3D, self.E_cylind3D]
        coords = ['cart3D', 'cart3D', 'cart3D', 'cylind3D']
        for i in range(len(funcs)):
            self.model_prediction(
                dir_vals[i], eps_vals[i], method='regression', E_func=funcs[i], coordinates=coords[i], atol=1e-6)

    def test_regression_model_F(self):
        self.cb.initial_regression_fit()
        eps_vals = [np.array([0, 0, 0, 0.0001, 0, 0]),
                    np.array([0.0001, 0, 0.0001, 0.0001, 0.0001, 0]),
                    np.array([0, 0, 0, 0.0001, 0, 0]),
                    np.array([0, 0, 0, 0.0001, 0, 0])]

        dir_vals = [[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                    [[1, 1, 0], [-1, 1, 0], np.cross([1, 1, 0], [-1, 1, 0])],
                    [[1, 1, 1], [-2, 1, 1], np.cross([1, 1, 1], [-2, 1, 1])],
                    [[1, 1, 0], [-1, 1, 0], np.cross([1, 1, 0], [-1, 1, 0])]]

        funcs = [self.F_cart3D, self.F_cart3D, self.F_cart3D, self.F_cylind3D]
        coords = ['cart3D', 'cart3D', 'cart3D', 'cylind3D']
        for i in range(len(funcs)):
            self.model_prediction(
                dir_vals[i], eps_vals[i], method='regression', F_func=funcs[i], coordinates=coords[i], atol=1e-6)

    def test_regression_model_refit(self):
        self.cb.initial_regression_fit()
        eps = np.array([0.01, 0, 0.01, 0.01, 0, -0.01])
        dirs = [[1, 1, 1], [-2, 1, 1], np.cross([1, 1, 1], [-2, 1, 1])]
        func = self.E_cart3D
        coordinates = 'cart3D'
        atoms, shifts, shift_err_before, A = self.model_prediction(
            dirs, eps, method='regression', E_func=func, coordinates=coordinates, atol=5e-4, returnvals=True)
        atoms_copy = atoms.copy()
        atoms_copy.calc = self.cb.calc
        self.cb.apply_shifts(atoms_copy, shifts)
        forces_after = atoms_copy.get_forces()
        converged, err = self.cb.check_for_refit(
            A, atoms_copy, forces_after, E_func=func, eps=eps, tol=1e-4, refit_points=2)
        atoms, shifts, shift_err_after, A = self.model_prediction(
            dirs, eps, method='regression', E_func=func, coordinates=coordinates, atol=5e-4, returnvals=True)
        assert shift_err_after < shift_err_before
        # print(shift_err_before,shift_err_after)

    def E_cart3D_with_de(self, x, y, z, eps=None, de=0):
        eps_arr = eps.copy()
        eps_arr[1] += de
        eps_arr = np.reshape(eps_arr,[1,6])
        eps_vec = np.repeat(eps_arr,len(x),axis=0)
        print('eps_vec', eps_vec[0,:])
        E = Voigt_6_to_full_3x3_strain(eps_vec)
        print('E out', E[0,:,:])
        return E

    def test_regression_model_gradient_E(self):
        self.cb.initial_regression_fit()
        eps = np.array([0.01, 0, 0.01, 0.01, 0, -0.01])
        dirs = [[1, 1, 1], [-2, 1, 1], np.cross([1, 1, 1], [-2, 1, 1])]
        func = self.E_cart3D_with_de
        coordinates = 'cart3D'
        # print('MAKING RAW PREDICION WITH NO ADDED EPS')
        atoms, shifts, shift_err_before, A = self.model_prediction(
            dirs, eps, method='regression', E_func=func, coordinates=coordinates, atol=5e-4, returnvals=True)
        atoms_copy_init = atoms.copy()
        self.cb.apply_shifts(atoms_copy_init, shifts)
        # find the gradient using the strain function finite differences
        de = 1e-5
        nu_grad = self.cb.get_shift_gradients(A, atoms,
                                              E_func=func, coordinates='cart3D', eps=eps, de=de)

        # find the gradients manually by finite differences
        eps_down = eps.copy()
        eps_down[1] -= de

        atoms, shifts_down, shift_err_before, A = self.model_prediction(
            dirs, eps_down, method='regression', E_func=func, coordinates=coordinates, atol=5e-4, returnvals=True)
        atoms_copy_down = atoms.copy()
        self.cb.apply_shifts(atoms_copy_down, shifts_down)

        eps_up = eps.copy()
        eps_up[1] += de
        atoms, shifts_up, shift_err_before, A = self.model_prediction(
            dirs, eps_up, method='regression', E_func=func, coordinates=coordinates, atol=5e-4, returnvals=True)

        atoms_copy_up = atoms.copy()
        self.cb.apply_shifts(atoms_copy_up, shifts_up)
        # print(shifts_up-shifts_down)
        nu_grad_fd = (atoms_copy_up.get_positions() -
                      atoms_copy_down.get_positions())/(2*de)
        # print(nu_grad_fd-nu_grad)
        assert np.allclose(nu_grad_fd, nu_grad, 1e-8)

    def F_cart3D_with_de(self, x, y, z, eps=None, de=0):
        eps_arr = eps.copy()
        eps_arr[1] += de
        eps_arr = np.reshape(eps_arr,[1,6])
        eps_vec = np.repeat(eps_arr,len(x),axis=0)
        E = Voigt_6_to_full_3x3_strain(eps_vec)
        U = np.zeros_like(E)
        for i in range(np.shape(E)[0]):
            U[i, :, :] = sqrtm((2*E[i, :, :])+np.eye(3))
        return U

    def test_regression_model_gradient_F(self):
        self.cb.initial_regression_fit()
        eps = np.array([0.01, 0, 0.01, 0.01, 0, -0.01])
        dirs = [[1, 1, 1], [-2, 1, 1], np.cross([1, 1, 1], [-2, 1, 1])]
        func = self.F_cart3D_with_de
        coordinates = 'cart3D'
        # print('MAKING RAW PREDICION WITH NO ADDED EPS')
        atoms, shifts, shift_err_before, A = self.model_prediction(
            dirs, eps, method='regression', F_func=func, coordinates=coordinates, atol=2e-4, returnvals=True)

        # find the gradient using the function finite differences
        de = 1e-5
        nu_grad = self.cb.get_shift_gradients(A, atoms,
                                              F_func=func, coordinates='cart3D', eps=eps, de=de)

        # find the gradients manually by finite differences
        eps_down = eps.copy()
        eps_down[1] -= de

        atoms, shifts_down, shift_err_before, A = self.model_prediction(
            dirs, eps_down, method='regression', F_func=func, coordinates=coordinates, atol=5e-4, returnvals=True)
        atoms_copy_down = atoms.copy()
        self.cb.apply_shifts(atoms_copy_down, shifts_down)

        eps_up = eps.copy()
        eps_up[1] += de
        atoms, shifts_up, shift_err_before, A = self.model_prediction(
            dirs, eps_up, method='regression', F_func=func, coordinates=coordinates, atol=5e-4, returnvals=True)

        atoms_copy_up = atoms.copy()
        self.cb.apply_shifts(atoms_copy_up, shifts_up)
        # print(shifts_up-shifts_down)

        # print(shifts_up-shifts_down)
        nu_grad_fd = (atoms_copy_up.get_positions() -
                      atoms_copy_down.get_positions())/(2*de)
        print(nu_grad_fd, nu_grad)
        assert np.allclose(nu_grad_fd, nu_grad, 1e-8)

    def F_cart3D_rotated_with_de(self, x, y, z, eps=None, de=0):
        # Deformation gradient F = Rot @ U with a NON-trivial rotation that varies with the strain
        # (so the polar-decomposition rotation R != I and dR/dde != 0). The earlier gradient tests use
        # symmetric F (= U, R = I), under which the rotation terms vanish and a get_shift_gradients that
        # drops R still passes -- this case exercises them.
        eps_arr = eps.copy()
        eps_arr[1] += de
        eps_vec = np.repeat(np.reshape(eps_arr, [1, 6]), len(x), axis=0)
        E = Voigt_6_to_full_3x3_strain(eps_vec)
        ang = 0.2 + 5.0 * eps_arr[1]          # rotation angle depends on the perturbed strain component
        ax = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        Rot = np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * (K @ K)
        F = np.zeros_like(E)
        for i in range(np.shape(E)[0]):
            F[i, :, :] = Rot @ sqrtm((2 * E[i, :, :]) + np.eye(3))
        return F

    def test_regression_model_gradient_F_with_rotation(self):
        """Analytic get_shift_gradients must match the FD of the applied shift even when F carries a
        rotation (R != I). Regression test for the bug where get_shift_gradients applied A^T dchi/dde,
        dropping the F-induced rotation R and dR/dde (exact only at R = I, drifts with strain)."""
        self.cb.initial_regression_fit()
        eps = np.array([0.01, 0, 0.01, 0.01, 0, -0.01])
        dirs = [[1, 1, 1], [-2, 1, 1], np.cross([1, 1, 1], [-2, 1, 1])]
        func = self.F_cart3D_rotated_with_de
        coordinates = 'cart3D'
        de = 1e-5
        # model_prediction compares against eval_shift(eps), which ignores the rotation Rot, so this
        # precondition carries a fixed ~6.6e-4 offset from the rotation itself (the same for every
        # regression fit); atol=1e-3 only guards against gross errors. The rotation correctness is
        # the analytic-vs-FD gradient check below (atol=1e-7).
        atoms, shifts, shift_err_before, A = self.model_prediction(
            dirs, eps, method='regression', F_func=func, coordinates=coordinates, atol=1e-3, returnvals=True)
        nu_grad = self.cb.get_shift_gradients(A, atoms,
                                              F_func=func, coordinates='cart3D', eps=eps, de=de)
        eps_down = eps.copy(); eps_down[1] -= de
        atoms, shifts_down, _, A = self.model_prediction(
            dirs, eps_down, method='regression', F_func=func, coordinates=coordinates, atol=1e-3, returnvals=True)
        atoms_copy_down = atoms.copy(); self.cb.apply_shifts(atoms_copy_down, shifts_down)
        eps_up = eps.copy(); eps_up[1] += de
        atoms, shifts_up, _, A = self.model_prediction(
            dirs, eps_up, method='regression', F_func=func, coordinates=coordinates, atol=1e-3, returnvals=True)
        atoms_copy_up = atoms.copy(); self.cb.apply_shifts(atoms_copy_up, shifts_up)
        nu_grad_fd = (atoms_copy_up.get_positions() - atoms_copy_down.get_positions()) / (2 * de)
        assert np.allclose(nu_grad_fd, nu_grad, atol=1e-7)


if __name__ == '__main__':
    unittest.main()
