#
# Copyright 2014-2015 Lars Pastewka (U. Freiburg)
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

import itertools

import numpy as np

from matscipy.neighbours import first_neighbours, neighbour_list
from . import ffi

###


def _seed(i):
    """Row starts of a neighbour list sorted by its first index i"""
    i = np.asarray(i)
    return first_neighbours(int(i.max()) + 1, i)


def distances_on_graph(i, j):
    """
    Shortest-path distances between all vertices of the graph given by
    a neighbour list i, j (sorted by i).

    Returns
    -------
    dist : array
        nat x nat array of distances, in number of edges.
    """
    return ffi.distances_on_graph(i, j, _seed(i))


def find_sp_rings(i, j, r, d, maxlength=-1):
    """
    Count shortest-path rings of the graph given by a neighbour list
    i, j (sorted by i) with distance vectors r, and graph distances d
    from distances_on_graph.

    Returns
    -------
    ringstat : array
        Number of shortest-path rings of each length.
    """
    return ffi.find_sp_rings(i, j, r, d, _seed(i), maxlength)


def ring_statistics(a, cutoff, maxlength=-1):
    """
    Compute number of shortest path rings in sample.
    See: D.S. Franzblau, Phys. Rev. B 44, 4925 (1991)

    Parameters
    ----------
    a : ase.Atoms
        Atomic configuration.
    cutoff : float
        Cutoff for neighbor counting.
    maxlength : float, optional
        Maximum ring length. Search for rings will stop at this length. This
        is useful to speed up calculations for large systems.

    Returns
    -------
    ringstat : array
        Array with number of shortest path rings.
    """
    i, j, r = neighbour_list('ijD', a, cutoff)
    d = distances_on_graph(i, j)

    if maxlength > 0:
        ringstat = np.zeros(maxlength)
        rs = find_sp_rings(i, j, r, d, maxlength)
        ringstat[:len(rs)] += rs
    else:
        ringstat = find_sp_rings(i, j, r, d, maxlength)

    return find_sp_rings(i, j, r, d, maxlength)
