"""Differentiable placement of hydrogens on heavy-atom positions, from the force field's own geometry.

``HydrogenPlacement`` maps ``(..., N_heavy, 3)`` heavy-atom positions to ``(..., N, 3)`` full-atom
positions. Bond lengths and angles are read from the scoring ``System`` (``HarmonicBondForce`` ``r0``,
or the constraint length where the bond is constrained; ``HarmonicAngleForce`` ``θ0``) by duck typing,
so no template is needed and the X-H bond terms sit at their minimum. Only torch is imported.

Each hydrogen belongs to a class set by the heavy neighbours ``h`` and hydrogens ``n`` of its parent
``P`` (nm / radian throughout):

* ``methine`` (``h >= 3``): opposite the sum of the unit bonds to the heavy neighbours.
* ``planar`` (``h = 2, n = 1``): in the plane of ``P`` and its neighbours ``A``, ``B``, the external
  angle split in the ratio of the two ``θ0(H-P-X)``.
* ``methylene`` (``h = 2, n = 2``): symmetric about the ``A-P-B`` plane, ``H-P-H`` from ``θ0``.
* ``rotor`` (``h = 1``): Z-matrix from ``P``, its neighbour ``A`` and ``B``, the lowest-index heavy
  neighbour of ``A`` other than ``P``, at the staggered dihedral H-P-A-B (180 and ±60 degrees; 0 and
  180 degrees for a planar ``NH2``, recognised by ``θ(H-P-H) + 2 θ(H-P-A)`` within 1 degree of 360)."""

import math
from typing import Any

import numpy as np
import torch
from torch import Tensor

from md_simulations.torch_potentials.native.geometry import angle as _angle
from md_simulations.torch_potentials.native.geometry import norm

METHINE, PLANAR, METHYLENE, ROTOR = range(4)
ROTORS = ("staggered",)
_HYDROGEN_SYMBOLS = ("H", "D")
_PLANAR_TOLERANCE = math.radians(1.0)
_TINY = 1e-12


def _unit(v: Tensor) -> Tensor:
    """``v`` over its norm, zero (with a finite gradient) for the zero vector."""
    return v / norm(v).unsqueeze(-1).clamp_min(_TINY)


def _take(x: Tensor, idx: Tensor) -> Tensor:
    """Rows ``idx`` (any shape; negative entries read row 0) of ``x`` along its atom dim."""
    flat = x.index_select(-2, idx.reshape(-1).clamp_min(0))
    return flat.reshape(*x.shape[:-2], *idx.shape, 3)


def _number(quantity: Any) -> float:
    """The value of an OpenMM ``Quantity`` (already nm, kJ/mol or radian), or a plain number."""
    if hasattr(quantity, "value_in_unit"):
        quantity = quantity.value_in_unit(quantity.unit)
    return float(quantity)


def _items(owner: Any, name: str) -> list[Any]:
    """``owner.name`` as a list, whether it is an OpenMM method or an mdtraj property."""
    value = getattr(owner, name)
    return list(value() if callable(value) else value)


def _is_hydrogen(atom: Any) -> bool:
    """Whether the atom's element is hydrogen (or deuterium)."""
    return atom.element is not None and atom.element.symbol in _HYDROGEN_SYMBOLS


def _column(rows: list[dict[str, Any]], key: str, dtype: type) -> np.ndarray:
    """The ``key`` entries of ``rows`` as one array."""
    return np.array([r[key] for r in rows], dtype=dtype)


def _force_tables(system: Any) -> tuple[dict, dict, dict]:
    """Bond ``r0``, constraint length and angle ``θ0`` of ``system`` by sorted atom tuple."""
    bonds: dict[tuple[int, int], float] = {}
    angles: dict[tuple[int, int, int], float] = {}
    for force in system.getForces():
        name = type(force).__name__
        if name == "HarmonicBondForce":
            for i in range(force.getNumBonds()):
                a, b, r0, _ = force.getBondParameters(i)
                bonds[(min(a, b), max(a, b))] = _number(r0)
        elif name == "HarmonicAngleForce":
            for i in range(force.getNumAngles()):
                a, b, c, theta0, _ = force.getAngleParameters(i)
                angles[(min(a, c), b, max(a, c))] = _number(theta0)
    constraints: dict[tuple[int, int], float] = {}
    for i in range(system.getNumConstraints()):
        a, b, distance = system.getConstraintParameters(i)
        constraints[(min(a, b), max(a, b))] = _number(distance)
    return bonds, constraints, angles


class HydrogenPlacement(torch.nn.Module):
    """Maps heavy-atom positions to full-atom positions, hydrogens at the force field's geometry.

    ``forward`` takes ``(..., N_heavy, 3)`` positions in the order of ``heavy`` (``input_atoms``,
    ascending topology indices) and returns ``(..., N, 3)``; heavy atoms pass through unchanged.
    The buffers are per hydrogen, in ascending topology index: ``hydrogen`` and ``parent`` (topology
    indices), ``frame`` ``(n_H, 2)`` (the parent's neighbour ``A`` and ``B``; ``-1`` where a class
    uses none), ``neighbours`` ``(n_H, K)`` (methine rows: all heavy neighbours, ``-1`` padded),
    ``length`` (the X-H bond), ``angle`` and ``angle2`` (``θ0`` of H-P-A and of H-P-B, or H-P-H for a
    methylene), ``dihedral`` (the Z-matrix dihedral of a rotor, the out-of-plane side ±π/2 of a
    methylene) and ``kind`` (``METHINE``, ``PLANAR``, ``METHYLENE`` or ``ROTOR``).

    Build one with ``HydrogenPlacement.from_system``; the module is smooth and twice differentiable
    except at a collinear frame."""

    def __init__(
        self,
        *,
        n_atoms: int,
        heavy: np.ndarray,
        hydrogen: np.ndarray,
        parent: np.ndarray,
        frame: np.ndarray,
        neighbours: np.ndarray,
        kind: np.ndarray,
        length: np.ndarray,
        angle: np.ndarray,
        angle2: np.ndarray,
        dihedral: np.ndarray,
    ) -> None:
        """Hold the per-hydrogen arrays as buffers; ``from_system`` computes them."""
        super().__init__()
        self.n_atoms = n_atoms
        long, flt = {"dtype": torch.long}, {"dtype": torch.float64}
        for name, value, dtype in (
            ("heavy", heavy, long),
            ("hydrogen", hydrogen, long),
            ("parent", parent, long),
            ("frame", frame, long),
            ("neighbours", neighbours, long),
            ("kind", kind, long),
            ("length", length, flt),
            ("angle", angle, flt),
            ("angle2", angle2, flt),
            ("dihedral", dihedral, flt),
        ):
            self.register_buffer(name, torch.as_tensor(value, **dtype))
        local = np.full(n_atoms, -1, dtype=np.int64)
        local[heavy] = np.arange(len(heavy))
        order = np.argsort(kind, kind="stable")  # hydrogens grouped by class
        slot = np.empty(n_atoms, dtype=np.int64)
        slot[heavy] = np.arange(len(heavy))
        slot[hydrogen[order]] = len(heavy) + np.arange(len(order))
        for name, value in (
            ("_parent", local[parent]),
            ("_frame", np.where(frame >= 0, local[np.maximum(frame, 0)], -1)),
            ("_neighbours", np.where(neighbours >= 0, local[np.maximum(neighbours, 0)], -1)),
            ("_slot", slot),
        ):
            self.register_buffer(name, torch.as_tensor(value, dtype=torch.long), persistent=False)
        for k in range(4):
            rows = torch.as_tensor(order[kind[order] == k], dtype=torch.long)
            self.register_buffer(f"_rows{k}", rows, persistent=False)

    @property
    def input_atoms(self) -> Tensor:
        """Topology indices of the heavy atoms, ascending: the order of ``forward``'s input."""
        return self.heavy

    @classmethod
    def from_system(
        cls, system: Any, topology: Any, *, rotors: str = "staggered"
    ) -> "HydrogenPlacement":
        """Read the geometry of every hydrogen of ``topology`` from ``system``.

        :param system: OpenMM ``System`` of the full topology (read by duck typing; its bond terms,
            or its constraints, give the X-H lengths and its angle terms the angles).
        :param topology: OpenMM or mdtraj ``Topology`` with the hydrogens; its bonds give the graph.
        :param rotors: How rotatable groups are oriented; only ``"staggered"`` exists.
        :raises ValueError: for another ``rotors``, a hydrogen without a heavy frame (water), an
            unsupported bonding pattern, or a bond or angle the system has no entry for."""
        if rotors not in ROTORS:
            raise ValueError(f"rotors must be one of {ROTORS}, got {rotors!r}")
        atoms = _items(topology, "atoms")
        n = len(atoms)
        if system.getNumParticles() != n:
            raise ValueError(f"system has {system.getNumParticles()} particles, topology {n} atoms")
        is_h = np.array([_is_hydrogen(a) for a in atoms])
        neigh: list[list[int]] = [[] for _ in range(n)]
        for a, b in _items(topology, "bonds"):
            neigh[a.index].append(b.index)
            neigh[b.index].append(a.index)
        heavy_nb = [sorted(j for j in nb if not is_h[j]) for nb in neigh]
        builder = _Builder(atoms, neigh, heavy_nb, *_force_tables(system))
        for p in range(n):
            hs = sorted(j for j in neigh[p] if is_h[j])
            if hs and not is_h[p]:
                builder.add_parent(p, hs)
        for i in np.flatnonzero(is_h):  # every hydrogen needs exactly one heavy parent
            if len(neigh[i]) != 1 or is_h[neigh[i][0]]:
                raise ValueError(f"hydrogen {builder.label(i)} is not bonded to one heavy atom")
        return builder.build(n, np.flatnonzero(~is_h))

    def forward(self, x_heavy: Tensor) -> Tensor:
        """Full-atom positions ``(..., N, 3)`` from heavy-atom positions ``(..., N_heavy, 3)``."""
        parts = [x_heavy]
        placers = (self._methine, self._planar, self._methylene, self._rotor)
        for k, place in enumerate(placers):
            rows = getattr(self, f"_rows{k}")
            if rows.numel():
                values = (v[rows].to(x_heavy.dtype) for v in self._geometry())
                parts.append(place(x_heavy, rows, _take(x_heavy, self._parent[rows]), *values))
        return torch.cat(parts, -2).index_select(-2, self._slot)

    def _geometry(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Per-hydrogen ``length``, ``angle``, ``angle2`` and ``dihedral``."""
        return self.length, self.angle, self.angle2, self.dihedral

    def _methine(self, x, rows, p, r, _a, _a2, _d) -> Tensor:
        """``P + r`` opposite the mean direction of the bonds to the heavy neighbours."""
        idx = self._neighbours[rows]
        valid = (idx >= 0).to(x.dtype).unsqueeze(-1)
        neighbours = _take(x, idx) * valid + p.unsqueeze(-2) * (1 - valid)
        bonds = _unit(neighbours - p.unsqueeze(-2))  # padded rows sit on P: zero vector
        return p - r.unsqueeze(-1) * _unit(bonds.sum(-2))

    def _planar(self, x, rows, p, r, a, a2, _d) -> Tensor:
        """In the plane of ``P``, ``A``, ``B``, the external angle split as ``θ(H-P-A) : θ(H-P-B)``."""
        u_a, u_b = (_unit(_take(x, self._frame[rows, j]) - p) for j in range(2))
        phi = _angle(u_a, u_b)
        alpha = (2 * math.pi - phi) * a / (a + a2)
        e2 = _unit(u_b - (u_b * u_a).sum(-1, keepdim=True) * u_a)
        direction = torch.cos(alpha).unsqueeze(-1) * u_a - torch.sin(alpha).unsqueeze(-1) * e2
        return p + r.unsqueeze(-1) * direction

    def _methylene(self, x, rows, p, r, _a, a2, d) -> Tensor:
        """Symmetric about the ``A-P-B`` plane, ``H-P-H`` = ``a2``, on the side given by ``sin(d)``."""
        u_a, u_b = (_unit(_take(x, self._frame[rows, j]) - p) for j in range(2))
        bisector = -_unit(u_a + u_b)
        normal = _unit(torch.cross(u_a, u_b, dim=-1))
        half = a2 / 2
        direction = torch.cos(half).unsqueeze(-1) * bisector
        direction = direction + (torch.sin(half) * torch.sin(d)).unsqueeze(-1) * normal
        return p + r.unsqueeze(-1) * direction

    def _rotor(self, x, rows, p, r, a, _a2, d) -> Tensor:
        """Z-matrix: bond ``r`` from ``P``, angle ``a`` to ``A``, dihedral ``d`` to ``B``."""
        pos_a, pos_b = (_take(x, self._frame[rows, j]) for j in range(2))
        along = _unit(p - pos_a)
        n = _unit(torch.cross(pos_a - pos_b, along, dim=-1))
        m = torch.cross(n, along, dim=-1)
        sin_a = torch.sin(a)
        local = (
            -torch.cos(a).unsqueeze(-1) * along
            + (sin_a * torch.cos(d)).unsqueeze(-1) * m
            + (sin_a * torch.sin(d)).unsqueeze(-1) * n
        )
        return p + r.unsqueeze(-1) * local


class _Builder:
    """Collects the per-hydrogen rows of ``HydrogenPlacement.from_system``."""

    def __init__(self, atoms, neigh, heavy_nb, bonds, constraints, angles) -> None:
        """Keep the topology graph and the force tables; rows are added by ``add_parent``."""
        self.atoms, self.neigh, self.heavy_nb = atoms, neigh, heavy_nb
        self.bonds, self.constraints, self.angles = bonds, constraints, angles
        self.rows: dict[int, dict[str, Any]] = {}

    def label(self, i: int) -> str:
        """``index (name)`` of atom ``i`` for messages."""
        return f"{i} ({self.atoms[i].name})"

    def length(self, p: int, h: int) -> float:
        """The X-H length: the bond ``r0``, else the constraint, else an error."""
        key = (min(p, h), max(p, h))
        if key in self.bonds:
            return self.bonds[key]
        if key in self.constraints:
            return self.constraints[key]
        raise ValueError(f"no bond or constraint for {self.label(p)}-{self.label(h)} in the system")

    def theta(self, a: int, centre: int, b: int) -> float:
        """``θ0`` of the angle ``a-centre-b`` from the system, else an error."""
        key = (min(a, b), centre, max(a, b))
        if key not in self.angles:
            raise ValueError(
                f"no HarmonicAngleForce entry for {self.label(a)}-{self.label(centre)}-{self.label(b)}"
            )
        return self.angles[key]

    def add_parent(self, p: int, hs: list[int]) -> None:
        """Classify the hydrogens ``hs`` of parent ``p`` and record their rows."""
        h, n = len(self.heavy_nb[p]), len(hs)
        nb = self.heavy_nb[p]
        if h == 0:
            raise ValueError(
                f"hydrogen {self.label(hs[0])} has no heavy frame: parent {self.label(p)} has no heavy "
                "neighbour (a water or a bare ion; the orientation is not defined)"
            )
        if h >= 3 and n > 1 or h == 2 and n > 2 or h == 1 and n > 3:
            raise ValueError(f"parent {self.label(p)} has {h} heavy neighbours and {n} hydrogens")
        for rank, i in enumerate(hs):
            row = {"parent": p, "frame": (-1, -1), "neighbours": nb, "length": self.length(p, i)}
            row |= {"angle": 0.0, "angle2": 0.0, "dihedral": 0.0}
            if h >= 3:
                row["kind"] = METHINE
            elif h == 2 and n == 1:
                a, b = nb
                row |= {
                    "kind": PLANAR,
                    "frame": (a, b),
                    "angle": self.theta(i, p, a),
                    "angle2": self.theta(i, p, b),
                }
            elif h == 2:
                a, b = nb
                other = hs[1 - rank]
                row |= {
                    "kind": METHYLENE,
                    "frame": (a, b),
                    "angle": self.theta(i, p, a),
                    "angle2": self.theta(i, p, other),
                    "dihedral": math.pi / 2 if rank == 0 else -math.pi / 2,
                }
            else:
                row |= self._rotor_row(p, i, hs, rank)
            self.rows[i] = row

    def _rotor_row(self, p: int, i: int, hs: list[int], rank: int) -> dict[str, Any]:
        """Row of a hydrogen on a parent with one heavy neighbour: Z-matrix and staggered dihedral."""
        (a,) = self.heavy_nb[p]
        beyond = [x for x in self.heavy_nb[a] if x != p]
        if not beyond:
            raise ValueError(
                f"hydrogen {self.label(i)}: parent {self.label(p)} and its neighbour {self.label(a)} "
                "have no further heavy atom to fix the dihedral"
            )
        theta = self.theta(i, p, a)
        third = math.pi / 3
        n = len(hs)
        if n == 2:
            other = hs[1 - rank]
            planar = abs(self.theta(i, p, other) + 2 * theta - 2 * math.pi) < _PLANAR_TOLERANCE
            dihedral = (0.0, math.pi)[rank] if planar else (third, -third)[rank]
        else:
            dihedral = {1: (math.pi,), 3: (math.pi, third, -third)}[n][rank]
        return {"kind": ROTOR, "frame": (a, min(beyond)), "angle": theta, "dihedral": dihedral}

    def build(self, n_atoms: int, heavy: np.ndarray) -> HydrogenPlacement:
        """The ``HydrogenPlacement`` of the recorded rows, hydrogens in ascending index."""
        order = sorted(self.rows)
        rows = [self.rows[i] for i in order]
        width = max([3] + [len(r["neighbours"]) for r in rows if r["kind"] == METHINE])
        neighbours = np.full((len(order), width), -1, dtype=np.int64)
        for k, r in enumerate(rows):
            if r["kind"] == METHINE:
                neighbours[k, : len(r["neighbours"])] = r["neighbours"]
        return HydrogenPlacement(
            n_atoms=n_atoms,
            heavy=heavy,
            hydrogen=np.array(order, dtype=np.int64),
            parent=_column(rows, "parent", np.int64),
            frame=np.array([r["frame"] for r in rows], dtype=np.int64).reshape(len(order), 2),
            neighbours=neighbours,
            kind=_column(rows, "kind", np.int64),
            length=_column(rows, "length", np.float64),
            angle=_column(rows, "angle", np.float64),
            angle2=_column(rows, "angle2", np.float64),
            dihedral=_column(rows, "dihedral", np.float64),
        )
