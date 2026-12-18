import contextlib
import itertools
import os
import sys
import tempfile
import types
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import openmm.app as app
import openmm.unit as unit
from openmm.unit import kilojoules_per_mole

from md_simulations.config import AwsemConfig
from md_simulations.engines.base import BuiltSystem, OpenMMEngine

# Residue names, with the force fields' protonation and disulfide variants, to one-letter codes.
_ONE_LETTER = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
    "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
    "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "HID": "H", "HIE": "H", "HIP": "H", "HSD": "H", "HSE": "H", "HSP": "H",
    "CYX": "C", "CYM": "C", "ASH": "D", "GLH": "E", "LYN": "K",
}  # fmt: skip
_CHAIN_IDS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"


@contextlib.contextmanager
def _working_directory(path: str) -> Iterator[None]:
    """Run the block with *path* as the working directory (``contextlib.chdir`` needs Python 3.11).

    The working directory is process-wide, so keep the block to openawsem calls that read cwd-relative
    files and pass absolute paths into it."""
    previous = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def _patch_openawsem_imports() -> None:
    """Make ``import openawsem`` work against the installed Biopython and Python.

    openawsem 1.1.1 imports ``three_to_one`` and ``one_to_three`` from ``Bio.PDB.Polypeptide``,
    which Biopython removed, and ``imp``, which Python 3.12 removed (it is imported and never
    used). The two functions are defined from ``three_to_index`` and ``one_to_index`` as they
    were (upper-case code in, the other code out, ``KeyError`` for an unknown one), and a missing
    ``imp`` becomes an empty module. Names that exist are left alone; the call is idempotent."""
    import Bio.PDB.Polypeptide as polypeptide

    if not hasattr(polypeptide, "three_to_one"):
        polypeptide.three_to_one = lambda code: polypeptide.index_to_one(  # type: ignore[attr-defined]
            polypeptide.three_to_index(code)
        )
    if not hasattr(polypeptide, "one_to_three"):
        polypeptide.one_to_three = lambda code: polypeptide.index_to_three(  # type: ignore[attr-defined]
            polypeptide.one_to_index(code)
        )
    try:
        import imp  # noqa: F401  # ty: ignore
    except ModuleNotFoundError:
        sys.modules["imp"] = types.ModuleType("imp")


class AwsemEngine(OpenMMEngine):
    """OpenAWSEM coarse-grained MD on a 3-bead (Cα, Cβ, O) CG PDB, in implicit solvent.

    Requires the ``awsem`` optional dependency (``openawsem``)."""

    config: AwsemConfig

    def _prepare_cg_pdb(self, input_pdb: str) -> str:
        """Convert an all-atom PDB to the 3-bead CG PDB required by AWSEM."""
        _patch_openawsem_imports()
        from openawsem.openAWSEM import prepare_pdb

        cfg = self.config
        self.logger.info(f"Preparing all-atom PDB for AWSEM: {input_pdb}  (chains: {cfg.chains})")
        cg_pdb, cleaned_pdb = prepare_pdb(
            input_pdb,
            chains_to_simulate=list(cfg.chains),
            use_cis_proline=cfg.cis_proline,
            keepIds=True,
            removeHeterogens=True,
        )
        self.logger.info(f"Cleaned all-atom PDB written: {cleaned_pdb}")
        self.logger.info(f"3-bead CG PDB ready:          {cg_pdb}")
        return cg_pdb

    def _build_memories(self, nres: int) -> list[tuple]:
        """Assemble the memories list consumed by ``associative_memory_term``.

        Each entry is ``(pdb_file, chain, target_start, fragment_start, length, weight)``; missing
        options default to chain A, weight 0.5, start 1, full length."""
        cfg = self.config
        n = len(cfg.memory_pdbs)

        def _pad(lst: list, default) -> list:
            return (lst + [default] * n)[:n]

        chains = _pad(cfg.memory_chains, "A")
        weights = _pad(cfg.memory_weights, 0.5)
        t_starts = _pad(cfg.memory_target_starts, 1)
        f_starts = _pad(cfg.memory_fragment_starts, 1)
        lengths = _pad(cfg.memory_lengths, nres)

        memories = []
        for pdb, chain, weight, t_start, f_start, length in zip(
            cfg.memory_pdbs, chains, weights, t_starts, f_starts, lengths
        ):
            pdb = os.path.abspath(self.config.resolve(self.data_root, pdb))
            if not os.path.isfile(pdb):
                raise FileNotFoundError(
                    f"Memory PDB not found: '{pdb}'. Pass a valid path with memory_pdbs."
                )
            memories.append((pdb, chain, t_start, f_start, length, weight))
            self.logger.info(
                f"  Memory: {pdb}  chain={chain}  "
                f"target={t_start}  fragment={f_start}  length={length}  weight={weight}"
            )
        return memories

    def _parameters_path(self) -> str:
        """The absolute parameters directory: ``parameters_dir`` (as given, never resolved against the
        data root) or openawsem's own ``parameters/``, whose ``config.ini`` names none."""
        if self.config.parameters_dir is not None:
            self.logger.info(f"Parameters dir: {self.config.parameters_dir}")
            return os.path.abspath(self.config.parameters_dir)
        import openawsem as _openawsem

        return str(Path(_openawsem.__file__).parent / "parameters")

    def _forces(self, oa, param_path: str) -> list:
        """The AWSEM force terms the config enables, for the openawsem system ``oa``."""
        import openawsem.functionTerms as terms

        cfg = self.config
        force_list = [
            terms.basicTerms.con_term(oa),
            terms.basicTerms.chain_term(oa),
            terms.basicTerms.chi_term(oa),
            terms.basicTerms.excl_term(oa),
        ]

        if cfg.use_rama:
            self.logger.info("Adding Ramachandran backbone term...")
            force_list += [
                terms.basicTerms.rama_term(oa),
                terms.basicTerms.rama_proline_term(oa),
            ]

        if cfg.use_contact:
            self.logger.info(f"Adding contact term (k_contact={cfg.k_contact} kJ/mol)...")
            force_list.append(
                terms.contactTerms.contact_term(
                    oa, k_contact=cfg.k_contact, parametersLocation=param_path
                )
            )

        if cfg.use_burial and not cfg.use_contact:
            self.logger.info("Adding standalone burial free-energy term...")
            force_list.append(terms.contactTerms.burial_term(oa, parametersLocation=param_path))

        if cfg.use_beta:
            self.logger.info(f"Adding beta-sheet H-bond terms 1/2/3 (k={cfg.k_beta} kJ/mol)...")
            k_beta_qty = cfg.k_beta * kilojoules_per_mole
            # openawsem opens the beta tables ("anti_HB", ...) relative to the working directory.
            with _working_directory(param_path):
                force_list += [
                    terms.hydrogenBondTerms.beta_term_1(oa, k=k_beta_qty),
                    terms.hydrogenBondTerms.beta_term_2(oa, k=k_beta_qty),
                    terms.hydrogenBondTerms.beta_term_3(oa, k=k_beta_qty),
                ]

        if cfg.use_helical:
            self.logger.info("Adding helical H-bond term...")
            force_list.append(terms.hydrogenBondTerms.helical_term(oa))

        if cfg.use_electrostatics:
            self.logger.info("Adding Debye-Hückel electrostatics...")
            force_list.append(terms.debyeHuckelTerms.debye_huckel_term(oa))

        if cfg.use_associative_memory:
            if not cfg.memory_pdbs:
                raise ValueError(
                    "use_associative_memory requires at least one entry in memory_pdbs."
                )
            self.logger.info(
                f"Adding associative memory term (k_am={cfg.k_am} kJ/mol, "
                f"seq_sep=[{cfg.am_min_seq_sep},{cfg.am_max_seq_sep}], "
                f"well_width={cfg.am_well_width} nm)..."
            )
            memories = self._build_memories(nres=oa.nres)
            # openawsem 1.1.1's templateTerms uses PDBParser and product without importing them.
            from Bio.PDB import PDBParser

            vars(terms.templateTerms).setdefault("PDBParser", PDBParser)
            vars(terms.templateTerms).setdefault("product", itertools.product)
            force_list.append(
                terms.templateTerms.associative_memory_term(
                    oa,
                    memories=memories,
                    k_am=cfg.k_am,
                    min_seq_sep=cfg.am_min_seq_sep,
                    max_seq_sep=cfg.am_max_seq_sep,
                    am_well_width=cfg.am_well_width,
                )
            )
        return force_list

    def _register_forces(self, oa, param_path: str) -> None:
        """Add the configured force terms to ``oa.system``."""
        force_list = self._forces(oa, param_path)
        self.logger.info(f"Registering {len(force_list)} force term(s) with the system...")
        for f in force_list:
            oa.system.addForce(f)

    def build_system(self) -> BuiltSystem:
        _patch_openawsem_imports()
        from openawsem import OpenMMAWSEMSystem

        cfg = self.config
        input_pdb = str(cfg.resolve(self.data_root, cfg.input_pdb))
        if cfg.prepare:
            input_pdb = self._prepare_cg_pdb(input_pdb)

        param_path = self._parameters_path()

        self.logger.info(f"Loading CG PDB: {input_pdb}  (chains: {cfg.chains})")
        oa = OpenMMAWSEMSystem(input_pdb, chains=cfg.chains, k_awsem=cfg.k_awsem)
        self._register_forces(oa, param_path)

        self.logger.info(
            f"System ready: {oa.system.getNumParticles()} CG beads, {oa.nres} residues"
        )
        return BuiltSystem(oa.pdb.topology, oa.system, oa.pdb.positions)

    def scoring_system(
        self, topology: app.Topology, positions: object | None = None
    ) -> tuple[BuiltSystem, np.ndarray | None]:
        """Map the all-atom *topology* to AWSEM beads and build the configured system on them.

        Each protein residue (one with ``CA`` and ``O``) gives the real beads ``CA``, ``O`` and,
        unless it is glycine, ``CB``, taken from the all-atom positions, and the virtual-site beads
        ``N`` and ``H`` (not on a chain's first residue, ``H`` not on proline) and ``C`` (not on a
        chain's last), which the system places from ``CA`` and ``O`` of neighbouring residues as
        ``prepare_pdb`` does. Other residues (water, ions) are left out, as ``removeHeterogens``
        does. ``prepare``, ``chains`` and ``input_pdb`` do not apply: the caller's topology
        replaces the input and all its protein chains are scored. Relative ``memory_pdbs`` resolve
        against the data root and raise without one; ``parameters_dir`` is used as given.

        :param positions: ``(n_atoms, 3)`` all-atom positions in nm; required.
        :return: The built system, with the CG topology and positions, and ``source``: the
            all-atom index of each bead, ``-1`` for the virtual-site beads.
        :raises ValueError: Without positions, for a protein residue lacking ``CA`` or ``O`` data
            or of an unknown name, or when the topology has no protein residue."""
        if positions is None:
            raise ValueError("awsem scoring needs positions: the beads are taken from them")
        _patch_openawsem_imports()
        from openawsem import OpenMMAWSEMSystem

        xyz = np.asarray(
            positions.value_in_unit(unit.nanometer)  # type: ignore[attr-defined]
            if hasattr(positions, "value_in_unit")
            else positions,
            dtype=float,
        )
        if xyz.shape != (topology.getNumAtoms(), 3):
            raise ValueError(
                f"positions have shape {xyz.shape}, want ({topology.getNumAtoms()}, 3)"
            )
        cg_topology, cg_xyz, source, sequence = _beads(topology, xyz)

        param_path = self._parameters_path()
        with tempfile.TemporaryDirectory() as tmp:
            pdb = Path(tmp) / "beads.pdb"
            with open(pdb, "w") as handle:
                app.PDBFile.writeFile(cg_topology, cg_xyz * unit.nanometer, handle)
            oa = OpenMMAWSEMSystem(
                str(pdb),
                chains=self.config.chains,
                k_awsem=self.config.k_awsem,
                seqFromPdb=sequence,
            )
        self._register_forces(oa, param_path)
        _place_virtual_sites(oa.system, cg_xyz)
        return BuiltSystem(oa.pdb.topology, oa.system, cg_xyz * unit.nanometer), source


def _beads(
    topology: app.Topology, xyz: np.ndarray
) -> tuple[app.Topology, np.ndarray, np.ndarray, str]:
    """The AWSEM CG topology of an all-atom one, with bead positions, source atoms and sequence.

    :return: The bead topology (``NGP``/``IGL``/``IPR`` residues, atoms in the order of the
        ``awsem.xml`` templates), ``(n_beads, 3)`` positions (zero for virtual-site beads), the
        all-atom index of each bead (``-1`` for a virtual-site bead) and the one-letter sequence."""
    boron = app.element.boron
    elements = {"N": app.element.nitrogen, "H": app.element.hydrogen, "CA": app.element.carbon}
    elements.update({"C": app.element.carbon, "O": app.element.oxygen, "CB": boron})

    out = app.Topology()
    positions: list[np.ndarray] = []
    source: list[int] = []
    sequence: list[str] = []
    for chain in topology.chains():
        residues = [r for r in chain.residues() if {"CA", "O"} <= {a.name for a in r.atoms()}]
        if not residues:
            continue
        if out.getNumChains() >= len(_CHAIN_IDS):
            raise ValueError(f"awsem scoring supports at most {len(_CHAIN_IDS)} chains")
        out_chain = out.addChain(_CHAIN_IDS[out.getNumChains()])
        for k, residue in enumerate(residues):
            if residue.name not in _ONE_LETTER:
                raise ValueError(
                    f"residue {residue.name} {residue.id} has CA and O but no AWSEM bead type"
                )
            one = _ONE_LETTER[residue.name]
            sequence.append(one)
            atoms = {a.name: a.index for a in residue.atoms()}
            first, last = k == 0, k == len(residues) - 1
            kind = {"G": "IGL", "P": "IPR"}.get(one, "NGP")
            beads = [
                ("N", -1) if not first else None,
                ("H", -1) if not first and one != "P" else None,
                ("CA", atoms["CA"]),
                ("C", -1) if not last else None,
                ("O", atoms["O"]),
                ("CB", atoms.get("CB")) if one != "G" else None,
            ]
            out_residue = out.addResidue(kind, out_chain, id=str(len(sequence)))
            for bead in filter(None, beads):
                name, index = bead
                if index is None:
                    raise ValueError(f"residue {residue.name} {residue.id} has no CB atom")
                out.addAtom(name, elements[name], out_residue)
                source.append(index)
                positions.append(xyz[index] if index >= 0 else np.zeros(3))
    if not sequence:
        raise ValueError("the topology has no protein residue (one with CA and O atoms)")
    return out, np.asarray(positions), np.asarray(source, dtype=np.int64), "".join(sequence)


def _place_virtual_sites(system, xyz: np.ndarray) -> None:
    """Write each virtual site's position into ``xyz`` from its parents' (average sites only)."""
    for i in range(system.getNumParticles()):
        if system.isVirtualSite(i):
            site = system.getVirtualSite(i)
            xyz[i] = sum(
                site.getWeight(k) * xyz[site.getParticle(k)] for k in range(site.getNumParticles())
            )
