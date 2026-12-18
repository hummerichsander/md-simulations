"""AWSEM scoring: the all-atom to bead map, virtual sites placed in torch, and the openawsem import shim."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("openmm", reason="requires the 'simulate' extra")
import openmm  # noqa: E402
import openmm.app as app  # noqa: E402
import openmm.unit as unit  # noqa: E402
import torch  # noqa: E402

from md_simulations.config.base import AwsemConfig  # noqa: E402
from md_simulations.engines.awsem import _patch_openawsem_imports  # noqa: E402
from md_simulations.torch_potentials.build import (  # noqa: E402
    _compile_spec,
    _scoring_system,
    build_spec,
)
from md_simulations.torch_potentials.native import (  # noqa: E402
    UnsupportedForceError,
    collate,
    energy,
    system_spec,
)
from md_simulations.torch_potentials.native.virtual_sites import (  # noqa: E402
    collate_virtual_sites,
    place_virtual_sites,
    virtual_site_data,
)

from .parity import (  # noqa: E402
    ENERGY_TOL,
    FORCE_TOL,
    assert_batch_invariance,
    assert_double_backward,
    assert_parity,
    native_energy_forces,
    subsystem,
)


def _config(**fields) -> AwsemConfig:
    """An AWSEM config that reads no input file; the helical term is on to cover its force too."""
    return AwsemConfig(
        **{
            **dict(system="villin", output_subdir="villin", input_pdb="a.pdb", use_helical=True),
            **fields,
        }
    )


@pytest.fixture(scope="module")
def villin(fixture_systems):
    """The hydrogenated villin fixture: its topology and four conformers (nm)."""
    pytest.importorskip("Bio", reason="requires the 'awsem' extra")
    _patch_openawsem_imports()
    pytest.importorskip("openawsem", reason="requires the 'awsem' extra")
    fixture = fixture_systems["villin-amber14-vac"]
    return fixture.topology, fixture.conformers


@pytest.fixture(scope="module")
def scored(villin):
    """``(built, source, topology, spec)`` of the villin conformer 0 under the default AWSEM config."""
    topology, conformers = villin
    built, source, topology = _scoring_system(_config(), topology, conformers[0], None, True)
    return built, source, topology, _compile_spec(built, source, topology)


def _openmm_energy_forces(system: openmm.System, bead_pos: np.ndarray):
    """Energy and forces of ``system`` on Reference at ``bead_pos`` (virtual-site rows are recomputed)."""
    context = openmm.Context(
        system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference")
    )
    context.setPositions(bead_pos)
    context.computeVirtualSites()
    state = context.getState(getEnergy=True, getForces=True)
    return (
        state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
        np.array(
            state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
        ),
    )


def _bead_positions(source: np.ndarray, conformer: np.ndarray) -> np.ndarray:
    """Positions of every bead from an all-atom conformer; virtual-site rows are placeholders."""
    return np.array(conformer)[np.where(source >= 0, source, 0)]


def _force_alone(system: openmm.System, index: int) -> openmm.System:
    """A copy of ``system`` holding only its force number ``index`` (virtual sites kept)."""
    out = subsystem(system, None)
    for i in reversed(range(out.getNumForces())):
        if i != index:
            out.removeForce(i)
    return out


def _assert_every_force_matches(built, source, conformers) -> list[str]:
    """Parity of each force of ``built.system`` on its own, on every conformer; returns the class names."""
    system = built.system
    names = [type(f).__name__ for f in system.getForces()]
    failures = []
    for index, name in enumerate(names):
        alone = _force_alone(system, index)
        for k, conformer in enumerate(conformers):
            try:
                assert_parity(alone, _bead_positions(source, conformer))
            except AssertionError as error:
                failures.append(f"force {index} ({name}), conformer {k}: {str(error)[:300]}")
    assert not failures, "\n".join(failures)
    return names


def test_every_force_matches_openmm_on_every_conformer(villin, scored) -> None:
    """Each force of the bead system (rama, contact, burial, beta, helical, electrostatics) equals Reference."""
    _, conformers = villin
    built, source, _, _ = scored
    names = _assert_every_force_matches(built, source, conformers)
    assert {
        "CustomGBForce",
        "CustomHbondForce",
        "CustomCompoundBondForce",
        "CustomBondForce",
    } <= set(names)
    assert names.count("CustomHbondForce") == 3  # beta terms 1, 2 and 3


def test_spec_from_build_spec_equals_the_compiled_system(villin, scored) -> None:
    """The ``build_spec`` spec on all-atom input equals ``system_spec`` of the bead system on bead positions."""
    _, conformers = villin
    built, source, _, spec = scored
    reference = system_spec(built.system)
    assert reference.source is None and spec.source is not None
    real = source >= 0
    for conformer in conformers:
        e_input, f_input = native_energy_forces(spec, np.array(conformer))
        e_bead, f_bead = native_energy_forces(reference, _bead_positions(source, conformer))
        torch.testing.assert_close(
            torch.tensor(e_input), torch.tensor(e_bead), **ENERGY_TOL, check_dtype=False
        )
        expected = np.zeros_like(f_input)
        expected[source[real]] = f_bead[real]
        torch.testing.assert_close(torch.tensor(f_input), torch.tensor(expected), **FORCE_TOL)


def test_beads_come_from_the_all_atom_topology(villin, scored) -> None:
    """``source`` names a CA, CB or O atom of the same residue for every real bead, ``-1`` for N, H, C."""
    topology, _ = villin
    built, source, _, spec = scored
    atoms = list(topology.atoms())
    beads = list(built.topology.atoms())
    assert spec.n_input == topology.getNumAtoms() and spec.n_particles == len(beads)
    assert torch.equal(spec.source, torch.as_tensor(source))
    for bead, index in zip(beads, source):
        if bead.name in ("N", "H", "C"):
            assert index == -1
        else:
            assert atoms[index].name == bead.name
    protein = [r for r in topology.residues() if r.name != "HOH"]
    assert built.topology.getNumResidues() == len(protein) == 35
    for residue, bead_residue in zip(protein, built.topology.residues()):
        real = {
            bead.name: source[bead.index]
            for bead in bead_residue.atoms()
            if bead.name in ("CA", "CB", "O")
        }
        assert {atoms[i].residue.index for i in real.values()} == {residue.index}


def test_virtual_sites_are_the_n_c_h_beads(scored) -> None:
    """The system's virtual sites are exactly the ``source == -1`` beads, three-particle averages."""
    built, source, _, spec = scored
    system = built.system
    virtual = [i for i in range(system.getNumParticles()) if system.isVirtualSite(i)]
    assert (
        virtual
        == [i for i, s in enumerate(source) if s == -1]
        == spec.virtual_sites["index"].tolist()
    )
    assert {type(system.getVirtualSite(i)).__name__ for i in virtual} == {
        "ThreeParticleAverageSite"
    }
    assert spec.virtual_sites["weights"].shape == (len(virtual), 3)


def test_chain_termini_and_glycine_and_proline(villin, scored) -> None:
    """The first residue has no N/H bead, the last no C, glycine no CB and proline no H."""
    topology, _ = villin
    built, *_ = scored
    residues = list(built.topology.residues())
    names = [[a.name for a in r.atoms()] for r in residues]
    assert "N" not in names[0] and "H" not in names[0] and "C" in names[0]
    assert "C" not in names[-1] and "N" in names[-1] and "H" in names[-1]
    kinds = {r.name for r in residues}
    assert kinds == {"NGP", "IGL", "IPR"}
    for r, n in zip(residues, names):
        if r.name == "IGL":
            assert "CB" not in n  # glycine has no beta bead
        if r.name == "IPR":
            assert "H" not in n and "CB" in n  # proline has no amide hydrogen
    glycines = [r for r in topology.residues() if r.name == "GLY"]
    assert glycines and sum(r.name == "IGL" for r in residues) == len(glycines)


def test_scoring_matches_openmm_energy_and_forces(villin, scored) -> None:
    """Native energy and forces of every conformer equal Reference on the bead system, by input atom."""
    _, conformers = villin
    built, source, _, spec = scored
    real = source >= 0
    for conformer in conformers:
        bead_pos = np.array(conformer)[np.where(real, source, 0)]
        e_omm, f_omm = _openmm_energy_forces(built.system, bead_pos)
        e, f = native_energy_forces(spec, np.array(conformer))
        torch.testing.assert_close(
            torch.tensor(e), torch.tensor(e_omm), **ENERGY_TOL, check_dtype=False
        )
        # OpenMM spreads a virtual site's force onto its parents; atoms that are no bead feel none.
        expected = np.zeros_like(f)
        expected[source[real]] = f_omm[real]
        torch.testing.assert_close(torch.tensor(f), torch.tensor(expected), **FORCE_TOL)


def test_scoring_is_twice_differentiable(villin, scored) -> None:
    """The force through the virtual sites has a second derivative that matches a central difference."""
    _, conformers = villin
    assert_double_backward(scored[3], conformers[0])


def test_batch_with_a_system_without_virtual_sites(scored) -> None:
    """A spec without virtual sites collates beside one with them, each energy equal to its own."""
    _, _, _, spec = scored
    system = openmm.System()
    for _ in range(3):
        system.addParticle(1.0)
    bond = openmm.HarmonicBondForce()
    bond.addBond(0, 1, 0.2, 500.0)
    system.addForce(bond)
    plain = system_spec(system)
    assert plain.virtual_sites is None
    rng = np.random.default_rng(0)
    x_awsem = rng.normal(scale=0.5, size=(spec.n_input, 3))
    x_plain = rng.normal(scale=0.5, size=(3, 3))
    batch = collate([plain, spec, plain])
    e = energy(torch.tensor(np.concatenate([x_plain, x_awsem, x_plain])), batch)
    assert e[0] == pytest.approx(native_energy_forces(plain, x_plain)[0], abs=1e-9)
    assert e[1] == pytest.approx(native_energy_forces(spec, x_awsem)[0], rel=1e-9)
    assert e[0] == e[2]


def test_virtual_site_placement_is_linear_in_the_parents() -> None:
    """Two- and three-particle average sites, collated with an offset, equal the weighted parent sum."""
    system = openmm.System()
    for mass in (1.0, 1.0, 1.0, 0.0, 0.0):
        system.addParticle(mass)
    system.setVirtualSite(3, openmm.TwoParticleAverageSite(0, 1, 0.25, 0.75))
    system.setVirtualSite(4, openmm.ThreeParticleAverageSite(0, 1, 2, 0.2, 0.3, 0.5))
    data = virtual_site_data(system)
    assert data["index"].tolist() == [3, 4] and data["weights"][0, 2] == 0.0
    merged = collate_virtual_sites([None, data, data], [0, 3, 8, 13])
    assert merged["index"].tolist() == [6, 7, 11, 12]
    assert merged["parents"][2].tolist() == [
        8,
        9,
        8,
    ]  # a two-particle site repeats its first parent
    x = torch.randn(13, 3, dtype=torch.float64)
    placed = place_virtual_sites(x, merged)
    for offset in (3, 8):
        torch.testing.assert_close(placed[offset + 3], 0.25 * x[offset] + 0.75 * x[offset + 1])
        torch.testing.assert_close(
            placed[offset + 4], 0.2 * x[offset] + 0.3 * x[offset + 1] + 0.5 * x[offset + 2]
        )
    assert torch.equal(placed[:3], x[:3])
    assert place_virtual_sites(x, None) is x


@pytest.mark.parametrize("site", ["out_of_plane", "chained"])
def test_unsupported_virtual_sites_raise(site) -> None:
    """A site that is not an average, or that hangs on another site, is refused by name."""
    system = openmm.System()
    for mass in (1.0, 1.0, 1.0, 0.0, 0.0):
        system.addParticle(mass)
    if site == "out_of_plane":
        system.setVirtualSite(3, openmm.OutOfPlaneSite(0, 1, 2, 0.3, 0.3, 0.1))
        match = "OutOfPlaneSite"
    else:
        system.setVirtualSite(3, openmm.TwoParticleAverageSite(0, 1, 0.5, 0.5))
        system.setVirtualSite(4, openmm.TwoParticleAverageSite(2, 3, 0.5, 0.5))
        match = "depends on virtual site 3"
    with pytest.raises(UnsupportedForceError, match=match):
        system_spec(system)


def test_build_system_and_scoring_build_the_same_system(
    villin, scored, tmp_path, monkeypatch
) -> None:
    """``build_system`` on a bead PDB gives the force list and energy of the scoring system."""
    import logging

    from md_simulations.engines import build_engine

    topology, conformers = villin
    built, source, _, _ = scored
    bead_pos = np.array(conformers[0])[np.where(source >= 0, source, 0)]
    for name, top, xyz in (
        ("v-openmmawsem.pdb", built.topology, bead_pos),
        ("v-cleaned.pdb", topology, conformers[0]),  # openawsem reads the sequence from here
    ):
        with open(tmp_path / name, "w") as handle:
            app.PDBFile.writeFile(top, xyz * unit.nanometer, handle)
    monkeypatch.chdir(
        tmp_path
    )  # no beta tables here: the engine reads them from the parameters dir
    config = _config(input_pdb=str(tmp_path / "v-openmmawsem.pdb"))
    system = build_engine(config, tmp_path, logging.getLogger("test")).build_system().system
    classes = [type(f).__name__ for f in system.getForces()]
    assert classes == [type(f).__name__ for f in built.system.getForces()]
    e_build, _ = _openmm_energy_forces(system, bead_pos)
    e_scored, _ = _openmm_energy_forces(built.system, bead_pos)
    assert e_build == pytest.approx(e_scored, rel=1e-12)


def test_positions_are_required(villin) -> None:
    """The beads are taken from the positions, so ``None`` raises."""
    topology, _ = villin
    with pytest.raises(ValueError, match="positions"):
        build_spec(_config(), topology)


def test_relative_memory_pdb_needs_a_data_root(villin, monkeypatch) -> None:
    """A relative ``memory_pdbs`` resolves against the data root (decision 27) and raises without one."""
    monkeypatch.delenv("MD_DATA_ROOT", raising=False)
    topology, conformers = villin
    config = _config(use_associative_memory=True, memory_pdbs=["mem.pdb"])
    with pytest.raises(ValueError, match="No data root"):
        build_spec(config, topology, conformers[0])


def test_non_protein_residues_are_left_out(villin, scored) -> None:
    """A water appended to the topology is dropped and ``n_input`` still counts its atoms."""
    topology, conformers = villin
    other = app.Topology()
    chain = other.addChain("A")
    atoms = {}
    for residue in topology.residues():
        copy = other.addResidue(residue.name, chain, residue.id)
        for atom in residue.atoms():
            atoms[atom.index] = other.addAtom(atom.name, atom.element, copy)
    water = other.addResidue("HOH", other.addChain("W"))
    for name, symbol in (("O", "O"), ("H1", "H"), ("H2", "H")):
        other.addAtom(name, app.Element.getBySymbol(symbol), water)
    pos = np.concatenate([conformers[0], np.full((3, 3), 5.0)])
    spec = build_spec(_config(), other, pos)
    assert spec.n_input == topology.getNumAtoms() + 3
    assert spec.n_particles == scored[3].n_particles
    assert int(spec.source.max()) < topology.getNumAtoms()
    reference = np.array(conformers[0])
    e_with, _ = native_energy_forces(spec, pos)
    e_without, _ = native_energy_forces(scored[3], reference)
    assert e_with == pytest.approx(e_without, **{"rel": 1e-12})


def test_unknown_residue_with_backbone_raises(villin) -> None:
    """A residue with CA and O but no AWSEM bead type is an error, not a silent alanine."""
    topology, conformers = villin
    other = app.Topology()
    chain = other.addChain("A")
    for residue in topology.residues():
        name = "XXX" if residue.index == 3 else residue.name
        copy = other.addResidue(name, chain, residue.id)
        for atom in residue.atoms():
            other.addAtom(atom.name, atom.element, copy)
    with pytest.raises(ValueError, match="XXX"):
        build_spec(_config(), other, conformers[0])


def test_import_shim_restores_the_removed_names() -> None:
    """``three_to_one``/``one_to_three`` behave as in old Biopython and ``import openawsem`` works."""
    pytest.importorskip("Bio", reason="requires the 'awsem' extra")
    import Bio.PDB.Polypeptide as polypeptide

    _patch_openawsem_imports()
    _patch_openawsem_imports()  # idempotent
    assert polypeptide.three_to_one("ALA") == "A" and polypeptide.three_to_one("TRP") == "W"
    assert polypeptide.one_to_three("G") == "GLY"
    for call, code in ((polypeptide.three_to_one, "XXX"), (polypeptide.one_to_three, "X")):
        with pytest.raises(KeyError):
            call(code)
    pytest.importorskip("openawsem", reason="requires the 'awsem' extra")
    import openawsem.functionTerms  # noqa: F401


def test_relative_paths_survive_the_beta_table_chdir(villin, scored, tmp_path, monkeypatch) -> None:
    """A relative ``parameters_dir`` and a relative data root resolve against the caller's cwd."""
    import shutil

    import openawsem

    topology, conformers = villin
    shutil.copytree(Path(openawsem.__file__).parent / "parameters", tmp_path / "params")
    (tmp_path / "root").mkdir()
    with open(tmp_path / "root" / "mem.pdb", "w") as handle:
        app.PDBFile.writeFile(topology, conformers[0] * unit.nanometer, handle)
    monkeypatch.chdir(tmp_path)
    spec = build_spec(_config(parameters_dir="params"), topology, conformers[0])
    e, _ = native_energy_forces(spec, np.array(conformers[0]))
    assert e == pytest.approx(
        native_energy_forces(scored[3], np.array(conformers[0]))[0], rel=1e-12
    )
    config = _config(use_associative_memory=True, memory_pdbs=["mem.pdb"])
    with_memory = build_spec(config, topology, conformers[0], data_root="root")
    e_memory, _ = native_energy_forces(with_memory, np.array(conformers[0]))
    assert e_memory < e  # the memory is the conformer itself, so its term is attractive
    assert Path.cwd() == tmp_path


def test_associative_memory_matches_openmm(villin, tmp_path) -> None:
    """The memory term (openawsem's missing imports supplied) scores natively as on Reference."""
    topology, conformers = villin
    memory = tmp_path / "mem.pdb"
    with open(memory, "w") as handle:
        app.PDBFile.writeFile(topology, conformers[0] * unit.nanometer, handle)
    config = _config(use_associative_memory=True, memory_pdbs=[str(memory)])
    built, source, topology = _scoring_system(config, topology, conformers[1], None, True)
    spec = _compile_spec(built, source, topology)
    bead_pos = np.array(conformers[1])[np.where(source >= 0, source, 0)]
    e_omm, _ = _openmm_energy_forces(built.system, bead_pos)
    e, _ = native_energy_forces(spec, np.array(conformers[1]))
    torch.testing.assert_close(
        torch.tensor(e), torch.tensor(e_omm), **ENERGY_TOL, check_dtype=False
    )


def test_parameters_dir_does_not_leak_into_the_next_config(villin, tmp_path) -> None:
    """A config without ``parameters_dir`` reads the package's tables, whatever an earlier one set."""
    import logging

    from md_simulations.engines import build_engine

    def path(config):
        return build_engine(config, tmp_path, logging.getLogger("test"))._parameters_path()

    assert path(_config(parameters_dir=str(tmp_path))) == str(tmp_path)
    assert path(_config()).endswith("openawsem/parameters")


def _memory_spec(villin, tmp_path):
    """``(built, source, spec, conformers)`` of villin with an associative-memory term from an absolute path."""
    topology, conformers = villin
    memory = tmp_path / "mem.pdb"
    with open(memory, "w") as handle:
        app.PDBFile.writeFile(topology, conformers[0] * unit.nanometer, handle)
    config = _config(use_associative_memory=True, memory_pdbs=[str(memory)])
    built, source, topology = _scoring_system(config, topology, conformers[1], None, True)
    return built, source, _compile_spec(built, source, topology), conformers


def test_associative_memory_force_matches_openmm(villin, scored, tmp_path) -> None:
    """With an absolute ``memory_pdbs`` entry every force, the memory term included, equals Reference."""
    built, source, spec, conformers = _memory_spec(villin, tmp_path)
    names = _assert_every_force_matches(built, source, conformers)
    base = [type(f).__name__ for f in scored[0].system.getForces()]
    assert len(names) == len(base) + 1, "the memory term is one force beside the default ones"
    for conformer in conformers:
        e_omm, _ = _openmm_energy_forces(built.system, _bead_positions(source, conformer))
        e, _ = native_energy_forces(spec, np.array(conformer))
        torch.testing.assert_close(
            torch.tensor(e), torch.tensor(e_omm), **ENERGY_TOL, check_dtype=False
        )


def test_batch_invariance_across_two_awsem_systems(villin, scored, tmp_path) -> None:
    """Two AWSEM specs with different force lists collate, shuffle and evaluate as each alone."""
    _, conformers = villin
    _, _, with_memory, _ = _memory_spec(villin, tmp_path)
    plain = scored[3]
    assert {t.key for t in plain.terms} != {t.key for t in with_memory.terms}
    assert_batch_invariance(
        [plain, with_memory, plain],
        [np.array(conformers[0]), np.array(conformers[2]), np.array(conformers[3])],
    )
