from collections.abc import Callable
from pathlib import Path

import pytest
from pydantic import ValidationError

from md_simulations.config.base import (
    AmberConfig,
    CGSchNetConfig,
    FrozenAtomsConfig,
    GromacsNativeConfig,
    SimulationConfig,
)

OPENMM_ENGINES = ["amber", "pure_liquid", "martini", "gromacs_input", "awsem"]
SECTIONS = ["Provenance", "System", "Ensemble & integrator", "Nonbonded", "Production"]


def test_the_engine_field_selects_each_engines_config(
    sample_configs: dict[str, dict], make_config: Callable[..., SimulationConfig]
) -> None:
    """Every sample payload builds the config class of its engine, with the common fields filled in."""
    classes = {type(make_config(engine)) for engine in sample_configs}
    assert len(classes) == len(sample_configs)
    assert isinstance(make_config("cgschnet"), CGSchNetConfig)
    assert isinstance(make_config("gromacs_native"), GromacsNativeConfig)
    for engine in sample_configs:
        config = make_config(engine)
        assert (config.engine, config.system, config.output_subdir) == (engine, "t", "t/run")


def test_defaults_and_derived_paths_and_names(
    tmp_path: Path, make_config: Callable[..., SimulationConfig]
) -> None:
    """The constraint scheme defaults to hbonds, the run goes in its system's group named after its folder, unless told otherwise."""
    config = make_config()
    assert config.constraints == "hbonds"
    assert config.output_dir(tmp_path) == tmp_path / "t" / "run"
    assert (config.tracking_group, config.tracking_name) == ("t", "run")

    replica = make_config(tracking={"group": "t/run", "name": "r03"})
    assert (replica.tracking_group, replica.tracking_name) == ("t/run", "r03")


def test_summary_sections_are_the_same_for_every_engine_and_name_its_own_fields(
    sample_configs: dict[str, dict], make_config: Callable[..., SimulationConfig]
) -> None:
    """Every config reports the same sections with no empty string, and an engine's own rows come from its config."""
    for engine in sample_configs:
        sections = make_config(engine).summary_sections()
        assert list(sections) == SECTIONS
        assert ("Engine", engine) in sections["Provenance"]
        assert all(value != "" for rows in sections.values() for _, value in rows)

    def rows(config: SimulationConfig, section: str) -> dict:
        return dict(config.summary_sections()[section])

    amber = make_config(salt_conc=0.15)
    assert rows(amber, "System")["Water model"] == "tip3p"
    assert rows(amber, "System")["Salt concentration"] == "0.15 mol/L"
    system = rows(make_config(implicit_solvent=True), "System")
    assert system["Water model"] is None and system["Solvent padding"] is None
    assert system["Implicit solvent"] == "yes (GB)"
    assert rows(make_config("gromacs_input"), "Nonbonded") == {"Switch distance": "0.9 nm"}
    assert rows(amber, "Nonbonded") == {}


def test_input_paths_report_the_set_fields_with_their_kind(
    make_config: Callable[..., SimulationConfig],
) -> None:
    """``input_paths`` lists the path fields a config sets, as files or directories, and skips the unset ones."""
    native = make_config("gromacs_native")
    assert "index" not in native.input_paths()
    assert make_config("gromacs_native", index="n.ndx").input_paths() == {
        "input_gro": ("a.gro", "file"),
        "top": ("a.top", "file"),
        "mdp": ("m.mdp", "file"),
        "index": ("n.ndx", "file"),
    }
    assert make_config("martini", include_dir="inc").input_paths()["include_dir"] == ("inc", "dir")
    assert make_config("awsem", parameters_dir="prm").input_paths() == {
        "input_pdb": ("a.pdb", "file"),
        "parameters_dir": ("prm", "dir"),
    }


def test_replica_exchange_is_accepted_where_the_engine_can_run_it(
    make_config: Callable[..., SimulationConfig], replica_exchange_config: Callable[..., object]
) -> None:
    """Every OpenMM engine takes the block, intervals that divide one another pass, and an unused ``other_output_freq`` is ignored."""
    for engine in OPENMM_ENGINES:
        config = make_config(
            engine,
            temperature=300,
            num_steps=1000,
            replica_exchange={"temperatures": [300, 400], "exchange_interval": 500},
        )
        assert config.replica_exchange is not None
    ok = replica_exchange_config(
        temperatures=[330, 400],
        other_output_freq=250,
        checkpoint_interval=1000,
        output_freq=250,
    )
    assert isinstance(ok, AmberConfig)
    assert ok.replica_exchange.checkpoint_interval == 1000  # type: ignore[union-attr]
    replica_exchange_config(temperatures=[330, 400], other_output="none", other_output_freq=700)


@pytest.mark.parametrize(
    "fields",
    [
        dict(temperatures=[330, 400], t_max=500, n_replicas=3),
        dict(temperatures=[330, 400], n_replicas=3),
        dict(t_max=500),
        dict(),
        dict(temperatures=[330]),
        dict(t_max=500, n_replicas=1),
        dict(temperatures=[330, 500, 400]),
        dict(temperatures=[300, 400]),
        dict(t_max=330, n_replicas=3),
        dict(temperatures=[330, 400], exchange_interval=0),
        dict(temperatures=[330, 400], checkpoint_interval=750),
        dict(temperatures=[330, 400], exchange_interval=300),
        dict(temperatures=[330, 400], other_output_freq=700),
        dict(temperatures=[330, 400], num_steps=10_250),
        dict(temperatures=[330, 400], output_freq=750),
    ],
)
def test_an_invalid_replica_exchange_block_raises(
    fields: dict, replica_exchange_config: Callable[..., object]
) -> None:
    """Every rule on the ladder, the intervals and the step count rejects its violation."""
    with pytest.raises(ValidationError):
        replica_exchange_config(**fields)


def test_frozen_atoms_are_selected_by_names_or_by_indices_never_both_nor_neither() -> None:
    """A frozen-atom selection is by name or by index, never both and never neither, and an index list holds no repeat."""
    assert FrozenAtomsConfig(names=["CA"]).names == ["CA"]
    assert FrozenAtomsConfig(indices=[0, 3]).indices == [0, 3]
    for fields in (
        {},
        {"names": ["CA"], "indices": [0]},
        {"names": []},
        {"indices": []},
        {"indices": [-1]},
        {"indices": [1, 1]},
    ):
        with pytest.raises(ValidationError):
            FrozenAtomsConfig(**fields)


def test_an_invalid_payload_raises(make_config: Callable[..., SimulationConfig]) -> None:
    """A missing field, an unknown engine, a retired block, a misspelt scheme and an engine that cannot replicate are rejected."""
    with pytest.raises(ValidationError, match="input_pdb"):
        make_config("amber", input_pdb=None)
    with pytest.raises(ValidationError):
        make_config(engine="nope")
    with pytest.raises(ValidationError, match="now tracking"):
        make_config(beamtime={"group": "g"})
    with pytest.raises(ValidationError):
        make_config(constraints="hangles")
    with pytest.raises(ValidationError, match="not supported by the"):
        make_config(
            "cgschnet", replica_exchange={"temperatures": [300, 400], "exchange_interval": 500}
        )
    with pytest.raises(ValidationError, match="cuda"):
        make_config("cgschnet", cuda_graph=True, device="cpu")
    with pytest.raises(ValueError, match="No data root"):
        make_config().resolve(None, "a.pdb")
