"""Every service kind is complete: an adapter, and a label in Settings."""

from vram_orchestrator.adapters import ADAPTERS
from vram_orchestrator.config import ServiceKind
from vram_orchestrator.settings_dialog import KIND_LABELS


def test_every_kind_has_an_adapter_and_a_label():
    assert set(ADAPTERS) == set(ServiceKind)
    assert set(KIND_LABELS) == set(ServiceKind)


def test_kinds_read_from_config_toml_match_the_members(tmp_path):
    from vram_orchestrator.config import Config

    path = tmp_path / "config.toml"
    path.write_text('[[services]]\nid = "x"\nname = "X"\nkind = "polystrata"\ncommand = "true"\n')
    kind = Config.load(path).services[0].kind
    assert kind == ServiceKind.POLYSTRATA and ADAPTERS[kind] is ADAPTERS[ServiceKind.POLYSTRATA]
    assert f"{ServiceKind.POLYSTRATA}" == "polystrata"  # shown and saved as its value
