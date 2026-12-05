"""PresetsDocument: what a presets tab edits (presets_doc.py), without any widgets."""

from vram_orchestrator import presets as P
from vram_orchestrator.presets_doc import PresetsDocument


def doc():
    return PresetsDocument("version = 1", {"*": "ctx-size = 4096", "M": "min-p = 0.05\ntop-k = 40"})


def test_edits_are_changes_until_saved():
    d = doc()
    assert not d.has_changes() and d.models() == {"M"}
    d.set_section("M", "min-p = 0.1")
    d.defaults = "ctx-size = 8192"
    assert d.has_changes()
    d.mark_saved(d.to_save())
    assert not d.has_changes()


def test_a_range_is_in_the_text_but_saved_as_the_value_it_had():
    d = doc()
    assert d.add_range("M", "min-p") == "0.05"
    d.set_value("M", "min-p", "0.0,0.1,0.2")
    assert d.section("M") == "min-p = 0.0,0.1,0.2\ntop-k = 40"
    assert d.to_save().sections["M"] == "min-p = 0.05\ntop-k = 40" and not d.has_changes()
    assert d.range_values("M") == {"min-p": ["0.0", "0.1", "0.2"]}
    assert d.add_range("M", "min-p") == "0.05"  # a second range keeps the first value
    assert d.remove_range("M", "min-p") == "0.05" and d.ranges == {}
    assert d.remove_range("M", "min-p") is None


def test_a_range_whose_line_was_deleted_is_dropped():
    d = doc()
    d.add_range("M", "min-p")
    d.set_section("M", "top-k = 40")
    assert d.range_values("M") == {} and d.ranges == {}


def test_what_the_store_wrote_replaces_the_text_and_ranges_stay():
    d = doc()
    d.add_range("M", "min-p")
    d.set_value("M", "min-p", "0.0,0.1")
    d.mark_saved(d.to_save())
    d.take_written({"*": "ignored", "M": "top-k = 40\nmin-p = 0.05"})  # normalised by the store
    assert d.section("M") == "top-k = 40\nmin-p = 0.0,0.1" and d.ranges == {"M": {"min-p": "0.05"}}
    assert not d.has_changes() and d.defaults == "ctx-size = 4096"


def test_removing_a_model_keeps_other_unsaved_edits_as_changes():
    d = doc()
    d.defaults = "ctx-size = 1"
    d.remove_model("M", None)
    assert "M" not in d.sections and "M" not in P.Presets.parse(d.saved).sections
    assert d.has_changes()  # the defaults edit is still unsaved


def test_taking_the_files_from_disk():
    d = doc()
    disk = PresetsDocument("version = 1", {"*": "ctx-size = 2", "N": "x = 1"})
    assert d.differs_from_saved(disk)
    d.take(disk)
    assert d.models() == {"N"} and not d.has_changes() and not d.differs_from_saved(disk)
