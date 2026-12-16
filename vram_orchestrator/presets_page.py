"""A tool's tab in Settings: its presets (what its configs say) and its model management (which models
there are, and how their configs do)."""

from __future__ import annotations

from PySide6.QtWidgets import QTabWidget

from .config import Config
from .models_tab import LlamaModelsTab, ModelManagementTab
from .presets_tab import LlamaPresetsTab, PresetsTab
from .strata_models_tab import StrataModelsTab
from .strata_tab import StrataPresetsTab


class PresetsPage(QTabWidget):
    PRESETS: type[PresetsTab]
    MODELS: type[ModelManagementTab]

    def __init__(self, config: Config, orch=None, parent=None):
        super().__init__(parent)
        self.presets = self.PRESETS(config, orch)
        self.models = self.MODELS(config, orch, self.presets)
        self.addTab(self.presets, "Presets")
        self.addTab(self.models, self.models.TITLE)
        self.presets.shown.connect(lambda: self.setCurrentWidget(self.presets))
        self.presets.manage.connect(self.show_config)

    def show_config(self, name: str) -> None:
        """Show a config (or the model its tool calls `name`) in model management."""
        self.setCurrentWidget(self.models)
        self.models.find(name)

    # ----- for the Settings dialog

    def has_changes(self) -> bool:
        return self.presets.has_changes()

    def save(self) -> bool:
        return self.presets.save()

    def serves(self, sid: str) -> bool:
        """The page is about the service `sid`."""
        return self.models.service_id == sid

    def settings_into(self, config: Config) -> None:
        self.models.settings_into(config)

    def benchmark_running(self) -> bool:
        return self.presets.benchmark_running()

    def benchmark_model(self) -> str:
        return self.presets.benchmark_model()

    def stop_benchmark(self) -> None:
        self.presets.stop_benchmark()


class LlamaPage(PresetsPage):
    PRESETS = LlamaPresetsTab
    MODELS = LlamaModelsTab


class StrataPage(PresetsPage):
    PRESETS = StrataPresetsTab
    MODELS = StrataModelsTab
