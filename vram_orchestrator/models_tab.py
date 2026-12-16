"""Model management: a tool's models folder, the models in it and the configs that load them.

ModelManagementTab is the whole tab, for any tool: the folder, the list, a config's estimate and
history (config_view.py). LlamaModelsTab and strata_models_tab.StrataModelsTab differ in wording, and Strata's
adds packs. Everything is asked of, and done by, a model manager in the orchestrator
(model_manager.ModelManager), on a thread (gui_calls.py).

The folder is a setting of the tool's service: what is typed here is looked in at once, and kept when
Settings is saved (settings_into).
"""

from __future__ import annotations

import html

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from . import status_dots
from .config import Config, ServiceConfig
from .config_view import ConfigView
from .form_tools import ERROR_COLOR, SAVED_COLOR, name_and_path, rich_label
from .gui_calls import Calls
from .model_dialogs import CompareDialog, NewConfigDialog, OrganizeDialog
from .model_info import size
from .model_manager import Check, ConfigDetails, ConfigRow, ModelRow, Overview, manager_for
from .presets_tab import PresetsTab

ROW = Qt.UserRole  # a list row's ModelRow or ConfigRow
MODEL = Qt.UserRole + 1  # a config row's ModelRow (None: its model is not in the folder)
NOTE_MS = 15000
CHECK_MS = 1000
SELECT = "Select a model to set it up, or one of its configs to check and tune it. Right click a config for more."
_MOST = "Click to sort from the {0} to the {1}, then the other way round, then back to the usual order."
SORT_TIPS = {"Config": _MOST.format("most configs", "fewest"), "Size": _MOST.format("largest", "smallest"),
             "Pack": "Click for the models without a pack first, then those with one, then the usual order."}
OTHERS = "Configs without a model in this folder"


class ModelManagementTab(QWidget):
    TITLE: str
    LAYOUT_TEXT: str  # where organizing puts a model
    FOLDER_TIP: str
    COLUMNS = ("Model", "Config", "Size")

    def __init__(self, config: Config, orch, presets: PresetsTab, parent=None):
        """`presets`: the tab that edits the same configs."""
        super().__init__(parent)
        self.orch = orch
        self.presets = presets
        self.manager = manager_for(presets.KIND, config, orch)
        self.calls = Calls(self)
        self.view: Overview | None = None
        self._selected: tuple[str, str] = ("", "")  # (model key, config name) to select again after a refresh
        self._version = None  # of the files on disk, as last shown
        self._wanted = ""  # a config to select once the list is there (find)
        svc = self._service(config)
        self.service_id = svc.id if svc is not None else ""

        self.folder = QLineEdit(svc.models_folder if svc is not None else "")
        self.folder.setToolTip(self.FOLDER_TIP + " ~ and $VARIABLES work. It is kept when you save the settings.")
        self.folder.editingFinished.connect(self._folder_edited)
        self._looked_in = self.folder.text()
        self.browse = QPushButton("Browse…")
        self.browse.clicked.connect(self._browse)
        if orch is not None and not orch.local:
            self.browse.setEnabled(False)
            self.browse.setToolTip(f"The folder is on {orch.host}: type its path.")
        self.organize = QPushButton("Organize model folder…")
        self.organize.setToolTip(f"Move each model to {self.LAYOUT_TEXT}, and update the configs that name it. You see "
                                 "every move and every config affected first, and confirm it.")
        self.organize.clicked.connect(self._plan)
        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.clicked.connect(self.refresh)
        top = QHBoxLayout()
        top.addWidget(QLabel("Models folder:"))
        top.addWidget(self.folder, 1)
        for w in (self.browse, self.organize, self.refresh_button):
            top.addWidget(w)

        self.list = QTreeWidget()
        self.list.setHeaderLabels(self.COLUMNS)
        self.list.setUniformRowHeights(True)
        self.list.header().setStretchLastSection(False)
        for col in range(len(self.COLUMNS)):
            self.list.header().setSectionResizeMode(col, QHeaderView.ResizeToContents if col else QHeaderView.Stretch)
        header = self.list.header()
        header.setSectionsClickable(True)
        header.sectionClicked.connect(self._sort_by)
        self.list.headerItem().setToolTip(0, "Click to sort A to Z, then Z to A, then back to the usual order.")
        for col in range(1, len(self.COLUMNS)):
            self.list.headerItem().setToolTip(col, SORT_TIPS[self.COLUMNS[col]])
        self._sort = ("", False)  # (the column the models are sorted by, "": none; the second way round)
        self.list.currentItemChanged.connect(lambda *_: self._select())
        self.list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self._menu)

        self.hint = rich_label(SELECT)
        self.hint.setAlignment(Qt.AlignTop)
        self.model_page = self._model_page()
        self.config_view = ConfigView()
        self.config_view.edit.connect(self._edit_config)
        self.config_view.estimate.fix.connect(self._add_fix)
        history = self.config_view.history
        history.compare.connect(self._compare)
        history.restore.connect(self._restore)
        history.delete.connect(lambda vid: self._history_call(self.manager.delete_version, self.current_config(), vid))
        history.clear.connect(self._clear_history)
        self.disabled_page = self._disabled_page()
        self.pages = QStackedWidget()
        for page in (self.hint, self.model_page, self.config_view, self.disabled_page):
            self.pages.addWidget(page)

        split = QSplitter()
        split.addWidget(self.list)
        split.addWidget(self.pages)
        split.setStretchFactor(0, 2)
        split.setStretchFactor(1, 3)
        self.note = QLabel()
        self.note.setWordWrap(True)
        self._note_timer = QTimer(self)
        self._note_timer.setSingleShot(True)
        self._note_timer.timeout.connect(self.note.clear)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(split, 1)
        layout.addWidget(self.note)

        self._disk_timer = QTimer(self)
        self._disk_timer.setInterval(CHECK_MS)
        self._disk_timer.timeout.connect(self._check_disk)
        self._disk_timer.start()

    def _service(self, config: Config) -> ServiceConfig | None:
        """The service whose models these are (as presets_store.Store.service)."""
        from .presets_store import STORES

        return STORES[self.presets.KIND].service(config)

    def settings_into(self, config: Config) -> None:
        """Put the folder into the tool's service in `config`."""
        if (svc := self._service(config)) is not None:
            svc.models_folder = self.folder.text().strip()

    # ----- the folder ---------------------------------------------------------------------------

    def _browse(self) -> None:
        start = self.folder.text().strip() or (self.view.folder if self.view is not None else "")
        path = QFileDialog.getExistingDirectory(self, "Models folder", start)
        if path:
            self.folder.setText(path)
            self._folder_edited()

    def _folder_edited(self) -> None:
        if self.folder.text() != self._looked_in:
            self.refresh()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self.view is None:
            self.refresh()

    def _check_disk(self) -> None:
        """Follow changes on disk (Orchestrator.file_versions), while the tab shows."""
        version = self.orch.file_versions.get(self.presets.WATCH, 0) if self.orch is not None else 0
        if self.isVisible() and version != self._version and not self.calls.busy():
            self.refresh()

    # ----- the list -----------------------------------------------------------------------------

    def refresh(self) -> None:
        self._version = self.orch.file_versions.get(self.presets.WATCH, 0) if self.orch is not None else 0
        self._looked_in = self.folder.text()
        self.calls.start("overview", self.manager.overview, self.folder.text(), done=self._show, failed=self._problem)

    def _problem(self, error: str) -> None:
        self.say(error, ERROR_COLOR)

    def say(self, text: str, color: str = SAVED_COLOR) -> None:
        """One line under the list, for a while."""
        self.note.setText(f'<span style="color:{color}"><b>{html.escape(text)}</b></span>')
        self._note_timer.start(NOTE_MS)

    def _show(self, view: Overview) -> None:
        self.view = view
        self.folder.setPlaceholderText(f"{view.folder} (from your configs)" if view.folder else "")
        self.organize.setEnabled(not view.problem)
        self._fill_list()
        if view.problem:
            self.hint.setText(html.escape(view.problem))
        elif not view.models:
            self.hint.setText(f"No models were found in {html.escape(view.folder)}.")
        else:
            self.hint.setText(SELECT)
        self._select()
        if wanted := self._wanted:
            self._wanted = ""
            if not self._go_to(wanted):
                self.say(f"{wanted} has no config here, and no model in this folder goes by that name.", ERROR_COLOR)

    def _fill_list(self) -> None:
        """The list from what was last found, in the order chosen; the same row stays selected."""
        view = self.view
        self.list.blockSignals(True)
        self.list.clear()
        for m in self._sorted(view.models):
            top = QTreeWidgetItem(self.list)
            self._fill_model(top, m)
            for c in m.configs:
                self._fill_config(QTreeWidgetItem(top), c, m)
            top.setExpanded(True)
        if view.others:
            group = QTreeWidgetItem(self.list, [OTHERS])
            group.setFirstColumnSpanned(True)
            group.setForeground(0, self.palette().placeholderText())
            for c in view.others:
                self._fill_config(QTreeWidgetItem(group), c, None)
            group.setExpanded(True)
        self._select_again()
        self.list.blockSignals(False)

    # ----- their order

    def _sort_by(self, col: int) -> None:
        """A header was clicked: its column's first order, then the other way round, then none."""
        column = self.COLUMNS[col]
        self._sort = {(column, False): (column, True), (column, True): ("", False)}.get(self._sort, (column, False))
        chosen, again = self._sort
        header = self.list.header()
        header.setSortIndicatorShown(bool(chosen))
        if chosen:
            first = Qt.AscendingOrder if chosen == "Model" else Qt.DescendingOrder  # names A to Z, numbers from the top
            second = Qt.DescendingOrder if chosen == "Model" else Qt.AscendingOrder
            header.setSortIndicator(col, second if again else first)
        if self.view is not None:
            self._fill_list()
            if item := self.list.currentItem():
                self.list.scrollToItem(item)

    def _sorted(self, models: list[ModelRow]) -> list[ModelRow]:
        """Equal ones keep the usual order, whichever way round."""
        column, again = self._sort
        keys = {"Model": lambda m: model_title(m).lower(), "Size": lambda m: -m.size,
                "Config": lambda m: -sum(not c.disabled for c in m.configs), "Pack": self._pack_rank}
        if not column:
            return models
        return sorted(models, key=keys[column], reverse=again)

    @staticmethod
    def _pack_rank(m: ModelRow) -> int:
        """Those that need a pack come first."""
        return 1 if m.pack is not None and m.pack.status == "ok" else 0

    def _cell(self, item: QTreeWidgetItem, column: str, check: Check, text: str) -> None:
        col = self.COLUMNS.index(column)
        item.setIcon(col, status_dots.icon(check.status))
        item.setText(col, text)
        item.setToolTip(col, check.text)

    def _fill_model(self, item: QTreeWidgetItem, m: ModelRow) -> None:
        item.setText(0, model_title(m) + (" (loaded)" if m.loaded else ""))
        item.setToolTip(0, m.key + (f"\n{m.problem}" if m.problem else ""))
        if m.problem:
            item.setIcon(0, status_dots.icon("bad"))
        font = item.font(0)
        font.setBold(True)
        item.setFont(0, font)
        item.setData(0, ROW, m)
        used = sum(not c.disabled for c in m.configs)
        self._cell(item, "Config", m.config, str(used) if used else "none")
        col = self.COLUMNS.index("Size")
        item.setText(col, size(m.size))
        item.setTextAlignment(col, Qt.AlignRight | Qt.AlignVCenter)

    def _fill_config(self, item: QTreeWidgetItem, c: ConfigRow, m: ModelRow | None) -> None:
        item.setText(0, c.name)
        item.setToolTip(0, c.file)
        item.setData(0, ROW, c)
        item.setData(0, MODEL, m)
        if c.disabled:
            item.setForeground(0, self.palette().placeholderText())
        text = "disabled" if c.disabled else {"ok": "ok", "warn": "check"}.get(str(c.check.status), "broken")
        self._cell(item, "Config", c.check, text)

    def _rows(self):
        stack = [self.list.topLevelItem(i) for i in range(self.list.topLevelItemCount())]
        while stack:
            item = stack.pop(0)
            yield item
            stack = [item.child(i) for i in range(item.childCount())] + stack

    def _select_again(self) -> None:
        for item in self._rows():
            if self._names(item) == self._selected != ("", ""):
                self.list.setCurrentItem(item)
                return

    @staticmethod
    def _names(item: QTreeWidgetItem) -> tuple[str, str]:
        row, model = item.data(0, ROW), item.data(0, MODEL)
        if isinstance(row, ModelRow):
            return row.key, ""
        return ("" if model is None else model.key, row.name) if isinstance(row, ConfigRow) else ("", "")

    def select(self, model: str = "", config: str = "") -> None:
        """Select a config (or a model by its key), now or once the list has it."""
        self._selected = (model, config)
        self._select_again()

    def find(self, name: str) -> None:
        """Select the config `name`, or the model its tool calls that when it has no config: at once when
        the list has it, else after looking at the folder again."""
        if self.calls.busy("overview") or not self._go_to(name):
            self._wanted = name
            self.refresh()

    def _go_to(self, name: str) -> bool:
        def is_it(item: QTreeWidgetItem) -> bool:
            row = item.data(0, ROW)
            return isinstance(row, ConfigRow) and row.name == name and not row.disabled

        rows = list(self._rows())
        found = next((item for item in rows if is_it(item)), None) or next(
            (item for item in rows if isinstance(row := item.data(0, ROW), ModelRow) and row.tool_name == name), None)
        if found is not None:
            self.list.setCurrentItem(found)
            self.list.scrollToItem(found)
        return found is not None

    def current_model(self) -> ModelRow | None:
        item = self.list.currentItem()
        row = item.data(0, ROW) if item is not None else None
        return row if isinstance(row, ModelRow) else item.data(0, MODEL) if item is not None else None

    def current_config(self) -> str:
        item = self.list.currentItem()
        row = item.data(0, ROW) if item is not None else None
        return row.name if isinstance(row, ConfigRow) else ""

    def _select(self) -> None:
        item = self.list.currentItem()
        self._selected = self._names(item) if item is not None else ("", "")
        row = item.data(0, ROW) if item is not None else None
        if isinstance(row, ConfigRow) and row.disabled:
            self.disabled_text.setText(
                f"{name_and_path(row.name, row.file)}<br><br>This config has been disabled since {row.disabled}. Its tool does "
                "not see it, and it is not in the Presets tab. Its settings and its history are kept.")
            self.pages.setCurrentWidget(self.disabled_page)
        elif name := self.current_config():
            if self.pages.currentWidget() is not self.config_view or self.config_view.property("config") != name:
                self.config_view.setProperty("config", name)
                self.config_view.waiting(name, row.file)
            self.pages.setCurrentWidget(self.config_view)
            self._load_details()
        elif (model := self.current_model()) is not None:
            self._show_model(model)
            self.pages.setCurrentWidget(self.model_page)
        else:
            self.pages.setCurrentWidget(self.hint)

    def _disabled_page(self) -> QWidget:
        page = QWidget()
        self.disabled_text = rich_label()
        self.enable_button = QPushButton("Enable config")
        self.enable_button.clicked.connect(lambda: self._change_config(self.manager.enable_config))
        row = QHBoxLayout()
        row.addWidget(self.enable_button)
        row.addStretch(1)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.disabled_text)
        layout.addLayout(row)
        layout.addStretch(1)
        return page

    # ----- a config's menu ----------------------------------------------------------------------

    def _menu(self, pos) -> None:
        item = self.list.itemAt(pos)
        if item is not None and isinstance(item.data(0, ROW), ConfigRow):
            self.list.setCurrentItem(item)  # the actions are about the selected config
            self.config_menu().exec(self.list.viewport().mapToGlobal(pos))

    def config_menu(self) -> QMenu:
        """What can be done with the selected config."""
        row = self.list.currentItem().data(0, ROW)
        used = not row.disabled
        menu = QMenu(self)
        menu.setToolTipsVisible(True)
        menu.addAction("Edit config", self._edit_config).setEnabled(used)
        copy = menu.addAction("Copy config…", lambda: self._new_config(row.name))
        copy.setEnabled(used and self.current_model() is not None)
        copy.setToolTip("Make another config for the same model, starting from this one.")
        menu.addAction("Rename config…", self._rename_config).setEnabled(used)
        menu.addSeparator()
        if used:
            off = menu.addAction("Disable config", lambda: self._change_config(self.manager.disable_config))
            off.setToolTip("Hide it from its tool and from the Presets tab, until you enable it again.")
        else:
            menu.addAction("Enable config", lambda: self._change_config(self.manager.enable_config))
        menu.addAction("Delete config…", self._delete_config)
        return menu

    def _change_config(self, call, *args, then: str | None = None) -> None:
        """Have the manager change the selected config, and select `then` afterwards (None: the same)."""
        name, model = self.current_config(), self.current_model()
        if not self._ready():
            return

        def done(said: str) -> None:
            self._selected = (model.key if model is not None else "", name if then is None else then)
            self._changed(said)

        self.calls.start("config", call, name, *args, done=done, failed=self._refused)

    def _rename_config(self) -> None:
        name = self.current_config()
        new, ok = QInputDialog.getText(self, "Rename config", f"New name for {name}.\n"
                                       "Programs that ask for it by its name have to use the new one:", text=name)
        if ok and new.strip() and new.strip() != name:
            self._change_config(self.manager.rename_config, new.strip(), then=new.strip())

    def _delete_config(self) -> None:
        name = self.current_config()
        self.calls.start("config", self.manager.delete_question, name, done=lambda what: self._ask_delete(name, what),
                         failed=self._refused)

    def _ask_delete(self, name: str, what: str) -> None:
        if name != self.current_config():
            return  # another one was selected meanwhile
        listed = html.escape(what).replace("\n", "<br>")
        answer = QMessageBox.question(
            self, "Delete config", f"Delete <b>{html.escape(name)}</b> and its history? The model's files stay.<br><br>"
            f"{listed}<br><br>This cannot be undone. To only take it out of use, disable it instead.")
        if answer == QMessageBox.Yes:
            self._change_config(self.manager.delete_config, then="")

    # ----- a model ------------------------------------------------------------------------------

    def _model_page(self) -> QWidget:
        page = QWidget()
        self.model_text = QLabel()
        self.model_text.setWordWrap(True)
        self.model_text.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.new_config = QPushButton("New config…")
        self.new_config.setToolTip("Make a config for this model, from a template or from another config.")
        self.new_config.clicked.connect(lambda: self._new_config(""))
        self.model_buttons = QHBoxLayout()
        self.model_buttons.addWidget(self.new_config)
        self.model_buttons.addStretch(1)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.model_text)
        layout.addLayout(self.model_buttons)
        layout.addStretch(1)
        return page

    def _checks(self, m: ModelRow) -> list[tuple[str, Check]]:
        """What the model's page says about it, each with its dot."""
        out = [("Configs", m.config)]
        return [("Files", Check("bad", m.problem)), *out] if m.problem else out

    def _show_model(self, m: ModelRow) -> None:
        facts = " · ".join(x for x in (m.quant, m.arch, size(m.size), "loaded now" if m.loaded else "") if x)
        lines = [f"<b>{html.escape(m.name)}</b>", html.escape(facts), f"<small>{html.escape(m.key)}</small>", ""]
        lines += [f'<span style="color:{status_dots.color(c.status)}">●</span> <b>{what}:</b> {html.escape(c.text)}'
                  for what, c in self._checks(m)]
        self.model_text.setText("<br>".join(lines))

    # ----- changing things ------------------------------------------------------------------------

    def _ready(self) -> bool:
        """The Presets tab has nothing unsaved, which a change from here would collide with."""
        if self.presets.benchmark_running():
            self.say("A benchmark is running; wait for it, or stop it in the Presets tab.", ERROR_COLOR)
            return False
        if not self.presets.has_changes():
            return True
        answer = QMessageBox.question(self, self.TITLE, "The Presets tab has changes that are not saved. Save them first?",
                                      QMessageBox.Save | QMessageBox.Cancel)
        return answer == QMessageBox.Save and self.presets.save()

    def _changed(self, said: str) -> None:
        """A change went through: say so, and show the configs as they are now, here and in the editor."""
        self.say(said)
        self.presets.follow_disk()
        self.refresh()

    def _refused(self, error: str) -> None:
        QMessageBox.warning(self, self.TITLE, error)
        self.refresh()

    def _plan(self) -> None:
        if self._ready() and not self.calls.busy("organize"):
            self.calls.start("organize", self.manager.organize_plan, self.folder.text(), done=self._confirm,
                             failed=self._refused)

    def _confirm(self, plan) -> None:
        dialog = OrganizeDialog(plan, self.LAYOUT_TEXT, self)
        if not dialog.exec() or not (keys := dialog.chosen()):
            return
        self._selected = ("", "")  # the models' files are somewhere else then
        self.calls.start("organize", self.manager.organize, self.folder.text(), plan.token, keys, done=self._changed,
                         failed=self._refused)

    def _new_config(self, source: str) -> None:
        model = self.current_model()
        if model is None or not self._ready():
            return
        self.calls.start("new", self.manager.new_config_options, self.folder.text(), model.key,
                         done=lambda options: self._ask_new(model, options, source), failed=self._refused)

    def _ask_new(self, model: ModelRow, options, source: str) -> None:
        dialog = NewConfigDialog(model_title(model), options, source, self)
        if not dialog.exec():
            return
        name, template, copied = dialog.chosen()

        def made(said: str) -> None:
            self._selected = (model.key, name)
            self._changed(said)

        self.calls.start("new", self.manager.new_config, self.folder.text(), model.key, name, template, copied, done=made,
                         failed=self._refused)

    # ----- a config ---------------------------------------------------------------------------------

    def _load_details(self) -> None:
        name = self.current_config()

        def show(details: ConfigDetails) -> None:
            if name == self.current_config():
                general = self.orch.config.general if self.orch is not None else Config().general
                self.config_view.show_details(details, general.track_configs, general.speed_as_seconds)

        self.calls.start("details", self.manager.details, name, done=show, failed=self.config_view.failed)

    def _edit_config(self) -> None:
        self.presets.show_model(self.current_config())

    def _add_fix(self, lines: str) -> None:
        self.presets.show_model(self.current_config())
        self.presets.add_settings(self.current_config(), lines)

    def _history_call(self, call, *args) -> None:
        self.calls.start("history", call, *args, done=lambda _: self._load_details(), failed=self._refused)

    def _compare(self, vid: int, when: str) -> None:
        name = self.current_config()
        self.calls.start("history", self.manager.compare, name, vid, failed=self._refused,
                         done=lambda differences: CompareDialog(name, when, differences, self).exec())

    def _restore(self, vid: int, when: str) -> None:
        name = self.current_config()
        if not self._ready():
            return
        answer = QMessageBox.question(self, "Restore config", f"Put <b>{html.escape(name)}</b> back as it was on {when}?<br>"
                                      "The config as it is now stays in the history.")
        if answer == QMessageBox.Yes:
            self.calls.start("history", self.manager.restore, name, vid, done=self._changed, failed=self._refused)

    def _clear_history(self) -> None:
        name = self.current_config()
        answer = QMessageBox.question(self, "Clear config history",
                                      f"Forget every older version of <b>{html.escape(name)}</b> and its averages?<br>"
                                      "The config itself stays as it is.")
        if answer == QMessageBox.Yes:
            self._history_call(self.manager.clear_history, name)


def model_title(m: ModelRow) -> str:
    """The model's name, with its quantisation when the name does not say it."""
    return m.name if not m.quant or m.quant.lower() in m.name.lower() else f"{m.name} ({m.quant})"


class LlamaModelsTab(ModelManagementTab):
    TITLE = "llama.cpp model management"
    LAYOUT_TEXT = ("a folder of its own inside this folder, with its vision projector beside it (llama-server looks no "
                   "deeper, and names the model after the folder)")
    FOLDER_TIP = "The folder your models are in. Empty: llama-server's --models-dir."
