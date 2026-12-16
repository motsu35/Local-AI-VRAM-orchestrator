"""The dialogs of the model management tabs: what organizing the folder would do, a new config, and how
an older version of a config differs from it now."""

from __future__ import annotations

import html
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHeaderView,
    QLayout,
    QLineEdit,
    QRadioButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
)

from . import status_dots
from .config_history import Change
from .form_tools import rich_label
from .model_manager import NewConfigOptions
from .organize import ModelPlan, OrganizePlan
from .strata_presets import SWITCH

NOT_SET = "(not set)"
MESSAGE_WIDTH = 480


def _tree(columns: list[str], parent: QDialog) -> QTreeWidget:
    tree = QTreeWidget(parent)
    tree.setHeaderLabels(columns)
    tree.setAlternatingRowColors(True)
    tree.setUniformRowHeights(True)
    tree.setTextElideMode(Qt.ElideMiddle)  # of two long paths, the ends are what differs
    for i in range(len(columns)):
        tree.header().setSectionResizeMode(i, QHeaderView.Interactive)
    return tree


# ----- organizing -------------------------------------------------------------------------------------


class OrganizeDialog(QDialog):
    """Every file that would move and every config that names one, for the user to confirm."""

    def __init__(self, plan: OrganizePlan, layout_text: str, parent=None):
        super().__init__(parent)
        self.plan = plan
        self.setWindowTitle("Organize model folder")
        movable = [m for m in plan.models if not m.problem]
        configs = {name for m in movable for name in m.configs}
        layout = QVBoxLayout(self)
        folder = html.escape(str(plan.folder))
        if not plan.models:
            head = f"Nothing to move: all {plan.in_place} models in {folder} are where they belong."
        else:
            head = (f"This would put <b>{folder}</b> in order: each model goes to {html.escape(layout_text)}. "
                    f"{plan.in_place} others are there already.<br><br>Nothing has been moved yet. Files are only renamed, "
                    "never copied, overwritten or deleted, and if anything fails all of it is undone.")
        layout.addWidget(rich_label(head))
        self.affected = rich_label(
            f"<b>{len(configs)} config{'s' if len(configs) != 1 else ''} will be updated</b> with the new paths: "
            f"{html.escape(', '.join(sorted(configs, key=str.lower)))}." if configs else "No config names any of these files, so none has to change.")
        self.affected.setVisible(bool(movable))
        layout.addWidget(self.affected)
        self.tree = _tree(["Model", "Now", "Then"], self)
        self.tree.setVisible(bool(plan.models))
        for m in plan.models:
            self._add(m)
        for i, width in enumerate((280, 440)):
            self.tree.setColumnWidth(i, width)
        self.tree.itemChanged.connect(lambda *_: self._count())
        layout.addWidget(self.tree, 1)
        if plan.notes:
            layout.addWidget(rich_label("<br>".join(f"• {html.escape(n)}" for n in plan.notes)))
        self.buttons = QDialogButtonBox(QDialogButtonBox.Cancel if plan.models else QDialogButtonBox.Close)
        self.go = self.buttons.addButton("Move", QDialogButtonBox.AcceptRole)
        self.go.setVisible(bool(plan.models))
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self._count()
        if plan.models:
            self.resize(1200, 640)
        else:  # a message: as large as its text
            self.setMinimumWidth(MESSAGE_WIDTH)
            self.resize(MESSAGE_WIDTH, layout.totalHeightForWidth(MESSAGE_WIDTH))

    def _short(self, path) -> str:
        """The path within the models folder, or whole when it is elsewhere."""
        path = Path(path)
        return str(path.relative_to(self.plan.folder)) if path.is_relative_to(self.plan.folder) else str(path)

    def _add(self, m: ModelPlan) -> None:
        quant = "" if not m.quant or m.quant.lower() in m.name.lower() else f" ({m.quant})"
        top = QTreeWidgetItem(self.tree, [f"{m.name}{quant}"])
        top.setData(0, Qt.UserRole, m.key)
        if m.problem:
            top.setIcon(0, status_dots.icon("warn"))
            top.setText(1, f"stays where it is: {m.problem}")
            top.setToolTip(1, m.problem)
            top.setFirstColumnSpanned(False)
        else:
            top.setFlags(top.flags() | Qt.ItemIsUserCheckable)
            top.setCheckState(0, Qt.Checked)
        for mv in m.moves:
            row = QTreeWidgetItem(top, [mv.what, self._short(mv.src), self._short(mv.dst)])
            row.setToolTip(1, str(mv.src))
            row.setToolTip(2, str(mv.dst))
        for old, new in m.renames.items():
            QTreeWidgetItem(top, ["name in llama-server", old, new])
        for name, paths in m.configs.items():
            row = QTreeWidgetItem(top, [f"config {name}", f"{len(paths)} path{'s' if len(paths) != 1 else ''} change"])
            for old, new in paths:
                child = QTreeWidgetItem(row, ["", self._short(old), self._short(new)])
                child.setToolTip(1, old)
                child.setToolTip(2, new)
        top.setExpanded(not m.problem)

    def chosen(self) -> list[str]:
        """The models to move (ModelPlan.key)."""
        tops = [self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount())]
        return [t.data(0, Qt.UserRole) for t in tops if t.checkState(0) == Qt.Checked and t.flags() & Qt.ItemIsUserCheckable]

    def _count(self) -> None:
        n = len(self.chosen())
        self.go.setText(f"Move {n} model{'s' if n != 1 else ''}")
        self.go.setEnabled(n > 0)


# ----- a new config -------------------------------------------------------------------------------------


class NewConfigDialog(QDialog):
    def __init__(self, model: str, options: NewConfigOptions, source: str = "", parent=None):
        """`source`: start from a copy of this config."""
        super().__init__(parent)
        self.options = options
        self.setWindowTitle("New config")
        self.resize(640, 0)
        self._typed = False  # the user gave it a name of their own

        self.from_template = QRadioButton("From a template")
        self.from_config = QRadioButton("Copy an existing config")
        group = QButtonGroup(self)
        group.addButton(self.from_template)
        group.addButton(self.from_config)
        self.template = QComboBox()
        for t in options.templates:
            self.template.addItem(t.title, t)
        self.about = rich_label("")
        self.about.setAlignment(Qt.AlignTop)
        self.config = QComboBox()
        self.config.addItems(options.configs)
        self.name = QLineEdit()
        self.name.setToolTip("What the config is called in its tool: requests name it to use this config.")

        form = QFormLayout()
        form.addRow(self.from_template)
        form.addRow("    Template:", self.template)
        form.addRow("", self.about)
        form.addRow(self.from_config)
        form.addRow("    Config:", self.config)
        form.addRow("Name:", self.name)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        self.create = self.buttons.addButton("Create config", QDialogButtonBox.AcceptRole)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.setSizeConstraint(QLayout.SetNoConstraint)  # _fit() does it, for the width there is
        self.setMinimumWidth(480)
        layout.addWidget(rich_label(f"A config for <b>{html.escape(model)}</b>. A model can have several: say, a short context with more "
                                  "experts in VRAM, and a long one with fewer."))
        layout.addLayout(form)
        layout.addStretch(1)
        layout.addWidget(self.buttons)

        self.from_template.setEnabled(bool(options.templates))
        self.from_config.setEnabled(bool(options.configs))
        copy = bool(options.configs) and (bool(source) or not options.templates)
        (self.from_config if copy else self.from_template).setChecked(True)
        if source:
            self.config.setCurrentText(source)
        self.from_config.toggled.connect(self._changed)
        self.template.currentIndexChanged.connect(self._changed)
        self.name.textEdited.connect(self._name_typed)
        self._changed()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.layout().activate()  # the widths are final now
        self._fit()
        self.resize(self.width(), self.minimumHeight())

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._fit()

    def _fit(self) -> None:
        """Room for the longest description, whichever is chosen: a dialog does not make room for text
        that wraps by itself."""
        texts = [self.options.problem] if self.options.problem else [t.text for t in self.options.templates]
        shown, width, heights = self.about.text(), max(100, self.about.width()), []
        for text in texts:  # measured by the label itself: rich text is laid out taller than plain text
            self.about.setText(html.escape(text))
            heights.append(self.about.heightForWidth(width))
        self.about.setText(shown)
        self.about.setFixedHeight(max(heights, default=0))
        self.setMinimumHeight(0)
        self.layout().activate()  # measured anew, not with the height the label needed before
        self.setMinimumHeight(self.layout().totalHeightForWidth(self.width()))

    def _name_typed(self) -> None:
        self._typed = True
        self._update()

    def _changed(self) -> None:
        copy = self.from_config.isChecked()
        self.template.setEnabled(not copy and bool(self.options.templates))
        self.config.setEnabled(copy)
        t = self.template.currentData()
        self.about.setText(html.escape(self.options.problem or (t.text if t is not None else "")))
        if not self._typed:
            self.name.setText(self.options.copy_name if copy or t is None else t.name)
        self._update()

    def _update(self) -> None:
        possible = bool(self.options.configs) if self.from_config.isChecked() else bool(self.options.templates)
        self.create.setEnabled(possible and bool(self.name.text().strip()))

    def chosen(self) -> tuple[str, str, str]:
        """(name, template, config to copy); one of the last two is ""."""
        if self.from_config.isChecked():
            return self.name.text().strip(), "", self.config.currentText()
        return self.name.text().strip(), self.template.currentData().id, ""


# ----- comparing a version --------------------------------------------------------------------------------


class CompareDialog(QDialog):
    def __init__(self, name: str, when: str, differences: list[Change], parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"{name}: compare with the version of {when}")
        self.resize(860, 420)
        layout = QVBoxLayout(self)
        n, title = len(differences), html.escape(name)
        layout.addWidget(rich_label(f"{n} setting{'s' if n != 1 else ''} of <b>{title}</b> differ{'s' if n == 1 else ''} from "
                                  f"the version of {when}." if n else
                                  f"<b>{title}</b> is as it was on {when}."))
        self.table = _tree(["Setting", f"Version of {when}", "Now"], self)
        self.table.setRootIsDecorated(False)
        for c in differences:
            row = QTreeWidgetItem(self.table, [c.key, *(shown(v) for v in (c.before, c.after))])
            for col, value in ((1, c.before), (2, c.after)):
                row.setToolTip(col, shown(value))
                if value is None:
                    row.setForeground(col, self.palette().placeholderText())
        for i, width in enumerate((240, 290)):
            self.table.setColumnWidth(i, width)
        layout.addWidget(self.table, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)


def shown(value: str | None) -> str:
    """A setting's value as text: a switch without a value reads "on"."""
    return NOT_SET if value is None else "on" if value == SWITCH else value


def change_text(c: Change) -> str:
    """"ctx-size 32768 → 65536", "+ --vram-pool", "− --kv q8_0"."""
    if c.before is None:
        return f"+ {c.key}" + ("" if shown(c.after) == "on" else f" {shown(c.after)}")
    if c.after is None:
        return f"− {c.key}" + ("" if shown(c.before) == "on" else f" {shown(c.before)}")
    return f"{c.key} {shown(c.before)} → {shown(c.after)}"
