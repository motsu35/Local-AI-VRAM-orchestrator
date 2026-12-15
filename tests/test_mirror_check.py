""".forgejo/mirror_check.py, the gate before main is mirrored to the public repository: run on
throwaway git repositories. Fake credentials are put together at run time, so this file never
holds anything the check itself would flag."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / ".forgejo" / "mirror_check.py"
_spec = importlib.util.spec_from_file_location("mirror_check", SCRIPT)
mirror_check = importlib.util.module_from_spec(_spec)
sys.modules["mirror_check"] = mirror_check  # dataclasses look the module up while it loads
_spec.loader.exec_module(mirror_check)

DENYLIST = "# internal names\ninternal\\.example\\.invalid\n\nsecret-model-[0-9]+\n"
PUBLIC_EMAIL = "dev@users.noreply.example.invalid"
FAKE_TOKEN = "gh" + "p_" + "A1b2C3d4" * 5


class Git:
    """A repository in a temporary folder, with no global or system git config."""

    def __init__(self, path: Path):
        self.path = path
        path.mkdir()
        self.env = {
            **os.environ,
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_AUTHOR_NAME": "dev",
            "GIT_COMMITTER_NAME": "dev",
        }
        self.run("init", "-q", "-b", "main")

    def run(self, *args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(self.path), *args], env=self.env, check=True, capture_output=True, text=True
        ).stdout.strip()

    def commit(self, files: dict[str, str | None], message: str = "change", email: str = PUBLIC_EMAIL) -> str:
        for name, content in files.items():
            target = self.path / name
            if content is None:
                self.run("rm", "-q", name)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content)
            self.run("add", name)
        self.env.update(GIT_AUTHOR_EMAIL=email, GIT_COMMITTER_EMAIL=email)
        self.run("commit", "-q", "--allow-empty", "-m", message)
        return self.run("rev-parse", "HEAD")


@pytest.fixture
def git(tmp_path) -> Git:
    return Git(tmp_path / "repo")


def run_check(git: Git, capsys, base=None, denylist=DENYLIST, emails=""):
    argv = ["main", "--repo", str(git.path)] + (["--base", base] if base else [])
    code = mirror_check.main(argv, env={"MIRROR_DENYLIST": denylist, "MIRROR_ALLOWED_EMAILS": emails})
    out = capsys.readouterr()
    return code, out.out + out.err


def test_clean_history_passes(git, capsys):
    git.commit({"README.md": "hello\n", "src/app.py": "print('hi')\n"}, "first")
    git.commit({"src/app.py": "print('hello')\n"}, "second")
    code, out = run_check(git, capsys, emails=r".*@users\.noreply\.example\.invalid")
    assert code == 0, out
    assert "2 commits" in out


def test_denied_text_in_a_deleted_file_fails_without_repeating_it(git, capsys):
    git.commit({"notes.txt": "line one\nserver at build.internal.example.invalid:2222\n"})
    git.commit({"notes.txt": None}, "remove notes")
    code, out = run_check(git, capsys)
    assert code == 1
    assert "notes.txt" in out and "line 2: matches denylist rule 1" in out
    assert "internal" not in out


def test_rule_numbers_skip_comments_and_blank_lines(git, capsys):
    git.commit({"presets.ini": "[secret-model-42]\n"})
    code, out = run_check(git, capsys)
    assert code == 1
    assert "denylist rule 2" in out and "secret-model" not in out


def test_this_machines_files_fail_even_after_removal(git, capsys):
    git.commit({"config.toml": "[general]\n", "state/app.log": "ok\n", "pkg/__pycache__/m.cpython-313.pyc": "x"})
    git.commit({"config.toml": None, "state/app.log": None, "pkg/__pycache__/m.cpython-313.pyc": None})
    code, out = run_check(git, capsys)
    assert code == 1
    assert "config.toml is this machine's own config or state" in out
    assert "state/app.log" in out and "__pycache__" in out


def test_example_files_are_allowed(git, capsys):
    git.commit({"config.example.toml": "[general]\n", "llama-presets.example.ini": "[*]\n", "docs/state.md": "x\n"})
    code, out = run_check(git, capsys)
    assert code == 0, out


def test_denied_text_in_a_commit_message(git, capsys):
    git.commit({"a.txt": "a\n"}, "Merge\n\nReviewed-on: https://git.internal.example.invalid/pulls/1")
    code, out = run_check(git, capsys)
    assert code == 1
    assert "message line 3 matches denylist rule 1" in out and "internal" not in out


def test_denied_author_email(git, capsys):
    git.commit({"a.txt": "a\n"}, email="me@internal.example.invalid")
    code, out = run_check(git, capsys)
    assert code == 1
    assert "author name or email matches denylist rule 1" in out and "internal" not in out


def test_author_email_must_be_allowed_when_a_list_is_given(git, capsys):
    git.commit({"a.txt": "a\n"}, email="me@private.example.org")
    code, out = run_check(git, capsys, emails=r".*@users\.noreply\.example\.invalid")
    assert code == 1
    assert "author email is not in MIRROR_ALLOWED_EMAILS" in out and "private.example.org" not in out


def test_credential_shapes_fail_without_repeating_them(git, capsys):
    git.commit({"settings.py": f"TOKEN = '{FAKE_TOKEN}'\n"})
    code, out = run_check(git, capsys)
    assert code == 1
    assert "settings.py" in out and "looks like a GitHub token" in out
    assert FAKE_TOKEN not in out


def test_a_denied_path_is_not_printed(git, capsys):
    git.commit({"hosts/internal.example.invalid.conf": "x\n"})
    code, out = run_check(git, capsys)
    assert code == 1
    assert "a file path matches denylist rule 1" in out and "internal" not in out


def test_commits_already_public_are_not_checked_again(git, capsys):
    git.commit({"old.txt": "see internal.example.invalid\n"}, "already on the mirror")
    public = git.commit({"old.txt": None}, "removed")
    git.commit({"new.txt": "fine\n"}, "new work")
    assert run_check(git, capsys)[0] == 1
    code, out = run_check(git, capsys, base=public)
    assert code == 0, out
    assert "1 commits" in out


def test_merge_commits_are_checked(git, capsys):
    git.commit({"a.txt": "a\n"})
    git.run("switch", "-q", "-c", "feature")
    git.commit({"b.txt": "secret-model-7\n"}, "feature work")
    git.run("switch", "-q", "main")
    git.run("merge", "-q", "--no-ff", "-m", "merge feature", "feature")
    code, out = run_check(git, capsys)
    assert code == 1 and "b.txt" in out


def test_no_denylist_refuses_to_run(git, capsys):
    git.commit({"a.txt": "a\n"})
    code, out = run_check(git, capsys, denylist="# only a comment\n\n")
    assert code == 2 and "MIRROR_DENYLIST" in out


def test_invalid_rule_names_its_line_but_not_its_text(git, capsys):
    git.commit({"a.txt": "a\n"})
    code, out = run_check(git, capsys, denylist="fine\nbroken-(internal\n")
    assert code == 2
    assert "line 2" in out and "broken" not in out


def test_unknown_revision_is_an_error_not_a_pass(git, capsys):
    git.commit({"a.txt": "a\n"})
    code, _ = run_check(git, capsys, base="no-such-ref")
    assert code == 2


def test_this_repository_passes_the_generic_rules():
    """The check's own files and every tracked path: none of them may trip the generic rules, or
    the mirror would block on itself."""
    for path in (SCRIPT, Path(__file__)):
        assert mirror_check.secrets_in(path.read_bytes()) == [], path
    tracked = subprocess.run(["git", "-C", str(REPO), "ls-files"], capture_output=True, text=True, check=True)
    flagged = [p for p in tracked.stdout.splitlines() if mirror_check.forbidden_path(p)]
    assert flagged == []
