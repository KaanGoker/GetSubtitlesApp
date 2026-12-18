"""The license files: GitHub reads LICENSE as plain MIT, the third-party notices sit beside it,
and every place that ships the app carries both."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
FILES = ("LICENSE", "THIRD_PARTY_NOTICES.md")


def read(name):
    return (ROOT / name).read_text(encoding="utf-8")


def test_license_is_the_plain_mit_text():
    text = read("LICENSE")
    assert text.startswith("MIT License\n")
    assert "Copyright (c) 2025, Kaan Goker\n" in text
    assert "Permission is hereby granted, free of charge" in text
    assert text.rstrip().endswith("SOFTWARE.")
    assert "Third-Party" not in text
    assert "faster-whisper" not in text
    assert not (ROOT / "LICENSE.md").exists()


def test_third_party_notices_hold_the_rest():
    text = read("THIRD_PARTY_NOTICES.md")
    for part in ("faster-whisper", "Guillaume Klein", "OpenAI Whisper", "Copyright (c) 2022, OpenAI",
                 "SIL Open Font License", "app/static/fonts/OFL.txt"):
        assert part in text
    assert "Kaan Goker" not in text


def test_readme_points_to_both_files():
    text = read("README.md")
    assert "](LICENSE)" in text
    assert "](THIRD_PARTY_NOTICES.md)" in text
    assert "LICENSE.md" not in text
    assert "actions/workflows/tests.yml/badge.svg" in text


def test_build_puts_both_files_in_the_app():
    text = read("build.py")
    for name in FILES:
        assert f"ROOT / '{name}'" in text


def test_release_archives_carry_both_files():
    workflow = yaml.safe_load(read(".github/workflows/release.yml"))
    steps = workflow["jobs"]["build"]["steps"]
    pack = "\n".join(s.get("run", "") for s in steps if s.get("name", "").startswith(("Pack", "License")))
    for name in FILES:
        assert name in pack


def test_docker_images_carry_both_files():
    for dockerfile in ("Dockerfile", "Dockerfile.hf"):
        text = read(dockerfile)
        assert "COPY LICENSE THIRD_PARTY_NOTICES.md ./" in text, dockerfile
    ignored = read(".dockerignore").split()
    for name in FILES:
        assert name not in ignored
