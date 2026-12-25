"""Build an English GitHub release with collapsed translations."""
import argparse
from pathlib import Path
import re

LANGUAGES = (
    ("", "English"),
    ("ja", "日本語"),
    ("zh-Hans", "简体中文"),
    ("zh-Hant", "繁體中文"),
    ("ko", "한국어"),
    ("es", "Español"),
    ("pt-BR", "Português (Brasil)"),
    ("de", "Deutsch"),
    ("fr", "Français"),
    ("en-AU", "English (Australia)"),
)


def note_name(locale):
    return "RELEASE_NOTES" + ("." + locale if locale else "") + ".md"


def section(text, collapsed):
    # ZIP and repository notes use local paths. Releases need tag-pinned images.
    version = re.search(r"^# OmegaHIP (v[0-9.]+) ", text, re.M)
    if version:
        base = "https://github.com/kanten2/OmegaHIP/raw/refs/tags/" + version[1] + "/docs/images/"
        text = text.replace("](../../docs/images/", "](" + base)
    lines = text.strip().splitlines()
    if lines and lines[0].startswith("# OmegaHIP "):
        lines.pop(0)
    result = []
    fence = None
    for line in lines:
        if fence:
            if re.fullmatch(r" {0,3}" + re.escape(fence[0]) + "{%d,} *" % len(fence), line):
                fence = None
        elif match := re.match(r" {0,3}(`{3,}|~{3,})", line):
            fence = match[1]
        elif re.match(r"^#\s|^#+\s+OmegaHIP\s+v\d", line):
            raise ValueError(f"Duplicate release heading: {line}")
        elif collapsed and re.match(r"^#{2,5} ", line):
            line = "#" + line
        result.append(line)
    if fence:
        raise ValueError("Unclosed Markdown fence")
    body = "\n".join(result).strip()
    if not body:
        raise ValueError("Missing release notes")
    return body


def render(folder):
    sections = []
    version = None
    for locale, label in LANGUAGES:
        name = note_name(locale)
        text = (folder / name).read_text(encoding="utf-8-sig")
        title = re.match(r"^# OmegaHIP (v[0-9.]+) ", text)
        if not title or (version and version != title[1]):
            raise ValueError(f"Missing or inconsistent version in {name}")
        version = title[1]
        body = section(text, bool(locale))
        if locale:
            body = (f"<details>\n<summary>{label}</summary>\n\n"
                    f"## {label}\n\n{body}\n\n</details>")
        sections.append(body)
    return "\n\n---\n\n".join(sections) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path("dist"))
    folder = parser.parse_args().directory
    (folder / "GITHUB_RELEASE.md").write_bytes(render(folder).encode())
