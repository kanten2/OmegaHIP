"""Format standalone English and Japanese notes for one GitHub Release."""
import argparse
from pathlib import Path
import re


def section(text, japanese):
    # ZIP and repository notes use local paths. Releases need tag-pinned images.
    version = re.search(r"^# OmegaHIP (v[0-9.]+) ", text, re.M)
    if version:
        base = "https://github.com/kanten2/OmegaHIP/raw/refs/tags/" + version[1] + "/docs/images/"
        text = text.replace("](../../docs/images/", "](" + base)
    lines = text.strip().splitlines()
    if lines and lines[0].startswith("# OmegaHIP "):
        lines.pop(0)
    if japanese and lines and lines[0] == "## 日本語":
        return text.strip()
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
        elif japanese and re.match(r"^#{2,5} ", line):
            line = "#" + line
        result.append(line)
    if fence:
        raise ValueError("Unclosed Markdown fence")
    body = "\n".join(result).strip()
    if not body:
        raise ValueError("Missing release notes")
    return ("## 日本語\n\n" if japanese else "") + body


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path("dist"))
    folder = parser.parse_args().directory
    notes = [section((folder / name).read_text(encoding="utf-8-sig"), ja)
             for name, ja in [("RELEASE_NOTES.md", False), ("RELEASE_NOTES.ja.md", True)]]
    body = "\n\n---\n\n".join(notes) + "\n"
    if re.search(r"(?m)^#\s|^#+\s+OmegaHIP\s+v\d", body) or body.count("## 日本語\n") != 1:
        raise ValueError("Unexpected product or language heading")
    (folder / "GITHUB_RELEASE.md").write_bytes(body.encode())
