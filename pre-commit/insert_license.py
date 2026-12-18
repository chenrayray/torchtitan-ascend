# SPDX-License-Identifier: BSD-3-Clause
"""Check Python license headers and add SPDX only to unmarked files."""

import re
import sys
import tokenize
from io import StringIO
from pathlib import Path

HEADER = "# SPDX-License-Identifier: BSD-3-Clause\n"
SPDX = re.compile(r"^\s*#\s*SPDX-License-Identifier:[ \t]*(.*)$", re.MULTILINE)
ATTRIBUTION = re.compile(
    r"copyright|\u00a9|all rights reserved|licen[cs]e|SPDX-|\bBSD\b|"
    r"(?:adapted|copied|derived|ported) from",
    re.IGNORECASE,
)


def read_header(text: str) -> str:
    """Collect leading comments and the module docstring, ignoring code literals."""
    parts = []
    for token in tokenize.generate_tokens(StringIO(text).readline):
        if token.type == tokenize.NL:
            continue
        if token.type in (tokenize.COMMENT, tokenize.STRING):
            parts.append(token.string)
        if token.type != tokenize.COMMENT:
            break
    return "\n".join(parts)


def header_error(header: str, expressions: list[str]) -> str | None:
    if len(expressions) != 1 or not expressions[0].strip():
        return "Use a single non-empty SPDX-License-Identifier expression"
    if expressions[0].strip() != "BSD-3-Clause":
        return "Expected BSD-3-Clause. Review third-party terms before changing SPDX"
    if "LICENSE-BSD-3-Clause" in header:
        return "Refer to LICENSE in the repository root for the BSD terms"
    if re.search(
        r"Apache(?: License|-2\.0)|apache\.org/licenses/", header, re.IGNORECASE
    ):
        return "Review the Apache notice before declaring BSD-3-Clause"
    return None


def main() -> int:
    """Report conflicting notices without changing the original file."""
    failed = False
    for filename in sys.argv[1:]:
        path = Path(filename)
        text = path.read_text(encoding="utf-8")
        header = read_header(text)
        expressions = SPDX.findall(header)
        if expressions:
            error = header_error(header, expressions)
            if error:
                print(f"{filename}: {error}")
                failed = True
            continue
        # Attribution can also appear in a module docstring or next to a snippet.
        if ATTRIBUTION.search(text):
            print(
                f"{filename}: Review attribution and add SPDX-License-Identifier manually"
            )
            failed = True
            continue
        lines = text.splitlines(keepends=True)
        index = int(bool(lines and lines[0].startswith("#!")))
        for position, line in enumerate(lines[:2]):
            if re.match(r"^[ \t\f]*#.*?coding[:=][ \t]*[-\w.]+", line):
                index = position + 1
        lines.insert(index, HEADER)
        path.write_text("".join(lines), encoding="utf-8")
        print(f"Added SPDX header: {filename}")
        failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
