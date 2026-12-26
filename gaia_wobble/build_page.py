"""Bundle web/ into a single HTML file at dist/index.html."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def bundle(web):
    """Return index.html with its local stylesheets and scripts inlined."""
    html = (web / "index.html").read_text()
    html = re.sub(
        r'<link rel="stylesheet" href="([^"]+)"\s*/?>',
        lambda m: "<style>" + (web / m[1]).read_text() + "</style>",
        html,
    )
    return re.sub(
        r'<script src="([^"]+)"></script>',
        lambda m: "<script>" + (web / m[1]).read_text() + "</script>",
        html,
    )


def main():
    out = ROOT / "dist" / "index.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(bundle(ROOT / "web"))
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
