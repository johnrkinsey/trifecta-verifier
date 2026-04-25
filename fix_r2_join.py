"""
Fix the TypeError crash on line 748 of trifecta_v4_2.py.

The original line does:
    log("R2", f"Sources: {', '.join(r2.get('sources_consulted', []))}")

which crashes when sources_consulted contains dicts instead of strings.

The patched version tolerates either shape: plain strings pass through,
dicts get a sensible text representation.

Run once:
    python3 fix_r2_join.py
"""

from pathlib import Path
import sys

PATH = Path("trifecta_v4_2.py")

OLD = "log(\"R2\", f\"Sources: {', '.join(r2.get('sources_consulted', []))}\")"

NEW = (
    "log(\"R2\", f\"Sources: \" + \", \".join("
    "str(s) if not isinstance(s, dict) "
    "else s.get('type', s.get('key_fact', str(s))) "
    "for s in r2.get('sources_consulted', [])))"
)


def main():
    if not PATH.exists():
        print(f"ERROR: {PATH} not found in current directory", file=sys.stderr)
        sys.exit(1)

    src = PATH.read_text()

    if OLD not in src:
        print("ERROR: could not find the original line to patch.", file=sys.stderr)
        print("Line 748 currently reads:", file=sys.stderr)
        lines = src.splitlines()
        if len(lines) >= 748:
            print(f"  {lines[747]!r}", file=sys.stderr)
        print("\nExpected:", file=sys.stderr)
        print(f"  {OLD!r}", file=sys.stderr)
        sys.exit(2)

    if NEW.split("(")[1][:30] in src:
        print("Already patched. No changes needed.")
        return

    patched = src.replace(OLD, NEW)
    PATH.write_text(patched)
    print("Patched trifecta_v4_2.py line 748 — .join() now handles dict items.")


if __name__ == "__main__":
    main()
