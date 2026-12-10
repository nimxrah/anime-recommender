"""
Run this in your project folder BEFORE uploading to GitHub:

    python check_deploy.py

It checks that every file the online app needs is there, that no file is too big for GitHub,
and that no secret key got saved inside a file by accident.
"""
import os
import re

NEED = [
    "app.py", "common.py", "recs.py", "engine.py", "requirements.txt",
    os.path.join("graph_component", "index.html"),
    "catalog.csv", "embeddings_v2.npy", "cf_data.npz",
]
BROWSER_LIMIT_MB = 25      # GitHub's website upload limit per file
GIT_LIMIT_MB = 100         # GitHub's limit per file when you use git
SKIP_DIRS = {".venv", "venv", "__pycache__", ".git", "node_modules"}
KEY_PATTERNS = [r"gsk_[A-Za-z0-9]{20,}", r"(?i)api[_-]?key\s*=\s*['\"][A-Za-z0-9_\-]{20,}['\"]"]
TEXT_EXT = (".py", ".txt", ".toml", ".json", ".md", ".html", ".cfg", ".env")

problems, warnings = 0, 0
print("Files the online app needs:")
total = 0.0
for f in NEED:
    if not os.path.exists(f):
        print(f"  MISSING  {f}")
        problems += 1
        continue
    mb = os.path.getsize(f) / 1e6
    total += mb
    note = ""
    if mb > GIT_LIMIT_MB:
        note, problems = "  <-- too big for GitHub even with git", problems + 1
    elif mb > BROWSER_LIMIT_MB:
        note, warnings = "  <-- too big for the GitHub website upload, use git instead", warnings + 1
    print(f"  ok       {f}  ({mb:.1f} MB){note}")
print(f"  total about {total:.0f} MB")

print("\nRequirements file:")
if os.path.exists("requirements.txt"):
    req = open("requirements.txt").read().lower()
    for lib in ["streamlit", "pandas", "numpy", "requests", "fastembed"]:
        if lib in req:
            print(f"  ok       {lib}")
        else:
            print(f"  MISSING  {lib}")
            problems += 1

print("\n.gitignore:")
if os.path.exists(".gitignore"):
    ignored = [l.strip() for l in open(".gitignore") if l.strip() and not l.startswith("#")]
    for f in ["catalog.csv", "embeddings_v2.npy", "cf_data.npz", "graph_component", "recs.py", "engine.py"]:
        if f in ignored:
            print(f"  PROBLEM  .gitignore hides {f}, so it would NOT be uploaded")
            problems += 1
    print("  checked")
else:
    print("  none found (fine if you upload through the GitHub website)")

print("\nLooking for secret keys inside your files:")
found = False
for root, dirs, files in os.walk("."):
    dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
    for name in files:
        if not name.endswith(TEXT_EXT):
            continue
        path = os.path.join(root, name)
        try:
            text = open(path, encoding="utf-8", errors="ignore").read()
        except OSError:
            continue
        if any(re.search(p, text) for p in KEY_PATTERNS):
            print(f"  WARNING  something that looks like a secret key is in {path}")
            found, warnings = True, warnings + 1
if not found:
    print("  none found")

print()
if problems:
    print(f"{problems} problem(s) to fix before uploading.")
elif warnings:
    print(f"No blocking problems, but {warnings} warning(s) above. Read them first.")
else:
    print("All good. You can upload.")
