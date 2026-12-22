import sys

# Windows consoles default to cp1252; ₹ and arrows would crash print(). Runs on any `import app.*`.
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")
