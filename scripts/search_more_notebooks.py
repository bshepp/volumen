"""Search for more team notebooks on Kaggle."""
import sys
import subprocess
sys.stdout.reconfigure(encoding='utf-8')

KAGGLE = r"C:\Users\Snarf\AppData\Roaming\Python\Python313\Scripts\kaggle.exe"

searches = [
    ("hui", "#hui"),
    ("lingyundev", "lingyundev"),
    ("honda", "E. Honda"),
    ("SilkRoad", "SilkRoad"),
    ("Suzuki", "Suzuki Taichi"),
    ("lucky", "lucky is all you need"),
    ("osman", "Osman Bayram"),
    ("Pradeep", "Pradeep R"),
    ("Jaiaaryan", "Jaiaaryan"),
    ("adam mohammedi", "Eng Adam"),
    ("Seeee", "let's Seeee"),
    ("CPMP", "CPMP"),
    ("Aindriu", "Aindriu"),
    ("Starry", "Starry"),
    ("Francois", "Francois Lemarchand"),
]

for term, label in searches:
    result = subprocess.run(
        [KAGGLE, "kernels", "list", "--competition", "vesuvius-challenge-surface-detection",
         "--search", term, "--page-size", "5"],
        capture_output=True, text=True, timeout=30, errors="replace"
    )
    out = result.stdout.strip()
    lines = out.split("\n") if out else []
    if len(lines) > 2:
        print(f"=== {label} ({term}) ===")
        print(out)
        print()
