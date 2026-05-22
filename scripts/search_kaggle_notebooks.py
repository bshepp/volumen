"""Search Kaggle for notebooks from each team and download them."""
import sys
import os
import subprocess
sys.stdout.reconfigure(encoding='utf-8')

KAGGLE = r"C:\Users\Snarf\AppData\Roaming\Python\Python313\Scripts\kaggle.exe"
NOTEBOOK_DIR = "docs/writeups/notebooks"

# Teams we need to find notebooks for, with known/guessed Kaggle usernames
# Format: (rank, team_name, [possible_usernames])
TEAMS_TO_SEARCH = [
    (1,   "Vesuvius Team",           ["pgeiger"]),
    (4,   "Starry",                  ["shtljw"]),
    (5,   "Dieter",                  ["christofhenkel"]),
    (6,   "#hui",                    []),
    (7,   "DECEM",                   []),
    (8,   "lingyundev",              ["lingyundev"]),
    (11,  "Aindriu",                 ["andtem2000"]),
    (12,  "E. Honda.",               []),
    (24,  "Soot-Sayers",             ["frlemarchand"]),
    (25,  "less submissions",        []),
    (27,  "SilkRoad",                []),
    (35,  "Suzuki Taichi",           []),
    (43,  "lucky is all you need",   []),
    (86,  "CPMP",                    ["cpmpml"]),
    (88,  "let's Seeee",             []),
    (110, "Jaiaaryan",               ["jaiaaryan"]),
    (113, "Pradeep R",               []),
    (114, "Tao Li",                  ["tonyai007"]),
    (117, "Chris Deotte",            ["cdeotte"]),
    (123, "Osman Bayram",            ["osman0"]),
    (199, "Eng Adam Al mohammedi",   ["engadamalmohammedi"]),
]

def search_user_notebooks(username):
    """Search for a user's notebooks in the vesuvius competition."""
    try:
        result = subprocess.run(
            [KAGGLE, "kernels", "list", "--user", username, "--page-size", "20"],
            capture_output=True, text=True, timeout=30, encoding='utf-8'
        )
        if result.returncode == 0:
            lines = result.stdout.strip().split('\n')
            vesuvius = [l for l in lines if 'vesuvius' in l.lower() or 'surface' in l.lower() or 'scroll' in l.lower()]
            return vesuvius, lines
        return [], []
    except Exception as e:
        print(f"    Error searching {username}: {e}")
        return [], []


def pull_notebook(ref, dest_dir):
    """Pull a notebook from Kaggle."""
    os.makedirs(dest_dir, exist_ok=True)
    try:
        result = subprocess.run(
            [KAGGLE, "kernels", "pull", ref, "-p", dest_dir],
            capture_output=True, text=True, timeout=60, encoding='utf-8'
        )
        if result.returncode == 0:
            return True, result.stdout.strip()
        else:
            return False, result.stderr.strip()
    except Exception as e:
        return False, str(e)


def main():
    found = {}

    for rank, team, usernames in TEAMS_TO_SEARCH:
        print(f"\n{'='*50}")
        print(f"Rank {rank}: {team}")

        if not usernames:
            print(f"  No known usernames, skipping notebook search")
            continue

        for username in usernames:
            print(f"  Searching user: {username}")
            vesuvius_notebooks, all_notebooks = search_user_notebooks(username)

            if vesuvius_notebooks:
                print(f"  Found {len(vesuvius_notebooks)} relevant notebook(s):")
                for nb in vesuvius_notebooks:
                    print(f"    {nb.strip()}")
                    # Extract the ref (first column)
                    parts = nb.strip().split()
                    if parts:
                        ref = parts[0]
                        dest = f"{NOTEBOOK_DIR}/rank-{rank}-{username}"
                        ok, msg = pull_notebook(ref, dest)
                        if ok:
                            print(f"    -> Downloaded to {dest}")
                            found[rank] = (username, ref, dest)
                        else:
                            print(f"    -> Failed: {msg}")
            else:
                print(f"  No vesuvius-related notebooks found")
                if all_notebooks and len(all_notebooks) > 2:
                    print(f"  (Has {len(all_notebooks)-2} total notebooks)")

    print(f"\n{'='*50}")
    print(f"SUMMARY: Downloaded notebooks for {len(found)} teams")
    for rank, (username, ref, dest) in sorted(found.items()):
        print(f"  Rank {rank}: {ref} -> {dest}")


if __name__ == "__main__":
    main()
