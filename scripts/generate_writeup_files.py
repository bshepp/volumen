"""Generate writeup markdown files and companion asset folders for all placements."""
import json
import os
from pathlib import Path

BASE_DIR = Path("docs/writeups")
COMP_URL = "https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection"

# Ordered list: (file_prefix, rank, extra_author_info)
# extra_author_info adds known Kaggle usernames / writeup authors beyond the team name
ENTRIES = [
    ("01-1st-place",   1,   "PaulG (pgeiger)"),
    ("02-2nd-place",   2,   "Marius Heuser (mariusheuser)"),
    ("03-3rd-place",   3,   "Arunodhayan (arunodhayan)"),
    ("04-4th-place",   4,   "Starry (shtljw)"),
    ("05-5th-place",   5,   "Dieter / Christof Henkel (christofhenkel)"),
    ("06-6th-place",   6,   None),
    ("07-7th-place",   7,   None),
    ("08-8th-place",   8,   None),
    ("09-9th-place",   9,   "tingyi (chengtingyi)"),
    ("10-10th-place",  10,  "Tom (tom99763)"),
    ("11-11th-place",  11,  "Aindriu (andtem2000)"),
    ("12-12th-place",  12,  None),
    ("13-18th-place",  18,  "suguuuuu (sugupoko)"),
    ("14-24th-place",  24,  "Francois Lemarchand (frlemarchand)"),
    ("15-25th-place",  25,  None),
    ("16-27th-place",  27,  None),
    ("17-35th-place",  35,  None),
    ("18-43rd-place",  43,  None),
    ("19-86th-place",  86,  None),
    ("20-88th-place",  88,  None),
    ("21-110th-place", 110, None),
    ("22-113th-place", 113, None),
    ("23-114th-place", 114, None),
    ("24-117th-place", 117, "Chris Deotte (cdeotte)"),
    ("25-123rd-place", 123, None),
    ("26-199th-place", 199, None),
]

KNOWN_WRITEUP_URLS = {
    1:   f"{COMP_URL}/writeups/1st-place-solution-for-the-vesuvius-challenge-su",
    2:   f"{COMP_URL}/writeups/2nd-place-solution-vesuvius-challenge-a-postproc",
    3:   f"{COMP_URL}/writeups/quick-preview-of-the-3rd-place",
    4:   f"{COMP_URL}/writeups/4-th-place-solution",
    5:   f"{COMP_URL}/writeups/5th-place-solution",
    9:   f"{COMP_URL}/writeups/9th-place-solution",
    10:  f"{COMP_URL}/writeups/10th-place-solution",
    11:  f"{COMP_URL}/writeups/11th-place",
    18:  f"{COMP_URL}/writeups/18th-median-filter-x-7-post-processing-is-very-s",
    24:  f"{COMP_URL}/writeups/24th-place-solution",
    117: f"{COMP_URL}/writeups/bronze-medal-chatgpt-vibe-coding",
}

KNOWN_NOTEBOOKS = {
    2:  "notebooks/2nd-place-MariusHeuser/interference-with-global-interpolation.ipynb",
    3:  "notebooks/3rd-place-Arunodhayan/nnunet-1-rot-tta-ensemble-cascade-no-fillin-0522f9.ipynb",
    9:  "notebooks/9th-place-tingyi/nnu-net-predict.ipynb",
    10: "notebooks/10th-place-Tom/writeup-exp-with-various-post-proc-5-stages.ipynb",
}


def ordinal(n):
    if 11 <= (n % 100) <= 13:
        return f"{n}th"
    return f"{n}{['th','st','nd','rd','th','th','th','th','th','th'][n % 10]}"


def generate_md(prefix, rank, extra_author, team, score):
    ord_rank = ordinal(rank)
    writeup_url = KNOWN_WRITEUP_URLS.get(rank)
    notebook_path = KNOWN_NOTEBOOKS.get(rank)

    author_line = f"**Author(s):** {extra_author}" if extra_author else "**Author(s):** <!-- TODO: add Kaggle username -->"
    if writeup_url:
        url_line = f"**Writeup:** [{ord_rank} Place Solution]({writeup_url})"
    else:
        url_line = f"**Writeup:** <!-- TODO: paste Kaggle writeup URL -->"

    notebook_line = ""
    if notebook_path:
        notebook_line = f"\n**Notebook:** [{os.path.basename(notebook_path)}]({notebook_path})"

    content = f"""# {ord_rank} Place Solution — {team}

| Field | Value |
|-------|-------|
| **Placement** | {ord_rank} |
| **Team** | {team} |
| **Private Score** | {score} |
| **Gap to 1st** | {float(ENTRIES[0][1] and '0.627') - float(score):.3f} |

{author_line}
{url_line}{notebook_line}
**Assets:** [{prefix}/](./{prefix}/) (images, diagrams)

---

## Summary

<!-- Paste the writeup text below this line -->



---

## Architecture

<!-- Model architecture, backbone, input size, patch strategy, etc. -->

- **Model:**
- **Backbone:**
- **Input size / patch size:**
- **Pre-training:**

## Training Details

<!-- Loss functions, optimizer, LR schedule, augmentations, epochs, hardware -->

- **Loss function:**
- **Optimizer:**
- **Learning rate / schedule:**
- **Augmentations:**
- **Epochs:**
- **Hardware:**
- **Training time:**

## Post-Processing

<!-- Post-processing pipeline: filtering, morphology, hole filling, median filter, etc. -->



## Key Takeaways

<!-- What can we adopt? What's novel? What explains their score vs ours? -->

1.
2.
3.

## Code Links

<!-- Links to notebooks, GitHub repos, Kaggle kernels -->

| Source | Link |
|--------|------|
"""

    if writeup_url:
        content += f"| Kaggle Writeup | [{ord_rank} Place]({writeup_url}) |\n"
    if notebook_path:
        content += f"| Kaggle Notebook | [{os.path.basename(notebook_path)}]({notebook_path}) |\n"
    content += "| GitHub | <!-- TODO: add if found --> |\n"

    return content


def main():
    with open(BASE_DIR / "leaderboard.json", encoding="utf-8") as f:
        lb = json.load(f)

    created = 0
    for prefix, rank, extra_author in ENTRIES:
        rank_str = str(rank)
        entry = lb.get(rank_str, {})
        team = entry.get("team", "???")
        score = entry.get("score", "???")

        # Create .md file
        md_path = BASE_DIR / f"{prefix}.md"
        content = generate_md(prefix, rank, extra_author, team, score)
        md_path.write_text(content, encoding="utf-8")

        # Create companion asset folder
        asset_dir = BASE_DIR / prefix
        asset_dir.mkdir(parents=True, exist_ok=True)
        gitkeep = asset_dir / ".gitkeep"
        if not gitkeep.exists():
            gitkeep.touch()

        created += 1
        print(f"  Created: {md_path} + {asset_dir}/")

    print(f"\n{created} writeup files and folders created.")


if __name__ == "__main__":
    main()
