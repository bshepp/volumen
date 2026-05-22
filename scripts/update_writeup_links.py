"""Update writeup .md files with discovered code links."""
import sys
import os
sys.stdout.reconfigure(encoding='utf-8')

BASE_DIR = "docs/writeups"
COMP_URL = "https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection"

# Map rank -> code links to add/update
CODE_LINKS = {
    1: {
        "github": "[Paul-G2/VesuviusSurfaceDetection](https://github.com/Paul-G2/VesuviusSurfaceDetection) — **Full writeup + post-processing images**",
        "github2": "[Paul-G2/ScrollSlabViewer](https://github.com/Paul-G2/ScrollSlabViewer) — 3D volume viewer",
        "kaggle_nb": "[nnunet-4-model ensemble](https://www.kaggle.com/code/tonylica/nnunet-4-model-7-5-2-1-final-submit-so-long?scriptVersionId=300373304)",
        "local_repo": "repos/VesuviusSurfaceDetection/",
        "author_update": "PaulG (pgeiger) — NOTE: Full writeup available in repos/VesuviusSurfaceDetection/README.md",
    },
    2: {
        "kaggle_nb": "[interference-with-global-interpolation](https://www.kaggle.com/code/mariusheuser/interference-with-global-interpolation)",
        "local_nb": "notebooks/2nd-place-MariusHeuser/interference-with-global-interpolation.ipynb",
    },
    3: {
        "kaggle_nb": "[nnunet-1-rot-tta-ensemble-cascade](https://www.kaggle.com/code/arunodhayan/nnunet-1-rot-tta-ensemble-cascade-no-fillin-0522f9)",
        "local_nb": "notebooks/3rd-place-Arunodhayan/nnunet-1-rot-tta-ensemble-cascade-no-fillin-0522f9.ipynb",
    },
    7: {
        "kaggle_nb": "[nnunet-notebook](https://www.kaggle.com/code/zy1343930734/nnunet-notebook)",
        "kaggle_nb2": "[nnunet-notebook-ensemble](https://www.kaggle.com/code/zy1343930734/nnunet-notebook-ensemble)",
        "local_nb": "notebooks/rank-7-DECEM/",
        "author_update": "DECEM (zy1343930734)",
    },
    9: {
        "kaggle_nb": "[nnu-net-predict](https://www.kaggle.com/code/chengtingyi/nnu-net-predict)",
        "local_nb": "notebooks/9th-place-tingyi/nnu-net-predict.ipynb",
    },
    10: {
        "github": "[tom99763/10th-place-solution](https://github.com/tom99763/10th-place-solution-Vesuvius-Challenge-Surface-Detection) — DeformNet code",
        "kaggle_nb": "[writeup-exp-with-various-post-proc-5-stages](https://www.kaggle.com/code/tom99763/writeup-exp-with-various-post-proc-5-stages)",
        "kaggle_nb2": "[complete-sequential-pipeline-6-stages](https://www.kaggle.com/code/tom99763/complete-sequential-pipeline-6-stages)",
        "local_nb": "notebooks/10th-place-Tom/",
        "local_repo": "repos/10th-place-solution-Vesuvius-Challenge-Surface-Detection/",
    },
    35: {
        "github": "[taichiiiiiiii/Vesuvius-Challenge---Surface-Detection](https://github.com/taichiiiiiiii/Vesuvius-Challenge---Surface-Detection)",
        "author_update": "Suzuki Taichi (taichiiiiiiii)",
    },
    114: {
        "kaggle_nb": "[Inference Vesuvius Surface 3D Detection Epoch X5](https://www.kaggle.com/code/tonyai007/inference-vesuvius-surface-3d-detection-epoch-x5)",
        "local_nb": "notebooks/rank-114-tonyai007/",
        "author_update": "Tao Li (tonyai007)",
    },
    117: {
        "kaggle_nb": "[bronze-medal-chatgpt-vibe-coding](https://www.kaggle.com/code/cdeotte/bronze-medal-chatgpt-vibe-coding) (403 - private)",
    },
    123: {
        "kaggle_nb": "[vesuvius-surface-train-tpu](https://www.kaggle.com/code/osman0/vesuvius-surface-train-tpu)",
        "local_nb": "notebooks/rank-123-osman0/vesuvius-surface-train-tpu.ipynb",
        "author_update": "Osman Bayram (osman0)",
    },
    199: {
        "kaggle_nb": "[VS3DD-MIXF16MGPU](https://www.kaggle.com/code/engadamalmohammedi/vs3dd-mixf16mgpu)",
        "local_nb": "notebooks/rank-199-engadam/vs3dd-mixf16mgpu.ipynb",
        "author_update": "Eng Adam Al mohammedi (engadamalmohammedi)",
    },
}

# Map filename prefix to rank
PREFIX_TO_RANK = {
    "01-1st-place": 1, "02-2nd-place": 2, "03-3rd-place": 3,
    "04-4th-place": 4, "05-5th-place": 5, "06-6th-place": 6,
    "07-7th-place": 7, "08-8th-place": 8, "09-9th-place": 9,
    "10-10th-place": 10, "11-11th-place": 11, "12-12th-place": 12,
    "13-18th-place": 18, "14-24th-place": 24, "15-25th-place": 25,
    "16-27th-place": 27, "17-35th-place": 35, "18-43rd-place": 43,
    "19-86th-place": 86, "20-88th-place": 88, "21-110th-place": 110,
    "22-113th-place": 113, "23-114th-place": 114, "24-117th-place": 117,
    "25-123rd-place": 123, "26-199th-place": 199,
}


def update_code_links(filepath, links):
    """Replace the Code Links table in a .md file."""
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    # Build new table
    rows = []
    if "kaggle_writeup" in links:
        rows.append(f"| Kaggle Writeup | {links['kaggle_writeup']} |")
    if "kaggle_nb" in links:
        rows.append(f"| Kaggle Notebook | {links['kaggle_nb']} |")
    if "kaggle_nb2" in links:
        rows.append(f"| Kaggle Notebook 2 | {links['kaggle_nb2']} |")
    if "github" in links:
        rows.append(f"| GitHub | {links['github']} |")
    if "github2" in links:
        rows.append(f"| GitHub 2 | {links['github2']} |")
    if "local_nb" in links:
        rows.append(f"| Local Notebook | [{links['local_nb']}]({links['local_nb']}) |")
    if "local_repo" in links:
        rows.append(f"| Local Repo | [{links['local_repo']}]({links['local_repo']}) |")
    if not any(k.startswith("github") for k in links):
        rows.append("| GitHub | <!-- TODO: add if found --> |")

    new_table = "| Source | Link |\n|--------|------|\n" + "\n".join(rows) + "\n"

    # Replace old table
    old_marker = "| Source | Link |\n|--------|------|\n"
    idx = content.find(old_marker)
    if idx >= 0:
        # Find end of old table
        end = idx + len(old_marker)
        while end < len(content) and content[end] == '|':
            newline = content.find('\n', end)
            if newline == -1:
                end = len(content)
                break
            end = newline + 1
        content = content[:idx] + new_table + content[end:]

    # Update author if provided
    if "author_update" in links:
        old_author = "**Author(s):** <!-- TODO: add Kaggle username -->"
        new_author = f"**Author(s):** {links['author_update']}"
        content = content.replace(old_author, new_author)

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)


def main():
    updated = 0
    for prefix, rank in PREFIX_TO_RANK.items():
        if rank not in CODE_LINKS:
            continue
        filepath = os.path.join(BASE_DIR, f"{prefix}.md")
        if not os.path.exists(filepath):
            print(f"  MISSING: {filepath}")
            continue

        links = CODE_LINKS[rank]

        # Add writeup URL if known
        known_urls = {
            1: f"[1st Place]({COMP_URL}/writeups/1st-place-solution-for-the-vesuvius-challenge-su)",
            2: f"[2nd Place]({COMP_URL}/writeups/2nd-place-solution-vesuvius-challenge-a-postproc)",
            3: f"[3rd Place]({COMP_URL}/writeups/quick-preview-of-the-3rd-place)",
            9: f"[9th Place]({COMP_URL}/writeups/9th-place-solution)",
            10: f"[10th Place]({COMP_URL}/writeups/10th-place-solution)",
        }
        if rank in known_urls:
            links["kaggle_writeup"] = known_urls[rank]

        update_code_links(filepath, links)
        updated += 1
        print(f"  Updated: {prefix}.md")

    print(f"\n{updated} files updated with code links.")


if __name__ == "__main__":
    main()
