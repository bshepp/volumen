"""Fetch full leaderboard data with pagination."""
import sys
import json
sys.stdout.reconfigure(encoding='utf-8')

from kaggle.api.kaggle_api_extended import KaggleApi
import requests
import os

target_ranks = {1,2,3,4,5,6,7,8,9,10,11,12,18,24,25,27,35,43,86,88,110,113,114,117,123,199}
max_rank = max(target_ranks)

token_path = os.path.expanduser("~/.kaggle/access_token")
with open(token_path) as f:
    token = f.read().strip()

headers = {
    "Authorization": f"Bearer {token}",
    "Accept": "application/json",
}

results = {}
page_token = None
rank = 0

while rank <= max_rank + 5:
    url = "https://www.kaggle.com/api/v1/competitions/vesuvius-challenge-surface-detection/leaderboard/view"
    params = {}
    if page_token:
        params["pageToken"] = page_token

    r = requests.get(url, headers=headers, params=params)
    if r.status_code != 200:
        print(f"Error: {r.status_code}")
        break

    data = r.json()
    submissions = data.get("submissions", [])
    if not submissions:
        break

    for entry in submissions:
        rank += 1
        team = entry.get("teamNameNullable", entry.get("teamName", "???"))
        score = entry.get("score", "???")
        if rank in target_ranks:
            results[rank] = {"team": team, "score": score}
            print(f'{rank:>4} | {team:<40} | {score}')

    page_token = data.get("nextPageToken")
    if not page_token:
        break

print(f"\nGot {len(results)}/{len(target_ranks)} target ranks")
missing = sorted(target_ranks - set(results.keys()))
if missing:
    print(f"Missing: {missing}")

# Save as JSON for later use
with open("docs/writeups/leaderboard.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print(f"\nSaved to docs/writeups/leaderboard.json")
