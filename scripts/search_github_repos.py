"""Search GitHub for repos from Vesuvius Challenge winning teams."""
import sys
import subprocess
import json
import os
import requests
sys.stdout.reconfigure(encoding='utf-8')

REPOS_DIR = "docs/writeups/repos"
os.makedirs(REPOS_DIR, exist_ok=True)

# Search queries to try
SEARCH_QUERIES = [
    "vesuvius challenge surface detection",
    "vesuvius surface detection kaggle",
    "vesuvius-challenge surface",
    "vesuvius scroll surface segmentation",
]

# Known GitHub usernames/orgs to check for vesuvius repos
GITHUB_USERS = [
    "pgeiger",
    "christofhenkel",
    "association-rosia",
    "nikita-zmanovskiy",
    "DmitryAsdre",
    "ritwikareddykancharla",
]

found_repos = set()


def search_github(query):
    """Search GitHub for repos matching query."""
    url = "https://api.github.com/search/repositories"
    params = {
        "q": query,
        "sort": "updated",
        "order": "desc",
        "per_page": 20,
    }
    try:
        r = requests.get(url, params=params, timeout=15)
        if r.status_code == 200:
            data = r.json()
            return data.get("items", [])
        else:
            print(f"  GitHub API returned {r.status_code}")
            return []
    except Exception as e:
        print(f"  Error: {e}")
        return []


def clone_repo(clone_url, name, dest_dir):
    """Shallow clone a repo."""
    target = os.path.join(dest_dir, name)
    if os.path.exists(target):
        print(f"    Already exists: {target}")
        return True
    try:
        result = subprocess.run(
            ["git", "clone", "--depth", "1", clone_url, target],
            capture_output=True, text=True, timeout=120, errors="replace"
        )
        if result.returncode == 0:
            print(f"    Cloned: {target}")
            return True
        else:
            print(f"    Clone failed: {result.stderr[:200]}")
            return False
    except Exception as e:
        print(f"    Clone error: {e}")
        return False


def main():
    all_repos = {}

    # Search by queries
    for query in SEARCH_QUERIES:
        print(f"\nSearching: '{query}'")
        items = search_github(query)
        for item in items:
            full_name = item["full_name"]
            if full_name not in all_repos:
                all_repos[full_name] = {
                    "url": item["html_url"],
                    "clone_url": item["clone_url"],
                    "description": (item.get("description") or "")[:100],
                    "stars": item["stargazers_count"],
                    "updated": item["updated_at"][:10],
                    "name": item["name"],
                }
                print(f"  Found: {full_name} ({item['stargazers_count']} stars) - {(item.get('description') or '')[:60]}")

    # Search by known users
    for user in GITHUB_USERS:
        print(f"\nChecking user: {user}")
        url = f"https://api.github.com/users/{user}/repos"
        try:
            r = requests.get(url, params={"per_page": 30, "sort": "updated"}, timeout=15)
            if r.status_code == 200:
                for item in r.json():
                    name_lower = item["name"].lower()
                    desc_lower = (item.get("description") or "").lower()
                    if any(kw in name_lower or kw in desc_lower for kw in ["vesuvius", "scroll", "surface"]):
                        full_name = item["full_name"]
                        if full_name not in all_repos:
                            all_repos[full_name] = {
                                "url": item["html_url"],
                                "clone_url": item["clone_url"],
                                "description": (item.get("description") or "")[:100],
                                "stars": item["stargazers_count"],
                                "updated": item["updated_at"][:10],
                                "name": item["name"],
                            }
                            print(f"  Found: {full_name} - {(item.get('description') or '')[:60]}")
        except Exception as e:
            print(f"  Error: {e}")

    # Clone all found repos
    print(f"\n{'='*60}")
    print(f"Found {len(all_repos)} repos total. Cloning...")
    cloned = 0
    for full_name, info in sorted(all_repos.items(), key=lambda x: -x[1]["stars"]):
        print(f"\n  {full_name} ({info['stars']} stars)")
        if clone_repo(info["clone_url"], info["name"], REPOS_DIR):
            cloned += 1

    # Save repo index
    index_path = os.path.join(REPOS_DIR, "repos_index.json")
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(all_repos, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}")
    print(f"Cloned {cloned}/{len(all_repos)} repos to {REPOS_DIR}/")
    print(f"Index saved to {index_path}")


if __name__ == "__main__":
    main()
