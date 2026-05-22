"""Scrape Kaggle writeups for Vesuvius Challenge Surface Detection."""
import asyncio
import json
import os
import re
import sys
from pathlib import Path
from playwright.async_api import async_playwright

WRITEUP_URLS = [
    ("01-1st-place-PaulG", "https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection/writeups/1st-place-solution-for-the-vesuvius-challenge-su"),
    ("02-2nd-place-MariusHeuser", "https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection/writeups/2nd-place-solution-vesuvius-challenge-a-postproc"),
    ("03-3rd-place-Arunodhayan", "https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection/writeups/quick-preview-of-the-3rd-place"),
    ("04-4th-place-Starry", "https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection/writeups/4-th-place-solution"),
    ("05-5th-place-Dieter", "https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection/writeups/5th-place-solution"),
    ("06-9th-place-tingyi", "https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection/writeups/9th-place-solution"),
    ("07-10th-place-Tom", "https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection/writeups/10th-place-solution"),
    ("08-11th-place-Aindriu", "https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection/writeups/11th-place"),
    ("09-18th-place-suguuuuu", "https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection/writeups/18th-median-filter-x-7-post-processing-is-very-s"),
    ("10-24th-place-FrancoisLemarchand", "https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection/writeups/24th-place-solution"),
    ("11-bronze-ChrisDeotte-VibeCoding", "https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection/writeups/bronze-medal-chatgpt-vibe-coding"),
    ("12-median-filter-yu4u", "https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection/discussion/679362"),
]

OUTPUT_DIR = Path("docs/writeups")


async def scrape_writeup(page, name, url, output_dir):
    """Navigate to a writeup page and extract its content."""
    print(f"\n{'='*60}")
    print(f"Scraping: {name}")
    print(f"URL: {url}")

    try:
        await page.goto(url, wait_until="networkidle", timeout=30000)
        await page.wait_for_timeout(3000)

        # Try multiple selectors for the writeup content
        content = None
        selectors = [
            '[data-testid="writeup-content"]',
            '.writeup-content',
            'article',
            '[class*="writeup"]',
            '[class*="discussion-detail"]',
            '.forum-post-content',
            '[class*="MarkdownText"]',
            '[class*="markdown"]',
            'main',
        ]

        for sel in selectors:
            try:
                el = await page.query_selector(sel)
                if el:
                    content = await el.inner_text()
                    if content and len(content) > 100:
                        print(f"  Found content with selector: {sel} ({len(content)} chars)")
                        break
            except Exception:
                continue

        if not content or len(content) < 100:
            # Fallback: get all text from the page body
            content = await page.evaluate("""() => {
                // Remove navigation, headers, footers
                const remove = document.querySelectorAll('nav, header, footer, [role="navigation"]');
                remove.forEach(el => el.remove());
                return document.body.innerText;
            }""")
            print(f"  Fallback: full page text ({len(content)} chars)")

        # Get the page title
        title = await page.title()

        # Save
        out_path = output_dir / f"{name}.md"
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(f"# {title}\n\n")
            f.write(f"**Source:** {url}\n\n")
            f.write("---\n\n")
            f.write(content)

        print(f"  Saved to: {out_path}")
        return True

    except Exception as e:
        print(f"  ERROR: {e}")
        # Save error note
        out_path = output_dir / f"{name}.md"
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(f"# {name}\n\n")
            f.write(f"**Source:** {url}\n\n")
            f.write(f"**Error:** Could not scrape content: {e}\n")
        return False


async def main():
    output_dir = OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        )
        page = await context.new_page()

        results = {}
        for name, url in WRITEUP_URLS:
            ok = await scrape_writeup(page, name, url, output_dir)
            results[name] = ok
            await page.wait_for_timeout(2000)

        await browser.close()

    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    for name, ok in results.items():
        status = "OK" if ok else "FAILED"
        print(f"  {status}: {name}")

    successes = sum(1 for v in results.values() if v)
    print(f"\n{successes}/{len(results)} writeups saved to {output_dir}/")


if __name__ == "__main__":
    asyncio.run(main())
