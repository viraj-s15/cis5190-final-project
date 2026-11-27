import argparse
import csv
import random
import re
import sys
import time
import xml.etree.ElementTree as ET
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

import httpx
from pydantic import BaseModel, ConfigDict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from preprocess import NBC, normalize_path, read_urls, split_url

TRAIN_CSV = ROOT / "data/raw/url_train_2026-11-27.csv"
OUTPUT_CSV = ROOT / "data/raw/scraped_urls.csv"
CACHE_DIR = ROOT / "data/raw/sitemap_cache"

SITEMAP_NS = "{http://www.sitemaps.org/schemas/sitemap/0.9}"
USER_AGENT = "Mozilla/5.0 (compatible; course-project-sitemap-reader)"
REQUEST_DELAY_SECONDS = 1.0
MAX_ATTEMPTS = 4
RETRY_STATUSES = {429, 500, 502, 503, 504}

# our previous submission got a very low score so the test data is prolly very different from the
# training data, the training daa has a lot of these select URLs, we should scrape less of them maybe
NBC_SELECT_SHARE = 0.25

NBC_ARTICLE_SITEMAP = re.compile(r"/sitemap-(\d{4})-\d{2}-article\.xml$")
NBC_VIDEO_SITEMAP = re.compile(r"/sitemap-(\d{4})-\d{2}-video\.xml$")


class Source(BaseModel, ABC):
    model_config = ConfigDict(frozen=True)

    index_url: str
    is_hub: bool = False

    @abstractmethod
    def keep_sitemap(self, url: str, since_year: int) -> bool: ...


class FoxSource(Source):
    index_url: str = "https://www.foxnews.com/sitemap.xml"

    def keep_sitemap(self, url: str, since_year: int) -> bool:
        return "type=articles" in url


class NbcSource(Source):
    index_url: str = "https://www.nbcnews.com/sitemap/nbcnews/sitemap-index"

    def keep_sitemap(self, url: str, since_year: int) -> bool:
        if url.endswith("/sitemap-select.xml"):
            return True
        match = NBC_ARTICLE_SITEMAP.search(url)
        return bool(match) and int(match[1]) >= since_year


# topic pages like /politics/tim-ryan, the starter data doesnt have any for fox (might be the problem)
class FoxHubSource(FoxSource):
    is_hub: bool = True

    def keep_sitemap(self, url: str, since_year: int) -> bool:
        return "type=categories" in url


class NbcHubSource(NbcSource):
    is_hub: bool = True

    def keep_sitemap(self, url: str, since_year: int) -> bool:
        return url.endswith("/sitemap-curations")


# the new starter csv has a lot of nbc video links so we scrape them too
class NbcVideoSource(NbcSource):
    def keep_sitemap(self, url: str, since_year: int) -> bool:
        match = NBC_VIDEO_SITEMAP.search(url)
        return bool(match) and int(match[1]) >= since_year


SOURCES: list[Source] = [
    FoxSource(),
    NbcSource(),
    FoxHubSource(),
    NbcHubSource(),
    NbcVideoSource(),
]


class Entry(BaseModel):
    model_config = ConfigDict(frozen=True)

    url: str
    path: str
    label: str
    # Fox only gives the last edit time, which is mostly close to the publish date,
    # so we use the lastmod month for both sites to establish some sort of standard
    month: str
    is_hub: bool

    @property
    def is_select(self) -> bool:
        return self.path.startswith("/select")


def fetch(client: httpx.Client, url: str, refresh: bool) -> bytes:
    cached = CACHE_DIR / (re.sub(r"[^A-Za-z0-9]+", "_", url) + ".xml")
    if cached.exists() and not refresh:
        return cached.read_bytes()
    # backoff cos i got rate limited
    for attempt in range(MAX_ATTEMPTS):
        time.sleep(REQUEST_DELAY_SECONDS * 2**attempt)
        response = client.get(url)
        if response.status_code not in RETRY_STATUSES:
            break
    response.raise_for_status()
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_bytes(response.content)
    return response.content


def parse_sitemap(content: bytes) -> list[tuple[str, str]]:
    return [
        (node.findtext(f"{SITEMAP_NS}loc", "").strip(), node.findtext(f"{SITEMAP_NS}lastmod", ""))
        for node in ET.fromstring(content)
    ]


def natural_key(text: str) -> list[int | str]:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", text)]


def iter_entries(
    client: httpx.Client, source: Source, since: str, refresh: bool
) -> Iterator[Entry]:
    sitemaps = [loc for loc, _ in parse_sitemap(fetch(client, source.index_url, refresh))]
    kept = [s for s in sitemaps if source.keep_sitemap(s, int(since[:4]))]
    # sort by page number ocs theyre not ordered
    for sitemap in sorted(kept, key=natural_key):
        links = parse_sitemap(fetch(client, sitemap, refresh))
        months = [lastmod[:7] for _, lastmod in links if lastmod]
        for url, lastmod in links:
            path, label = split_url(url)
            if label and lastmod[:7] >= since:
                yield Entry(
                    url=url,
                    path=normalize_path(path),
                    label=label,
                    month=lastmod[:7],
                    is_hub=source.is_hub,
                )
        print(f"  {sitemap}: {len(links):,} links")
        # fox pages are from newest to oldest, so once a whole page is older than `since`,
        # there is nothing left on the later pages that we need.
        if months and max(months) < since:
            break


def spread_over_months(entries: list[Entry], quota: int, rng: random.Random) -> list[Entry]:
    by_month: dict[str, list[Entry]] = defaultdict(list)
    for entry in entries:
        by_month[entry.month].append(entry)
    for bucket in by_month.values():
        rng.shuffle(bucket)
    # perform round robin with the months so they end up even
    months = sorted(by_month)
    picked: list[Entry] = []
    while len(picked) < quota and any(by_month.values()):
        for month in months:
            if by_month[month] and len(picked) < quota:
                picked.append(by_month[month].pop())
    return picked


def sample(entries: list[Entry], per_source: int, rng: random.Random) -> list[Entry]:
    by_label: dict[str, list[Entry]] = defaultdict(list)
    for entry in entries:
        by_label[entry.label].append(entry)
    # same amount of hubs from both sites so the model doesnt learn hub = nbc
    hub_quota = min(sum(e.is_hub for e in pool) for pool in by_label.values())
    picked: list[Entry] = []
    for label, pool in sorted(by_label.items()):
        select_quota = round(per_source * NBC_SELECT_SHARE) if label == NBC else 0
        hubs = [e for e in pool if e.is_hub]
        select = [e for e in pool if e.is_select and not e.is_hub]
        articles = [e for e in pool if not e.is_select and not e.is_hub]
        chosen = rng.sample(hubs, hub_quota)
        chosen += rng.sample(select, min(select_quota, len(select)))
        chosen += spread_over_months(articles, per_source - len(chosen), rng)
        print(f"{label}: {len(chosen):,} picked from {len(pool):,} candidates")
        picked += chosen
    return picked


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-source", type=int, default=5000, help="Links to keep per site.")
    parser.add_argument("--since", default="2018-01", help="Earliest month to keep, as YYYY-MM.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--refresh", action="store_true", help="Refetch cached sitemaps.")
    args = parser.parse_args()
    if not re.fullmatch(r"\d{4}-\d{2}", args.since):
        parser.error("--since must look like 2018-01.")

    # skip the links we already have in the existing training data
    seen = {normalize_path(split_url(url)[0]) for url in read_urls(str(TRAIN_CSV))}
    candidates: list[Entry] = []
    transport = httpx.HTTPTransport(retries=3)
    headers = {"User-Agent": USER_AGENT}
    with httpx.Client(transport=transport, headers=headers, timeout=60) as client:
        for source in SOURCES:
            print(f"Reading {source.index_url}")
            for entry in iter_entries(client, source, args.since, args.refresh):
                if entry.path not in seen:
                    seen.add(entry.path)
                    candidates.append(entry)

    picked = sample(candidates, args.per_source, random.Random(args.seed))
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["url", "lastmod_month"])
        writer.writerows((entry.url, entry.month) for entry in sorted(picked, key=lambda e: e.url))
    print(f"Wrote {len(picked):,} links to {OUTPUT_CSV.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
