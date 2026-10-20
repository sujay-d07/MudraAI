"""Download the selected training datasets (ml/datasets/registry.json) for the MudraAI demo vocabulary.

Standard library only, so it runs the same on a laptop and in Colab/Kaggle.

* INCLUDE (Zenodo): reads each remote zip's central directory with HTTP Range requests and fetches
  only the videos of our 29 classes (~6-7 GB instead of 42 GB). Every file is CRC32-checked.
* Mendeley sets (ISL-CSLTR, Common Phrases, Emergency Words): full files, split into parallel ranges
  (the hosts throttle per connection), resumable, sha256-checked when the API provides a hash.
* ISLRTC dictionary (HF mirror): only the reference videos for our signs, all regional variants.

Resumable: re-running skips files that are already complete and verified.
Writes <out>/manifest.jsonl: one line per file with dataset, sign_id (if known), source URL, size, checksum.

Usage:
    python ml/datasets/download.py --out D:/mudraai-data            # everything
    python ml/datasets/download.py --out D:/mudraai-data --only include islrtc_dictionary
    python ml/datasets/download.py --out D:/mudraai-data --dry-run  # show the plan and sizes only
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import re
import struct
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "ml" / "datasets" / "registry.json"
SIGNS = ROOT / "packages" / "lexicon" / "data" / "signs.json"
UA = {"User-Agent": "MudraAI-dataset-fetch/1.0 (+research; contact via project)"}
CHUNK = 32 * 1024 * 1024

log_lock = threading.Lock()


def log(msg: str) -> None:
    with log_lock:
        print(time.strftime("%H:%M:%S"), msg, flush=True)


# ---------------------------------------------------------------- HTTP

def request(url: str, start: int | None = None, end: int | None = None, retries: int = 8) -> bytes:
    """GET (optionally a byte range, inclusive end). Retries with backoff on throttling and network errors."""
    headers = dict(UA)
    if start is not None:
        headers["Range"] = f"bytes={start}-{'' if end is None else end}"
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as r:
                data = r.read()
                if start is not None and r.status != 206:
                    raise IOError(f"server ignored Range (HTTP {r.status}) for {url}")
                return data
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                wait = float(e.headers.get("Retry-After") or 2 ** attempt * 3)
                log(f"  HTTP {e.code}, retrying in {wait:.0f}s")
                time.sleep(wait)
                continue
            raise
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError, IOError) as e:  # incl. IncompleteRead
            if attempt < retries - 1:
                time.sleep(2 ** attempt * 2)
                continue
            raise RuntimeError(f"failed after {retries} attempts: {url}: {e}") from e
    raise RuntimeError("unreachable")


def get_json(url: str) -> object:
    return json.loads(request(url))


def get_json_paged(url: str) -> list:
    """Follow HF-style `Link: <...>; rel="next"` pagination and concatenate the pages."""
    items: list = []
    while url:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
            items += json.loads(r.read())
            m = re.search(r'<([^>]+)>;\s*rel="next"', r.headers.get("Link", ""))
            url = m.group(1) if m else ""
    return items


def content_length(url: str) -> int:
    # A 1-byte range tells us the full size and confirms Range support in one request.
    headers = {**UA, "Range": "bytes=0-0"}
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
        cr = r.headers.get("Content-Range", "")
        if r.status != 206 or "/" not in cr:
            raise IOError(f"no Range support for {url}")
        return int(cr.rsplit("/", 1)[1])


# ---------------------------------------------------------------- manifest

class Manifest:
    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        self.done: dict[str, dict] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self.done[rec["path"]] = rec

    def has(self, rel: str, out: Path) -> bool:
        rec = self.done.get(rel)
        return bool(rec) and (out / rel).exists() and (out / rel).stat().st_size == rec["size"]

    def add(self, rec: dict) -> None:
        with self.lock:
            self.done[rec["path"]] = rec
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- full-file parallel download

def download_file(url: str, dest: Path, size: int, workers: int, sha256: str | None = None) -> str:
    """Parallel ranged download with per-chunk resume. Returns sha256 hex of the file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    state_path = dest.with_suffix(dest.suffix + ".parts.json")
    done: set[int] = set(json.loads(state_path.read_text())) if state_path.exists() and dest.exists() else set()
    if not dest.exists():
        with dest.open("wb") as f:
            f.truncate(size)
    chunks = [i for i in range(0, size, CHUNK) if i not in done]
    state_lock = threading.Lock()
    t0, fetched = time.time(), [0]

    def fetch(offset: int) -> None:
        data = request(url, offset, min(offset + CHUNK, size) - 1)
        with open(dest, "r+b") as f:
            f.seek(offset)
            f.write(data)
        with state_lock:
            done.add(offset)
            fetched[0] += len(data)
            state_path.write_text(json.dumps(sorted(done)))
            mb = fetched[0] / 1e6
            log(f"  {dest.name}: {len(done) * CHUNK / max(size, 1) * 100:5.1f}%  ({mb / max(time.time() - t0, 1e-3):.1f} MB/s)")

    with ThreadPoolExecutor(workers) as ex:
        for fut in as_completed([ex.submit(fetch, c) for c in chunks]):
            fut.result()

    h = hashlib.sha256()
    with dest.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    digest = h.hexdigest()
    if sha256 and digest.lower() != sha256.lower():
        dest.unlink()
        state_path.unlink(missing_ok=True)
        raise RuntimeError(f"sha256 mismatch for {dest.name}; deleted, re-run to retry")
    state_path.unlink(missing_ok=True)
    return digest


# ---------------------------------------------------------------- remote zip (partial extraction)

@dataclass
class ZipMember:
    name: str
    method: int
    crc: int
    csize: int
    usize: int
    offset: int
    extra_len: int


def remote_zip_members(url: str, size: int) -> list[ZipMember]:
    tail_len = min(size, 1 << 16)
    tail = request(url, size - tail_len, size - 1)
    eocd = tail.rfind(b"PK\x05\x06")
    if eocd < 0:
        raise IOError("end of central directory not found")
    _, _, _, _, total, cd_size, cd_off, _ = struct.unpack("<IHHHHIIH", tail[eocd: eocd + 22])
    if cd_off == 0xFFFFFFFF or total == 0xFFFF:  # ZIP64
        loc = tail.rfind(b"PK\x06\x07")
        z64_off = struct.unpack("<Q", tail[loc + 8: loc + 16])[0]
        z64 = request(url, z64_off, z64_off + 55)
        total, cd_size, cd_off = struct.unpack("<QQQ", z64[32:56])
    cd = request(url, cd_off, cd_off + cd_size - 1)
    out, p = [], 0
    for _ in range(total):
        (sig, _, _, flags, method, _, _, crc, csize, usize, nlen, xlen, clen, _, _, _, off) = struct.unpack("<IHHHHHHIIIHHHHHII", cd[p: p + 46])
        if sig != 0x02014B50:
            raise IOError("bad central directory entry")
        name = cd[p + 46: p + 46 + nlen].decode("utf-8" if flags & 0x800 else "cp437")
        extra = cd[p + 46 + nlen: p + 46 + nlen + xlen]
        # ZIP64 extra field carries the real sizes/offset when the 32-bit fields are saturated.
        q = 0
        while q + 4 <= len(extra):
            hid, hlen = struct.unpack("<HH", extra[q: q + 4])
            if hid == 0x0001:
                vals, r = list(struct.unpack(f"<{hlen // 8}Q", extra[q + 4: q + 4 + (hlen // 8) * 8])), 0
                if usize == 0xFFFFFFFF:
                    usize, r = vals[r], r + 1
                if csize == 0xFFFFFFFF:
                    csize, r = vals[r], r + 1
                if off == 0xFFFFFFFF:
                    off = vals[r]
            q += 4 + hlen
        out.append(ZipMember(name, method, crc, csize, usize, off, xlen))
        p += 46 + nlen + xlen + clen
    return out


def fetch_member(url: str, m: ZipMember, dest: Path) -> None:
    # One request: local header (30 + name + extra; local extra may differ from central, so over-fetch 1 KB).
    head_guess = 30 + len(m.name.encode()) + m.extra_len + 1024
    blob = request(url, m.offset, m.offset + head_guess + m.csize - 1)
    if blob[:4] != b"PK\x03\x04":
        raise IOError(f"bad local header for {m.name}")
    nlen, xlen = struct.unpack("<HH", blob[26:30])
    start = 30 + nlen + xlen
    data = blob[start: start + m.csize]
    if len(data) < m.csize:  # local extra was larger than our guess
        data += request(url, m.offset + len(blob), m.offset + start + m.csize - 1)
    if m.method == 8:
        data = zlib.decompressobj(-15).decompress(data)
    elif m.method != 0:
        raise IOError(f"unsupported zip method {m.method} for {m.name}")
    if (zlib.crc32(data) & 0xFFFFFFFF) != m.crc or len(data) != m.usize:
        raise IOError(f"CRC/size mismatch for {m.name}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(dest)


# ---------------------------------------------------------------- lexicon helpers

def load_signs() -> list[dict]:
    signs = json.loads(SIGNS.read_text(encoding="utf-8"))["signs"]
    for s in signs:
        s["id"] = "isl_" + s["gloss"].lower().replace("-", "_")
    return signs


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


# ---------------------------------------------------------------- datasets

def fetch_include(out: Path, man: Manifest, workers: int, dry: bool) -> None:
    signs = [s for s in load_signs() if s.get("include")]
    # "Greetings/How are you" -> matches "Greetings/49. How are you/<file>" anywhere in the member path.
    wanted = {s["id"]: re.compile(r"(?:^|/)" + re.escape(s["include"].split("/")[0]) + r"/\d+\.\s*" + re.escape(s["include"].split("/")[1]) + r"/[^/]+\.(?:mov|mp4|avi)$", re.I) for s in signs}
    cats = {s["include"].split("/")[0] for s in signs}
    rec = get_json("https://zenodo.org/api/records/4010759")
    zips = [f for f in rec["files"] if f["key"].endswith(".zip") and re.sub(r"_\d+of\d+\.zip$", "", f["key"]) in cats]
    jobs: list[tuple[str, ZipMember, str, str]] = []
    for f in sorted(zips, key=lambda f: f["key"]):
        url = f"https://zenodo.org/records/4010759/files/{urllib.parse.quote(f['key'])}?download=1"
        members = remote_zip_members(url, f["size"])
        hit = 0
        for m in members:
            for sid, rx in wanted.items():
                if rx.search(m.name):
                    jobs.append((url, m, sid, f["key"]))
                    hit += 1
        log(f"include: {f['key']}: {len(members)} entries, {hit} needed")
    found = {sid for _, _, sid, _ in jobs}
    missing = [sid for sid in wanted if sid not in found]
    if missing:
        log(f"include: WARNING no videos matched for {missing}")
    total = sum(m.csize for _, m, _, _ in jobs)
    log(f"include: {len(jobs)} videos, {total / 1e9:.2f} GB to fetch (of {sum(f['size'] for f in zips) / 1e9:.1f} GB in those zips)")
    if dry:
        return

    def one(job: tuple[str, ZipMember, str, str]) -> None:
        url, m, sid, zkey = job
        rel = f"raw/include/{sid}/{Path(m.name).parent.name.split('. ', 1)[-1].replace(' ', '_')}__{Path(m.name).name}"
        if man.has(rel, out):
            return
        fetch_member(url, m, out / rel)
        man.add({"path": rel, "dataset": "include", "sign_id": sid, "source": f"{url}#{m.name}", "zip": zkey, "size": m.usize, "crc32": f"{m.crc:08x}", "licence": "CC-BY-4.0"})

    run_jobs("include", jobs, one, workers)


def fetch_mendeley(dataset_id: str, mendeley_id: str, out: Path, man: Manifest, workers: int, dry: bool, only_files: list[str] | None = None) -> None:
    meta = get_json(f"https://data.mendeley.com/public-api/datasets/{mendeley_id}")
    files = [f for f in meta["files"] if not only_files or f["filename"] in only_files]
    total = sum(f.get("size") or f.get("content_details", {}).get("size", 0) for f in files)
    log(f"{dataset_id}: {len(files)} file(s), {total / 1e9:.2f} GB")
    if dry:
        return
    for f in files:
        cd = f.get("content_details", {})
        url, size = cd["download_url"], int(f.get("size") or cd.get("size"))
        rel = f"raw/{dataset_id}/{f['filename']}"
        if man.has(rel, out):
            log(f"{dataset_id}: {f['filename']} already complete")
            continue
        # Resolve the redirect once so every range hits the same presigned object.
        with urllib.request.urlopen(urllib.request.Request(url, headers={**UA, "Range": "bytes=0-0"}), timeout=60) as r:
            final_url = r.geturl()
        sha = cd.get("sha256_hash") or f.get("sha256_hash")
        log(f"{dataset_id}: downloading {f['filename']} ({size / 1e9:.2f} GB)")
        digest = download_file(final_url, out / rel, size, workers, sha)
        man.add({"path": rel, "dataset": dataset_id, "sign_id": None, "source": url, "size": size, "sha256": digest, "licence": "CC-BY-4.0", "sha256_verified_against_api": bool(sha)})


# Dictionary file stems for our signs (from the mirror's listing). Variants "_(Sign_N)" are added automatically.
ISLRTC_STEMS: dict[str, list[str]] = {
    "isl_hello": ["Hello"], "isl_how_are_you": ["How_are_You", "How_Are_You"], "isl_alright": ["Alright", "All_Right"],
    "isl_good_morning": ["Good_Morning"], "isl_good_afternoon": ["Good_Afternoon"], "isl_good_evening": ["Good_Evening"],
    "isl_good_night": ["Good_Night"], "isl_thank_you": ["Thank_You"], "isl_pleased": ["Pleased"],
    "isl_i": ["I", "I_Me", "Me"], "isl_you": ["You"], "isl_we": ["We"], "isl_today": ["Today"], "isl_tomorrow": ["Tomorrow"],
    "isl_time": ["Time"], "isl_good": ["Good"], "isl_bad": ["Bad"], "isl_happy": ["Happy"], "isl_sick": ["Sick"],
    "isl_friend": ["Friend"], "isl_family": ["Family"], "isl_house": ["House_Home", "House"], "isl_shop": ["Shop"], "isl_school": ["School"],
    "isl_bathroom": ["Bathroom"], "isl_student": ["Student"], "isl_teacher": ["Teacher"], "isl_job": ["Job"], "isl_money": ["Money"],
    "isl_yes": ["Yes"], "isl_no": ["No"], "isl_not": ["No_Not", "Not"], "isl_sorry": ["Sorry"], "isl_please": ["Please"],
    "isl_what": ["What"], "isl_where": ["Where"], "isl_name": ["Name"], "isl_help": ["Help"], "isl_fine": ["Fine_(Health)", "Fine"],
    "isl_bye": ["Bye"], "isl_wait": ["Wait"], "isl_understand": ["Understand_Comprehend", "Understand"], "isl_again": ["Again_Repeat", "Again"],
    "isl_hungry": ["Hungry"], "isl_tired": ["Tired_Exhausted_Fatigued", "Tired"], "isl_think": ["Think_Contemplate_Ponder", "Think"],
    "isl_worry": ["Worry"], "isl_drink": ["Drink"], "isl_want": ["Want_Desire_Wish_For", "Want"], "isl_sit": ["Sit"], "isl_stand": ["Stand"],
    "isl_problem": ["Problem"], "isl_question": ["Question"], "isl_meet": ["Meet"], "isl_take_care": ["Take_Care"], "isl_call": ["Call"],
    "isl_later": ["Later"], "isl_have": ["Have"],
}
HF_REPO = "silentone0725/Indian_Sign_Language_Data.gov_Rencoded"


def fetch_islrtc(out: Path, man: Manifest, workers: int, dry: bool) -> None:
    letters = sorted({stem[0].upper() for stems in ISLRTC_STEMS.values() for stem in stems})
    listing: dict[str, list[dict]] = {}
    for L in letters:
        listing[L] = [x for x in get_json_paged(f"https://huggingface.co/api/datasets/{HF_REPO}/tree/main/{L}") if x["type"] == "file"]
    jobs, missing = [], []
    for sid, stems in ISLRTC_STEMS.items():
        hits = []
        for stem in stems:
            rx = re.compile(r"^" + re.escape(stem) + r"(?:_\(Sign_\d+\))?\.mp4$", re.I)
            hits += [x for x in listing.get(stem[0].upper(), []) if rx.match(x["path"].split("/", 1)[1])]
        seen = set()
        hits = [h for h in hits if not (h["path"] in seen or seen.add(h["path"]))]
        if not hits:
            missing.append(sid)
        jobs += [(sid, h) for h in hits]
    log(f"islrtc_dictionary: {len(jobs)} videos for {len(ISLRTC_STEMS) - len(missing)} signs, {sum(h['size'] for _, h in jobs) / 1e6:.0f} MB")
    if missing:
        log(f"islrtc_dictionary: no dictionary video found for {missing}")
        for sid in missing:
            word = ISLRTC_STEMS[sid][0].split("_")[0]
            near = [x["path"].split("/", 1)[1] for x in listing.get(word[0].upper(), []) if x["path"].split("/", 1)[1].lower().startswith(word.lower())][:8]
            log(f"   {sid}: near matches {near}")
    if dry:
        return

    def one(job: tuple[str, dict]) -> None:
        sid, h = job
        rel = f"raw/islrtc_dictionary/{sid}/{h['path'].split('/', 1)[1]}"
        if man.has(rel, out):
            return
        url = f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/{urllib.parse.quote(h['path'])}"
        data = request(url)
        if len(data) != h["size"]:
            raise IOError(f"size mismatch for {h['path']}")
        dest = out / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        man.add({"path": rel, "dataset": "islrtc_dictionary", "sign_id": sid, "source": url, "size": h["size"], "git_oid": h.get("oid"), "licence": "ISLRTC/DEPwD: permission asserted by team 2026-10-20 (file written copy)"})

    run_jobs("islrtc_dictionary", jobs, one, workers)


def run_jobs(name: str, jobs: list, fn, workers: int) -> None:
    failures, t0 = [], time.time()
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(fn, j): j for j in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                fut.result()
            except Exception as e:  # keep going; report at the end
                failures.append(f"{futs[fut]!r:.120}: {e}")
            if i % 10 == 0 or i == len(jobs):
                log(f"{name}: {i}/{len(jobs)} files ({time.time() - t0:.0f}s)")
    if failures:
        log(f"{name}: {len(failures)} FAILED (re-run to retry):")
        for f in failures[:20]:
            log("   " + f)
        raise SystemExit(1)


SOURCES = {
    "include": lambda o, m, w, d: fetch_include(o, m, w, d),
    "isl_common_phrases": lambda o, m, w, d: fetch_mendeley("isl_common_phrases", "y8vg69brn2", o, m, w, d),
    "isl_emergency": lambda o, m, w, d: fetch_mendeley("isl_emergency", "2vfdm42337", o, m, w, d, ["help_Raw.zip", "call_Raw.zip"]),
    "islrtc_dictionary": lambda o, m, w, d: fetch_islrtc(o, m, w, d),
    "isl_csltr": lambda o, m, w, d: fetch_mendeley("isl_csltr", "kcmpdxky7p", o, m, w, d),
}


def keep_awake() -> None:
    """Windows: prevent sleep while downloading (a sleep mid-run stalls transfers for hours)."""
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED


def main() -> None:
    keep_awake()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path, help="data root, e.g. D:/mudraai-data or /content/data")
    ap.add_argument("--only", nargs="*", choices=list(SOURCES), help="subset of datasets")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    registry = {d["id"]: d for d in json.loads(REGISTRY.read_text(encoding="utf-8"))["datasets"]}
    a.out.mkdir(parents=True, exist_ok=True)
    man = Manifest(a.out / "manifest.jsonl")
    for key in a.only or list(SOURCES):
        if key not in registry:
            raise SystemExit(f"{key} is not in the registry")
        log(f"=== {key} ({registry[key]['licence'].split(':')[0]}, role={registry[key]['role']})")
        SOURCES[key](a.out, man, a.workers, a.dry_run)
    log("done")


if __name__ == "__main__":
    sys.exit(main())
