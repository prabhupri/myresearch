"""
Phase 1: Complete Image Data Pipeline for Animal Detection
==========================================================
Integrated pipeline: Web scraping → Download → Deduplication → Validation → Organization
Low-code, high-efficiency implementation with automatic quality control.

Usage:
    python 1-data_pipeline.py --animal "Tiger" --count 500
    python 1-data_pipeline.py --animal "Lion" --skip-download --clean-only
    python 1-data_pipeline.py --list-animals
"""

import os
import re
import json
import time
import math
import random
import hashlib
import argparse
from pathlib import Path
from typing import Set, List, Dict, Generator, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False
    print("⚠️  PIL not available. Image validation/conversion disabled.")

# ============================================================================
# CONFIGURATION
# ============================================================================

DEFAULT_TARGET = 1000
TIMEOUT = (6, 20)
MAX_IMG_SIZE_MB = 20
RETRY = 3
SLEEP_RANGE = (0.5, 1.5)
MAX_WORKERS = 4

USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 13_5) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.5 Safari/605.1.15",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
]

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.tif', '.webp'}

ANIMAL_KEYWORDS = {
    "tiger": ["tiger", "bengal tiger", "siberian tiger", "tiger wildlife", "tiger face", "tiger portrait", 
              "tiger close up", "tiger roaring", "tiger jungle", "wild tiger photography"],
    "lion": ["lion", "african lion", "asiatic lion", "lion wildlife", "lion face", "lion portrait",
             "lion roaring", "lion pride", "lion mane", "wild lion photography"],
    "leopard": ["leopard", "indian leopard", "african leopard", "leopard wildlife", "leopard face",
                "leopard spots", "leopard in tree", "black panther", "wild leopard photography"],
    "wolf": ["wolf", "gray wolf", "indian wolf", "wolf wildlife", "wolf face", "wolf howling",
             "wolf pack", "wolf in forest", "wild wolf photography"],
    "sloth bear": ["sloth bear", "indian sloth bear", "sloth bear wildlife", "sloth bear face",
                   "sloth bear standing", "melursus ursinus", "wild sloth bear photography"],
    "hyena": ["hyena", "spotted hyena", "striped hyena", "hyena wildlife", "hyena face",
              "hyena laughing", "hyena pack", "wild hyena photography"],
    "asian elephant": ["asian elephant", "indian elephant", "elephant wildlife", "elephant face",
                       "elephant trunk", "elephant herd", "elephas maximus", "wild elephant photography"],
    "bison": ["bison", "indian bison", "gaur", "bison wildlife", "bison face", "bison herd",
              "bos gaurus", "wild bison photography"],
    "wild boar": ["wild boar", "boar wild", "wild pig", "boar wildlife", "boar face", "boar tusks",
                  "sus scrofa", "wild boar photography"],
    "cow": ["cow", "indian cow", "domestic cow", "cow face", "cow grazing", "dairy cow"],
    "buffalo": ["buffalo", "water buffalo", "domestic buffalo", "buffalo face", "buffalo herd"],
    "dog": ["dog", "indian dog", "labrador", "german shepherd", "domestic dog", "dog face"],
    "cat": ["cat", "domestic cat", "tabby cat", "bengal cat", "cat face", "cat portrait"],
    "pig": ["pig", "domestic pig", "pig face", "pig farm", "pink pig"],
}

# ============================================================================
# INTEGRATED PIPELINE CLASS
# ============================================================================

class DataPipeline:
    """Integrated image data collection and management pipeline."""
    
    def __init__(self, output_dir: str, target_count: int = 1000, auto_clean: bool = True):
        self.output_dir = Path(output_dir)
        self.target_count = target_count
        self.auto_clean = auto_clean
        self.hashes: Set[str] = set()
        self.stats = defaultdict(int)
        self.timings = {}  # Track execution time for each phase
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._load_existing()
    
    # ========================================================================
    # INITIALIZATION & HASH MANAGEMENT
    # ========================================================================
    
    def _load_existing(self):
        """Load existing images and their hashes."""
        for f in self.output_dir.glob("*.*"):
            if f.suffix.lower() in IMAGE_EXTENSIONS:
                try:
                    self.hashes.add(self._hash_file(f))
                    self.stats['existing'] += 1
                except:
                    pass
        if self.stats['existing']:
            print(f"📂 Loaded {self.stats['existing']} existing images")
    
    def _hash_file(self, path: Path) -> str:
        """Compute SHA-256 hash."""
        h = hashlib.sha256()
        with open(path, 'rb') as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return h.hexdigest()
    
    def _hash_content(self, content: bytes) -> str:
        """Compute SHA-256 hash of content."""
        return hashlib.sha256(content).hexdigest()
    
    # ========================================================================
    # WEB SCRAPING
    # ========================================================================
    
    def _get_session(self) -> requests.Session:
        """Create session with random user agent."""
        session = requests.Session()
        session.headers.update({
            "User-Agent": random.choice(USER_AGENTS),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/*,*/*;q=0.8",
        })
        return session
    
    def _get(self, url: str, params: Dict = None) -> Optional[requests.Response]:
        """GET request with retry."""
        for attempt in range(RETRY):
            try:
                resp = self._get_session().get(url, params=params, timeout=TIMEOUT)
                if resp.ok:
                    return resp
                time.sleep(random.uniform(*SLEEP_RANGE))
            except:
                time.sleep(random.uniform(*SLEEP_RANGE) * (attempt + 1))
        return None
    
    def _scrape_bing(self, query: str, wanted: int) -> Generator[str, None, None]:
        """Scrape Bing images."""
        collected, first = set(), 0
        while len(collected) < wanted and first < 1500:
            resp = self._get("https://www.bing.com/images/search", {"q": query, "first": str(first)})
            if not resp:
                break
            
            soup = BeautifulSoup(resp.text, "html.parser")
            for a in soup.select("a.iusc"):
                if m := a.get("m"):
                    try:
                        data = json.loads(m)
                        if url := data.get("murl") or data.get("imgurl"):
                            if url not in collected and url.startswith("http"):
                                collected.add(url)
                                yield url
                                if len(collected) >= wanted:
                                    return
                    except:
                        pass
            first += 50
            time.sleep(random.uniform(*SLEEP_RANGE))
    
    def _scrape_duckduckgo(self, query: str, wanted: int) -> Generator[str, None, None]:
        """Scrape DuckDuckGo images."""
        resp = self._get("https://duckduckgo.com/", {"q": query, "ia": "images", "iax": "images"})
        if not resp or not (vqd_match := re.search(r"vqd=['\"]?([\w-]+)", resp.text)):
            return
        
        collected = set()
        params = {"l": "us-en", "o": "json", "q": query, "vqd": vqd_match.group(1), "f": ",,,"}
        next_url = "https://duckduckgo.com/i.js"
        
        while len(collected) < wanted and next_url:
            resp = self._get(next_url, params)
            if not resp:
                break
            try:
                data = resp.json()
                for item in data.get("results", []):
                    if url := item.get("image"):
                        if url not in collected and url.startswith("http"):
                            collected.add(url)
                            yield url
                            if len(collected) >= wanted:
                                return
                next_url = data.get("next")
                if next_url and not next_url.startswith("http"):
                    next_url = "https://duckduckgo.com" + next_url
                params = None
            except:
                break
            time.sleep(random.uniform(*SLEEP_RANGE))
    
    def _collect_from_engine(self, engine_name: str, engine_fn, keywords: List[str], per_engine: int) -> List[str]:
        """Collect URLs from a single engine (used for concurrent collection)."""
        engine_urls = []
        for keyword in keywords:
            if len(engine_urls) >= per_engine:
                break
            try:
                for url in engine_fn(keyword, per_engine - len(engine_urls)):
                    engine_urls.append(url)
                    if len(engine_urls) >= per_engine:
                        break
            except Exception as e:
                print(f"⚠️  {engine_name} error for '{keyword}': {e}")
        return engine_urls
    
    def collect_urls(self, keywords: List[str], engines: List[str] = None) -> List[str]:
        """Collect image URLs from search engines concurrently."""
        start_time = time.time()
        
        if engines is None:
            engines = ["bing", "duckduckgo"]
        
        engine_map = {"bing": self._scrape_bing, "duckduckgo": self._scrape_duckduckgo}
        per_engine = math.ceil(self.target_count / len(engines))
        random.shuffle(keywords)
        
        all_urls = []
        print(f"\n🔍 Collecting URLs from {len(engines)} engines in parallel...")
        
        # Concurrent engine scraping
        with ThreadPoolExecutor(max_workers=len(engines)) as executor:
            futures = {}
            for engine_name in engines:
                if engine_fn := engine_map.get(engine_name):
                    future = executor.submit(self._collect_from_engine, engine_name, engine_fn, keywords, per_engine)
                    futures[future] = engine_name
            
            # Collect results as they complete
            for future in as_completed(futures):
                engine_name = futures[future]
                try:
                    engine_urls = future.result(timeout=300)  # 5 minute timeout per engine
                    all_urls.extend(engine_urls)
                    print(f"   ✓ {engine_name}: {len(engine_urls)} URLs")
                except Exception as e:
                    print(f"   ✗ {engine_name}: Failed - {e}")
        
        self.timings['url_collection'] = time.time() - start_time
        return list(set(all_urls))
    
    # ========================================================================
    # IMAGE DOWNLOAD & VALIDATION
    # ========================================================================
    
    def _validate_image(self, content: bytes) -> bool:
        """Validate image content."""
        if not PIL_AVAILABLE or not content or len(content) > MAX_IMG_SIZE_MB * 1024 * 1024:
            return len(content) < MAX_IMG_SIZE_MB * 1024 * 1024 if content else False
        
        try:
            img = Image.open(io.BytesIO(content))
            img.verify()
            return True
        except:
            return False
    
    def _download_image(self, url: str, base_name: str) -> Optional[Path]:
        """Download, validate, and save image."""
        if url.startswith("data:"):
            return None
        
        try:
            with self._get_session().get(url, stream=True, timeout=TIMEOUT) as resp:
                if not resp.ok:
                    return None
                
                content = resp.content
                if not content:
                    return None
                
                # Check duplicate
                img_hash = self._hash_content(content)
                if img_hash in self.hashes:
                    return None
                
                # Validate size
                if len(content) > MAX_IMG_SIZE_MB * 1024 * 1024:
                    return None
                
                # Save
                ext = self._guess_ext(url, resp.headers.get("Content-Type"))
                filename = f"{base_name}_{img_hash[:10]}{ext}"
                filepath = self.output_dir / filename
                
                filepath.write_bytes(content)
                self.hashes.add(img_hash)
                return filepath
        except:
            return None
    
    def _guess_ext(self, url: str, content_type: str = None) -> str:
        """Guess file extension."""
        if content_type:
            ct = content_type.lower()
            if "jpeg" in ct or "jpg" in ct:
                return ".jpg"
            if "png" in ct:
                return ".png"
            if "webp" in ct:
                return ".webp"
        
        path = url.lower()
        for ext in [".jpg", ".jpeg", ".png", ".webp", ".gif"]:
            if path.endswith(ext):
                return ".jpg" if ext == ".jpeg" else ext
        return ".jpg"
    
    def download_images(self, urls: List[str], base_name: str = "image"):
        """Download images with progress bar."""
        start_time = time.time()
        print(f"\n⬇️  Downloading images (target: {self.target_count})...")
        
        with tqdm(total=self.target_count, desc="Downloading", unit="img") as pbar:
            pbar.update(self.stats['existing'])
            
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
                futures = [executor.submit(self._download_image, url, base_name) for url in urls]
                
                for future in as_completed(futures):
                    if self.stats['downloaded'] >= self.target_count:
                        break
                    
                    if result := future.result():
                        self.stats['downloaded'] += 1
                        pbar.update(1)
                    else:
                        self.stats['failed'] += 1
        
        self.timings['download'] = time.time() - start_time
    
    # ========================================================================
    # CLEANING & VALIDATION
    # ========================================================================
    
    def clean_dataset(self):
        """Remove duplicates, validate, and convert to JPG."""
        start_time = time.time()
        print(f"\n🧹 Cleaning dataset...")
        
        files = sorted([f for f in self.output_dir.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS])
        seen_hashes = set()
        
        for f in tqdm(files, desc="Cleaning", unit="file"):
            try:
                # Check duplicate
                h = self._hash_file(f)
                if h in seen_hashes:
                    f.unlink()
                    self.stats['duplicates_removed'] += 1
                    continue
                seen_hashes.add(h)
                
                # Validate and convert
                if PIL_AVAILABLE:
                    with Image.open(f) as img:
                        img.verify()
                    
                    # Convert to JPG if needed
                    if f.suffix.lower() not in ['.jpg', '.jpeg']:
                        with Image.open(f) as img:
                            if img.mode in ('RGBA', 'P', 'LA', 'L'):
                                img = img.convert('RGB')
                            
                            jpg_path = f.with_suffix('.jpg')
                            img.save(jpg_path, 'JPEG', quality=95)
                            f.unlink()
                            self.stats['converted'] += 1
                
                self.stats['valid'] += 1
            except Exception as e:
                # Remove corrupted files
                f.unlink()
                self.stats['corrupted_removed'] += 1
        
        self.timings['cleaning'] = time.time() - start_time
    
    def rename_images(self, prefix: str = None):
        """Rename images sequentially."""
        start_time = time.time()
        print(f"\n📝 Renaming images...")
        
        prefix = prefix or self.output_dir.name
        files = sorted([f for f in self.output_dir.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS])
        
        for i, f in enumerate(tqdm(files, desc="Renaming", unit="file")):
            new_name = f"{prefix}_{i:04d}{f.suffix.lower()}"
            new_path = self.output_dir / new_name
            
            if f != new_path:
                try:
                    f.rename(new_path)
                    self.stats['renamed'] += 1
                except:
                    pass
        
        self.timings['renaming'] = time.time() - start_time
    
    # ========================================================================
    # MAIN PIPELINE
    # ========================================================================
    
    def run(self, keywords: List[str], engines: List[str] = None, skip_download: bool = False):
        """Execute complete pipeline."""
        total_start_time = time.time()
        
        print(f"\n{'='*60}")
        print(f"🐾 Data Pipeline: {self.output_dir.name}")
        print(f"{'='*60}")
        
        if not skip_download:
            # Collect URLs
            urls = self.collect_urls(keywords, engines)
            print(f"\n📦 Collected {len(urls)} unique URLs in {self.timings.get('url_collection', 0):.2f}s")
            
            # Download images
            if urls:
                base_name = re.sub(r"[^A-Za-z0-9._-]+", "_", keywords[0] if keywords else "image")[:50]
                self.download_images(urls, base_name)
        
        # Clean dataset
        if self.auto_clean:
            self.clean_dataset()
            self.rename_images()
        
        # Calculate total time
        total_time = time.time() - total_start_time
        self.timings['total'] = total_time
        
        # Print summary
        print(f"\n{'='*60}")
        print(f"✅ Pipeline Complete")
        print(f"{'='*60}")
        print(f"📊 Summary:")
        print(f"   Downloaded: {self.stats['downloaded']}")
        print(f"   Valid: {self.stats['valid']}")
        print(f"   Converted: {self.stats['converted']}")
        print(f"   Duplicates removed: {self.stats['duplicates_removed']}")
        print(f"   Corrupted removed: {self.stats['corrupted_removed']}")
        print(f"   Renamed: {self.stats['renamed']}")
        print(f"   Failed: {self.stats['failed']}")
        print(f"\n⏱️  Execution Time:")
        if 'url_collection' in self.timings:
            print(f"   URL Collection: {self.timings['url_collection']:.2f}s")
        if 'download' in self.timings:
            print(f"   Download: {self.timings['download']:.2f}s")
        if 'cleaning' in self.timings:
            print(f"   Cleaning: {self.timings['cleaning']:.2f}s")
        if 'renaming' in self.timings:
            print(f"   Renaming: {self.timings['renaming']:.2f}s")
        print(f"   Total: {total_time:.2f}s ({total_time/60:.2f} minutes)")
        print(f"\n📁 Output: {self.output_dir.absolute()}")
        print(f"{'='*60}\n")

# ============================================================================
# CLI
# ============================================================================

def list_animals():
    """Display supported animals."""
    print("\n📋 Supported Animals:")
    print("-" * 50)
    
    wild = ["tiger", "lion", "leopard", "wolf", "sloth bear", "hyena", "asian elephant", "bison", "wild boar"]
    domestic = ["cow", "buffalo", "dog", "cat", "pig"]
    
    print("\n🦁 Wild/Dangerous:")
    for animal in wild:
        count = len(ANIMAL_KEYWORDS.get(animal, []))
        print(f"   • {animal.title()} ({count} keywords)")
    
    print("\n🐄 Domestic:")
    for animal in domestic:
        count = len(ANIMAL_KEYWORDS.get(animal, []))
        print(f"   • {animal.title()} ({count} keywords)")
    
    print("\n💡 Usage: python 1-data_pipeline.py --animal \"Tiger\" --count 500\n")

def main():
    parser = argparse.ArgumentParser(
        description="Complete Image Data Pipeline for Animal Detection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python 1-data_pipeline.py --animal "Tiger" --count 500
  python 1-data_pipeline.py --animal "Lion" --skip-download --clean-only
  python 1-data_pipeline.py --list-animals
        """
    )
    
    parser.add_argument("--animal", "-a", help="Animal name")
    parser.add_argument("--count", "-c", type=int, default=DEFAULT_TARGET, help=f"Target image count (default: {DEFAULT_TARGET})")
    parser.add_argument("--output", "-o", help="Output directory (default: {animal}_images)")
    parser.add_argument("--engines", "-e", nargs="+", default=["bing", "duckduckgo"], choices=["bing", "duckduckgo"])
    parser.add_argument("--keywords", "-k", nargs="+", help="Custom keywords")
    parser.add_argument("--skip-download", action="store_true", help="Skip download, only clean")
    parser.add_argument("--no-clean", action="store_true", help="Skip cleaning/validation")
    parser.add_argument("--list-animals", "-l", action="store_true", help="List supported animals")
    
    args = parser.parse_args()
    
    if args.list_animals:
        list_animals()
        return
    
    if not args.animal and not args.keywords:
        parser.print_help()
        print("\n❌ Error: Specify --animal or --keywords")
        return
    
    # Get keywords
    animal_key = args.animal.lower() if args.animal else None
    if args.keywords:
        keywords = args.keywords
    elif animal_key in ANIMAL_KEYWORDS:
        keywords = ANIMAL_KEYWORDS[animal_key]
    else:
        keywords = [args.animal] if args.animal else ["animal"]
        print(f"⚠️  No predefined keywords for '{args.animal}', using as single keyword")
    
    # Set output directory
    output_dir = args.output or f"{args.animal.lower().replace(' ', '_')}_images"
    
    # Run pipeline
    pipeline = DataPipeline(output_dir, args.count, auto_clean=not args.no_clean)
    pipeline.run(keywords, args.engines, args.skip_download)

if __name__ == "__main__":
    # Add missing io import for validation
    import io
    main()