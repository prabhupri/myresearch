"""
Phase 5: Data Augmentation for Dangerous Animal Detection
==========================================================
Simulates real-world field conditions:
- Random brightness adjustments
- Weather effects (fog, rain, snow, mist)
- Crop & scale transformations
- Random erasing (occlusion simulation)
- Random horizontal flip
- Random zoom-in / zoom-out
- Dust / haze augmentation
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, List, Dict
import random
import warnings
import sys
import os
import time
try:
    from pipeline_logger import log_stage_time
except ImportError:
    import sys
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from pipeline_logger import log_stage_time

warnings.filterwarnings('ignore')


class WildlifeAugmentor:
    """Data augmentation simulating real wildlife camera conditions."""
    
    def __init__(self, seed: int = None):
        if seed:
            random.seed(seed)
            np.random.seed(seed)
    
    def _ensure_uint8(self, img: np.ndarray) -> np.ndarray:
        """Ensure image is uint8 format."""
        if img.dtype != np.uint8:
            return np.clip(img, 0, 255).astype(np.uint8)
        return img
    
    # ==================== BRIGHTNESS AUGMENTATION ====================
    
    def random_brightness(self, img: np.ndarray, range_: Tuple[float, float] = (0.5, 1.5)) -> np.ndarray:
        """Random brightness adjustment."""
        img = self._ensure_uint8(img)
        factor = random.uniform(*range_)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * factor, 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    
    # ==================== WEATHER AUGMENTATION ====================
    
    def add_fog(self, img: np.ndarray, intensity: float = None) -> np.ndarray:
        """Add fog/mist effect."""
        img = self._ensure_uint8(img)
        intensity = intensity or random.uniform(0.3, 0.7)
        h, w = img.shape[:2]
        
        fog = np.full((h, w, 3), 240, dtype=np.uint8)
        noise = np.random.randint(-20, 20, (h, w, 3), dtype=np.int16)
        fog = np.clip(fog.astype(np.int16) + noise, 200, 255).astype(np.uint8)
        
        return cv2.addWeighted(img, 1 - intensity, fog, intensity, 0)
    
    def add_rain(self, img: np.ndarray, intensity: float = None, angle: int = None) -> np.ndarray:
        """Add rain effect with streaks."""
        img = self._ensure_uint8(img)
        intensity = intensity or random.uniform(0.3, 0.7)
        angle = angle or random.randint(-20, 20)
        h, w = img.shape[:2]
        
        rain = np.zeros((h, w), dtype=np.uint8)
        num_drops = int(intensity * 1500)
        
        for _ in range(num_drops):
            x, y = random.randint(0, w-1), random.randint(0, h-1)
            length = random.randint(10, 25)
            dx = int(length * np.sin(np.radians(angle)))
            dy = int(length * np.cos(np.radians(angle)))
            cv2.line(rain, (x, y), (min(w-1, x+dx), min(h-1, y+dy)), 200, 1)
        
        rain = cv2.GaussianBlur(rain, (3, 3), 0)
        rain_layer = cv2.cvtColor(rain, cv2.COLOR_GRAY2BGR)
        result = cv2.addWeighted(img, 1.0, rain_layer, intensity * 0.4, 0)
        return cv2.GaussianBlur(result, (3, 3), 0)
    
    def add_snow(self, img: np.ndarray, intensity: float = None) -> np.ndarray:
        """Add snow/particle effect."""
        img = self._ensure_uint8(img)
        intensity = intensity or random.uniform(0.3, 0.6)
        h, w = img.shape[:2]
        
        snow = np.zeros((h, w), dtype=np.uint8)
        num_flakes = int(intensity * 2000)
        
        for _ in range(num_flakes):
            x, y = random.randint(0, w-1), random.randint(0, h-1)
            cv2.circle(snow, (x, y), random.randint(1, 3), 255, -1)
        
        snow = cv2.GaussianBlur(snow, (5, 5), 0)
        snow_layer = cv2.cvtColor(snow, cv2.COLOR_GRAY2BGR)
        return cv2.addWeighted(img, 1.0, snow_layer, intensity * 0.3, 0)
    
    def add_mist(self, img: np.ndarray, intensity: float = None) -> np.ndarray:
        """Add light mist/haze effect."""
        img = self._ensure_uint8(img)
        intensity = intensity or random.uniform(0.2, 0.4)
        h, w = img.shape[:2]
        
        mist = np.zeros((h, w, 3), dtype=np.uint8)
        for y in range(h):
            val = int(200 * ((y / h) * 0.5 + 0.5))
            mist[y, :] = val
        
        return cv2.addWeighted(img, 1 - intensity, mist, intensity, 0)
    
    # ==================== DUST / HAZE AUGMENTATION ====================
    
    def add_dust(self, img: np.ndarray, intensity: float = None) -> np.ndarray:
        """Add dust particles effect."""
        img = self._ensure_uint8(img)
        intensity = intensity or random.uniform(0.2, 0.5)
        h, w = img.shape[:2]
        
        dust = np.zeros((h, w, 3), dtype=np.uint8)
        num_particles = int(intensity * 3000)
        
        for _ in range(num_particles):
            x, y = random.randint(0, w-1), random.randint(0, h-1)
            color = [int(c * random.uniform(0.5, 1.0)) for c in [140, 160, 180]]
            cv2.circle(dust, (x, y), random.randint(1, 3), color, -1)
        
        dust = cv2.GaussianBlur(dust, (5, 5), 0)
        return cv2.addWeighted(img, 1.0, dust, intensity * 0.5, 0)
    
    def add_haze(self, img: np.ndarray, intensity: float = None) -> np.ndarray:
        """Add atmospheric haze effect."""
        img = self._ensure_uint8(img)
        intensity = intensity or random.uniform(0.2, 0.5)
        
        haze = np.full_like(img, [200, 210, 220], dtype=np.uint8)
        return cv2.addWeighted(img, 1 - intensity, haze, intensity, 0)
    
    # ==================== NIGHT VISION / IR AUGMENTATION ====================
    
    def add_night_vision_ir(self, img: np.ndarray, intensity: float = None) -> np.ndarray:
        """Simulate realistic IR/thermal camera."""
        img = self._ensure_uint8(img)
        intensity = intensity or random.uniform(0.8, 1.0)
        
        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        
        # Enhance contrast (IR cameras have high contrast)
        gray = cv2.equalizeHist(gray.astype(np.uint8)).astype(np.float32)
        
        # Detect bright regions (warm bodies glow in IR)
        _, hotspots = cv2.threshold(gray.astype(np.uint8), 100, 255, cv2.THRESH_BINARY)
        hotspots = cv2.GaussianBlur(hotspots, (15, 15), 0).astype(np.float32) / 255.0
        
        # Enhance bright areas (animals are warmer than background)
        gray = gray + (hotspots * 40)
        gray = np.clip(gray, 0, 255)
        
        # IR type selection
        ir_type = random.choice(['green_nv', 'thermal_hot', 'thermal_rainbow', 'mono_ir'])
        
        if ir_type == 'green_nv':
            # Classic green night vision
            result = np.zeros_like(img, dtype=np.float32)
            result[:, :, 1] = gray  # Strong green
            result[:, :, 0] = gray * 0.15  # Minimal blue
            result[:, :, 2] = gray * 0.05  # Very little red
            
        elif ir_type == 'thermal_hot':
            # Thermal camera (hot objects = red/white)
            result = np.zeros_like(img, dtype=np.float32)
            # Apply thermal color map
            norm_gray = gray / 255.0
            result[:, :, 2] = gray  # Red for hot
            result[:, :, 1] = np.clip(gray * 0.7 - 30, 0, 255)  # Yellow-orange transition
            result[:, :, 0] = np.clip(gray * 0.3 - 60, 0, 255)  # Dark for cold
            
        elif ir_type == 'thermal_rainbow':
            # Rainbow thermal map (cold=blue, warm=red)
            result = cv2.applyColorMap(gray.astype(np.uint8), cv2.COLORMAP_JET)
            result = result.astype(np.float32)
            
        else:  # mono_ir
            # High-contrast monochrome IR
            result = cv2.cvtColor(gray.astype(np.uint8), cv2.COLOR_GRAY2BGR).astype(np.float32)
            # Slight warm tint
            result[:, :, 2] = np.clip(result[:, :, 2] * 1.1, 0, 255)
            result[:, :, 1] = np.clip(result[:, :, 1] * 1.05, 0, 255)
        
        # Add realistic IR noise (grain pattern)
        noise = np.random.normal(0, 8, result.shape).astype(np.float32)
        result = np.clip(result + noise, 0, 255)
        
        # Add slight vignette (IR cameras have lens artifacts)
        h, w = gray.shape
        Y, X = np.ogrid[:h, :w]
        center_y, center_x = h / 2, w / 2
        dist = np.sqrt((X - center_x)**2 + (Y - center_y)**2)
        max_dist = np.sqrt(center_x**2 + center_y**2)
        vignette = 1 - (dist / max_dist) * 0.15
        for c in range(3):
            result[:, :, c] *= vignette
        
        result = np.clip(result, 0, 255).astype(np.uint8)
        return cv2.addWeighted(img, 1 - intensity, result, intensity, 0)
    
    def add_low_light(self, img: np.ndarray, darkness: float = None) -> np.ndarray:
        """Simulate low-light/dusk conditions."""
        img = self._ensure_uint8(img)
        darkness = darkness or random.uniform(0.3, 0.7)
        
        # Reduce brightness significantly
        dark = (img.astype(np.float32) * (1 - darkness)).astype(np.uint8)
        
        # Add blue tint (low light appears bluish)
        dark = dark.astype(np.float32)
        dark[:, :, 0] = np.clip(dark[:, :, 0] * 1.2, 0, 255)  # Boost blue
        dark[:, :, 2] = np.clip(dark[:, :, 2] * 0.8, 0, 255)  # Reduce red
        
        # Add noise (low light = more noise)
        noise = np.random.randint(-10, 10, dark.shape, dtype=np.int16)
        result = np.clip(dark.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        return result
    
    # Motion blur removed - not useful for static wildlife camera traps
    
    def add_ir_hotspot(self, img: np.ndarray) -> np.ndarray:
        """Add IR hotspot effect (warm body detection glow)."""
        img = self._ensure_uint8(img)
        h, w = img.shape[:2]
        
        # Convert to grayscale for brightness detection
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Find bright regions (assume these are warm bodies)
        _, bright_mask = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY)
        bright_mask = cv2.GaussianBlur(bright_mask, (21, 21), 0)
        
        # Create glow effect
        glow = np.zeros_like(img)
        glow[:, :, 2] = bright_mask  # Red glow
        glow[:, :, 1] = (bright_mask * 0.5).astype(np.uint8)  # Some green
        
        return cv2.addWeighted(img, 0.8, glow, 0.3, 0)
    
    # ==================== GEOMETRIC AUGMENTATION ====================
    
    def random_crop_scale(self, img: np.ndarray, scale_range: Tuple[float, float] = (0.7, 1.0)) -> np.ndarray:
        """Random crop and scale back to original size."""
        img = self._ensure_uint8(img)
        h, w = img.shape[:2]
        scale = random.uniform(*scale_range)
        
        new_h, new_w = int(h * scale), int(w * scale)
        top = random.randint(0, h - new_h)
        left = random.randint(0, w - new_w)
        
        cropped = img[top:top + new_h, left:left + new_w]
        return cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)
    
    def random_zoom(self, img: np.ndarray, zoom_range: Tuple[float, float] = (0.8, 1.2)) -> np.ndarray:
        """Random zoom in/out."""
        img = self._ensure_uint8(img)
        h, w = img.shape[:2]
        zoom = random.uniform(*zoom_range)
        
        new_h, new_w = int(h * zoom), int(w * zoom)
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        if zoom > 1:
            start_h, start_w = (new_h - h) // 2, (new_w - w) // 2
            return resized[start_h:start_h + h, start_w:start_w + w]
        else:
            result = np.zeros((h, w, 3), dtype=np.uint8)
            start_h, start_w = (h - new_h) // 2, (w - new_w) // 2
            result[start_h:start_h + new_h, start_w:start_w + new_w] = resized
            return result
    
    def horizontal_flip(self, img: np.ndarray, prob: float = 0.5) -> np.ndarray:
        """Random horizontal flip."""
        img = self._ensure_uint8(img)
        return cv2.flip(img, 1) if random.random() < prob else img
    
    def random_erasing(self, img: np.ndarray, prob: float = 0.5) -> np.ndarray:
        """Random erasing (simulates occlusion)."""
        img = self._ensure_uint8(img).copy()
        if random.random() > prob:
            return img
        
        h, w = img.shape[:2]
        eh = random.randint(h // 10, h // 4)
        ew = random.randint(w // 10, w // 4)
        x, y = random.randint(0, w - ew), random.randint(0, h - eh)
        
        img[y:y+eh, x:x+ew] = np.random.randint(0, 255, (eh, ew, 3), dtype=np.uint8)
        return img
    
    # ==================== COMBINED PIPELINE ====================
    
    def augment(self, img: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """Apply random augmentations."""
        result = self._ensure_uint8(img.copy())
        applied = []
        
        if random.random() < 0.5:
            result = self.random_brightness(result)
            applied.append('brightness')
        
        if random.random() < 0.4:
            weather = random.choice(['fog', 'rain', 'snow', 'mist'])
            result = getattr(self, f'add_{weather}')(result)
            applied.append(weather)
        
        if random.random() < 0.3:
            effect = random.choice(['dust', 'haze'])
            result = getattr(self, f'add_{effect}')(result)
            applied.append(effect)
        
        # Night vision / IR simulation (important for wildlife cameras!)
        if random.random() < 0.35:
            night_effect = random.choice(['night_vision_ir', 'low_light'])
            result = getattr(self, f'add_{night_effect}')(result)
            applied.append(night_effect)
        
        if random.random() < 0.5:
            result = self.horizontal_flip(result, prob=1.0)
            applied.append('flip')
        
        if random.random() < 0.3:
            result = self.random_crop_scale(result)
            applied.append('crop')
        
        if random.random() < 0.2:
            result = self.random_erasing(result, prob=1.0)
            applied.append('erasing')
        
        return result, {'augmentations': applied}
    
    def generate_variants(self, img: np.ndarray, n: int = 5) -> List[Tuple[np.ndarray, Dict]]:
        """Generate multiple augmented variants."""
        return [self.augment(img) for _ in range(n)]
    
    # ==================== DEMO ALL ====================
    
    def demo_all(self, img: np.ndarray, output_path: str = "augmentation_demo_all.jpg") -> np.ndarray:
        """Create a grid showing ALL augmentation effects."""
        img = self._ensure_uint8(img)
        thumb_size = (300, 225)
        
        augmentations = {
            'Original': img,
            'Bright+': self.random_brightness(img.copy(), (1.4, 1.4)),
            'Bright-': self.random_brightness(img.copy(), (0.6, 0.6)),
            'Fog': self.add_fog(img.copy(), 0.5),
            'Rain': self.add_rain(img.copy(), 0.5),
            'Snow': self.add_snow(img.copy(), 0.5),
            'Mist': self.add_mist(img.copy(), 0.4),
            'Dust': self.add_dust(img.copy(), 0.4),
            'Haze': self.add_haze(img.copy(), 0.4),
            'Crop': self.random_crop_scale(img.copy(), (0.7, 0.7)),
            'H-Flip': cv2.flip(img.copy(), 1),
            'IR-Green': self.add_night_vision_ir(img.copy(), 1.0),
            'IR-Thermal': self.add_night_vision_ir(img.copy(), 1.0),
            'Low-Light': self.add_low_light(img.copy(), 0.5),
            'Erasing': self.random_erasing(img.copy(), prob=1.0),
        }
        
        rows, cols = 4, 4
        grid_h = rows * thumb_size[1] + (rows + 1) * 25
        grid_w = cols * thumb_size[0] + (cols + 1) * 10
        grid = np.full((grid_h, grid_w, 3), 255, dtype=np.uint8)
        
        for i, (name, aug_img) in enumerate(augmentations.items()):
            if i >= rows * cols:
                break
            row, col = i // cols, i % cols
            y = row * (thumb_size[1] + 25) + 22
            x = col * (thumb_size[0] + 10) + 5
            
            thumb = cv2.resize(self._ensure_uint8(aug_img), thumb_size)
            grid[y:y + thumb_size[1], x:x + thumb_size[0]] = thumb
            cv2.putText(grid, name, (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        
        cv2.imwrite(output_path, grid)
        print(f"✅ All augmentations demo saved: {output_path}")
        return grid
    
    # ==================== FOLDER PROCESSING ====================
    
    def process_folder(self, input_dir: str, output_dir: str = None, n_variants: int = 3) -> Dict:
        """Augment all images in folder."""
        in_path = Path(input_dir)
        out_path = Path(output_dir) if output_dir else in_path.parent / f"{in_path.name}_augmented"
        out_path.mkdir(parents=True, exist_ok=True)
        
        images = list(in_path.rglob("*.jpg")) + list(in_path.rglob("*.png"))
        stats = {'total': len(images), 'generated': 0}
        
        print(f"\n{'='*50}\nPhase 5: Augmenting {len(images)} images ({n_variants} variants each)\n{'='*50}\n")
        
        for i, img_file in enumerate(images, 1):
            try:
                start_time = time.time()
                img = cv2.imread(str(img_file))
                if img is None:
                    continue
                
                out_subdir = out_path / img_file.relative_to(in_path).parent
                out_subdir.mkdir(parents=True, exist_ok=True)
                
                for j, (aug_img, info) in enumerate(self.generate_variants(img, n_variants)):
                    name = f"{img_file.stem}_aug{j}{img_file.suffix}"
                    cv2.imwrite(str(out_subdir / name), aug_img)
                    stats['generated'] += 1
                
                try:
                    log_stage_time("Augmentation", time.time() - start_time, details=f"Variants: {n_variants}")
                except: pass

                print(f"[{i}/{len(images)}] {img_file.name}: {n_variants} variants")
            except Exception as e:
                print(f"[{i}/{len(images)}] {img_file.name}: FAILED - {e}")
        
        print(f"\n✅ Generated {stats['generated']} images in {out_path}\n")
        return stats


# ==================== CLI ====================

if __name__ == "__main__":
    import sys
    
    augmentor = WildlifeAugmentor()
    
    if len(sys.argv) >= 2:
        input_path = Path(sys.argv[1])
        output_path = sys.argv[2] if len(sys.argv) >= 3 and not sys.argv[2].startswith('-') else None
        
        if input_path.is_file():
            img = cv2.imread(str(input_path))
            if '--demo-all' in sys.argv or '-a' in sys.argv:
                augmentor.demo_all(img, output_path or "augmentation_demo_all.jpg")
            else:
                for i, (aug, info) in enumerate(augmentor.generate_variants(img, 3)):
                    cv2.imwrite(f"{input_path.stem}_aug{i}.jpg", aug)
                    print(f"Created: {input_path.stem}_aug{i}.jpg -> {info['augmentations']}")
        else:
            n = int(sys.argv[3]) if len(sys.argv) >= 4 else 3
            augmentor.process_folder(str(input_path), output_path, n)
    else:
        print("Phase 5: Data Augmentation for Wildlife Detection")
        print("=" * 50)
        print("Usage: python 5-augmentation.py <input> [output] [-a]")
        print("\n  -a, --demo-all  Show ALL effects in one grid image")
        print("\nAugmentations: brightness, fog, rain, snow, mist,")
        print("               dust, haze, crop, flip, zoom, erasing")
        
        # Auto demo
        for folder in ["D", "W"]:
            if Path(folder).exists():
                imgs = list(Path(folder).rglob("*.jpg"))[:1]
                if imgs:
                    print(f"\n🎯 Creating demo from {imgs[0].name}...")
                    img = cv2.imread(str(imgs[0]))
                    if img is not None:
                        augmentor.demo_all(img)
                break
