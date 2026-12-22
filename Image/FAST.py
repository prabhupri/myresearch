"""
MINIMAL Fast Watermark Removal - NO SLOW OPERATIONS
"""
import cv2
import numpy as np
import sys

img_path = sys.argv[1] if len(sys.argv) > 1 else "Water Mark/tiger_images_0038.jpg"

print(f"Processing {img_path}...")
img = cv2.imread(img_path)
h, w = img.shape[:2]
result = img.copy()
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 1. CROP BOTTOM BAND (vectorized - FAST)
bottom = gray[int(h*0.85):, :]
if np.mean(np.var(bottom, axis=1)) < 500:
    for i in range(len(bottom)-1, 0, -5):
        if np.var(bottom[i,:]) > 800:
            cut = int(h*0.85) + i + 10
            print(f"Cropped {h-cut}px")
            result = result[:cut, :]
            gray = gray[:cut, :]
            h = cut
            break

# 2. VECTEEZY REMOVAL (Small blur only - FAST)  
blur = cv2.blur(gray, (15, 15))  # box blur instead of Gaussian - much faster
diff = np.maximum(gray.astype(np.int16) - blur, 0).astype(np.uint8)

if 0.03 < np.sum(diff > 10) / (h*w) < 0.25:
    print("Removing watermark...")
    alpha = np.clip(diff.astype(np.float32) / 40, 0, 1)
    for c in range(3):
        result[:,:,c] = np.clip(result[:,:,c] - diff * alpha * 0.7, 0, 255)

out = img_path.replace('.jpg', '_FIXED.jpg')
cv2.imwrite(out, result)
print(f"Saved: {out}")
