import cv2
import numpy as np

# Check all frames for layout analysis
frames_to_check = [
    'samples/frames/Screenshot_1.png',
    'samples/frames/Screenshot_2.png',
]

for path in frames_to_check:
    img = cv2.imread(path)
    if img is None:
        print(f'Cannot load: {path}')
        continue
    
    h, w = img.shape[:2]
    print(f'\n{path}: {w}x{h}')
    
    # Check for chat panel on right side
    # Chat panel typically has darker background
    right_third = img[:, w*2//3:]
    
    # Analyze color distribution
    mean_color = np.mean(right_third, axis=(0,1))
    print(f'  Right third mean color (BGR): {mean_color}')
    
    # Check if there's text-like content (high contrast)
    gray = cv2.cvtColor(right_third, cv2.COLOR_BGR2GRAY)
    std_dev = np.std(gray)
    print(f'  Right third contrast (std): {std_dev:.1f}')
