"""Create test frame for frame parser testing."""
import cv2
import numpy as np
from pathlib import Path

def create_test_frame():
    output_path = Path("samples/frames/test_frame.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Create test image at reference resolution (2560x1440)
    img = np.zeros((1440, 2560, 3), dtype=np.uint8)
    img[:] = (50, 50, 50)  # Dark gray background
    
    # Add some text
    cv2.putText(img, 'TEST FRAME - POKERDOM TABLE', (900, 720), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)
    
    cv2.imwrite(str(output_path), img)
    print(f'Created: {output_path}')
    print(f'Size: {img.shape}')
    return str(output_path)

if __name__ == "__main__":
    create_test_frame()
