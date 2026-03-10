import cv2
img = cv2.imread('samples/frames/Screenshot_1.png')
if img is not None:
    h, w = img.shape[:2]
    with open('debug/img_size.txt', 'w') as f:
        f.write(f'{w}x{h}')
