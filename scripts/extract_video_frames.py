import cv2
import os

video_path = 'samples/videos/2026-03-08 09-32-33.mkv'
output_dir = 'debug/video_frames'
os.makedirs(output_dir, exist_ok=True)

cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
duration = total_frames / fps

print(f'Video: {video_path}')
print(f'FPS: {fps}')
print(f'Total frames: {total_frames}')
print(f'Duration: {duration:.1f}s')

# Extract frames at intervals
frame_interval = int(fps * 2)  # Every 2 seconds
frame_count = 0
saved_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    if frame_count % frame_interval == 0:
        output_path = f'{output_dir}/frame_{saved_count:04d}.png'
        cv2.imwrite(output_path, frame)
        print(f'Saved: {output_path} (frame {frame_count}, time {frame_count/fps:.1f}s)')
        saved_count += 1
    
    frame_count += 1

cap.release()
print(f'\nTotal saved: {saved_count} frames')
