import cv2
import numpy as np
import json

# Load the reference screenshot
img = cv2.imread('samples/frames/Screenshot_3.png')
h, w = img.shape[:2]
print(f'Reference image size: {w}x{h}')

# Create annotated image
annotated = img.copy()

# Define layout regions
# Table is roughly in left 60% of screen
# Chat is roughly in right 40% of screen
table_width = int(w * 0.58)
chat_start_x = table_width + 10

print(f'Table region: 0-{table_width}')
print(f'Chat region: {chat_start_x}-{w}')

# Draw layout boundaries
cv2.line(annotated, (table_width, 0), (table_width, h), (0, 0, 255), 2)
cv2.putText(annotated, 'TABLE', (table_width//2 - 30, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
cv2.putText(annotated, 'CHAT', ((table_width + w)//2 - 30, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

# PLAYER POSITIONS ON TABLE (based on image analysis)
# The table has 7 visible players arranged around an oval
# Each player has: name, chips, avatar

# Estimated player positions for 1358x698
# These are approximate - need fine-tuning
players = [
    # seat_no, name_x, name_y, name_w, name_h, stack_x, stack_y, stack_w, stack_h
    (1, 580, 55, 100, 18, 580, 75, 100, 16),    # top center (guru767)
    (2, 720, 120, 100, 18, 720, 140, 100, 16),  # top right (tootski01)
    (3, 720, 320, 100, 18, 720, 340, 100, 16),  # right center (stas2393123)
    (4, 580, 480, 100, 18, 580, 500, 100, 16),  # bottom center
    (5, 320, 480, 100, 18, 320, 500, 100, 16),  # bottom left (bondarb12)
    (6, 180, 320, 100, 18, 180, 340, 100, 16),  # left center (desperaddo)
    (7, 180, 120, 100, 18, 180, 140, 100, 16),  # left top (iambizion)
]

# Draw player ROIs
for seat_no, nx, ny, nw, nh, sx, sy, sw, sh in players:
    # Name ROI
    cv2.rectangle(annotated, (nx, ny), (nx+nw, ny+nh), (0, 255, 0), 2)
    cv2.putText(annotated, f's{seat_no}n', (nx, ny-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    
    # Stack ROI
    cv2.rectangle(annotated, (sx, sy), (sx+sw, sy+sh), (255, 255, 0), 2)
    cv2.putText(annotated, f's{seat_no}s', (sx, sy-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

# TABLE CENTER - Pot value
pot_roi = (490, 310, 120, 25)
cv2.rectangle(annotated, (pot_roi[0], pot_roi[1]), (pot_roi[0]+pot_roi[2], pot_roi[1]+pot_roi[3]), (0, 0, 255), 2)
cv2.putText(annotated, 'POT', (pot_roi[0], pot_roi[1]-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

# CHAT PANEL ROIs
# Chat history area
chat_history = (chat_start_x + 10, 50, w - chat_start_x - 20, h - 100)
cv2.rectangle(annotated, (chat_history[0], chat_history[1]), 
              (chat_history[0]+chat_history[2], chat_history[1]+chat_history[3]), (255, 0, 255), 2)
cv2.putText(annotated, 'CHAT_HISTORY', (chat_history[0], chat_history[1]-5), 
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1)

# Save annotated image
cv2.imwrite('debug/layout_analysis.png', annotated)
print('Saved layout analysis to debug/layout_analysis.png')

# Create new ROI template
roi_template = {
    "room": "PokerDom",
    "layout_code": "table_left_chat_right",
    "resolution_reference": {"width": w, "height": h},
    "notes": "Hybrid layout: table on left, chat history on right. Chat is primary source for actions.",
    
    "layout_regions": {
        "table": {"x": 0, "y": 0, "w": table_width, "h": h},
        "chat": {"x": chat_start_x, "y": 0, "w": w - chat_start_x, "h": h}
    },
    
    "table_zones": {
        "pot_value": {"x": pot_roi[0], "y": pot_roi[1], "w": pot_roi[2], "h": pot_roi[3]},
        "board_cards": {"x": 420, "y": 280, "w": 200, "h": 50},
        "tournament_label": {"x": 400, "y": 380, "w": 200, "h": 20}
    },
    
    "chat_zones": {
        "history_area": {"x": chat_history[0], "y": chat_history[1], "w": chat_history[2], "h": chat_history[3]},
        "input_field": {"x": chat_start_x + 10, "y": h - 40, "w": w - chat_start_x - 20, "h": 30}
    },
    
    "seats": []
}

for seat_no, nx, ny, nw, nh, sx, sy, sw, sh in players:
    roi_template["seats"].append({
        "seat_no": seat_no,
        "name": {"x": nx, "y": ny, "w": nw, "h": nh},
        "stack_chips": {"x": sx, "y": sy, "w": sw, "h": sh}
    })

# Save template
with open('roi-template-v2.json', 'w', encoding='utf-8') as f:
    json.dump(roi_template, f, indent=2, ensure_ascii=False)

print('Created roi-template-v2.json')
print(f'\nTemplate has {len(roi_template["seats"])} seats')
