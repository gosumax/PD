import cv2
import json

# Deterministic ROI generator for Screenshot_1.png (2048x1051)
# No auto-calibration, no environment checks.

img = cv2.imread("Screenshot_1.png")
if img is None:
    raise FileNotFoundError("Screenshot_1.png not found")

h, w = img.shape[:2]
if (w, h) != (2048, 1051):
    raise ValueError(f"Expected 2048x1051, got {w}x{h}")

roi_template = {
    "room": "PokerDom",
    "layout_code": "layout_chat_right_v1",
    "resolution_reference": {
        "width": 2048,
        "height": 1051
    },
    "notes": "Deterministic single-table ROI for Screenshot_1.png / 2048x1051. Table-left chat-right layout. Coordinates fixed, no auto-calibration.",
    "layout_regions": {
        "table": {
            "x": 0,
            "y": 0,
            "w": 1500,
            "h": 1051,
            "notes": "Main table area"
        },
        "chat": {
            "x": 1500,
            "y": 0,
            "w": 548,
            "h": 1051,
            "notes": "Right-side chat panel"
        }
    },
    "chat_regions": {
        "chat_container": {
            "x": 1500,
            "y": 0,
            "w": 548,
            "h": 1051
        },
        "chat_feed": {
            "x": 1515,
            "y": 55,
            "w": 500,
            "h": 860
        },
        "chat_input": {
            "x": 1512,
            "y": 955,
            "w": 510,
            "h": 68
        }
    },
    "table_regions": {
        "pot_text_region": {
            "x": 820,
            "y": 300,
            "w": 230,
            "h": 48
        },
        "board_region": {
            "x": 1550,
            "y": 38,
            "w": 250,
            "h": 34
        },
        "hero_seat_region": {
            "x": 700,
            "y": 805,
            "w": 280,
            "h": 180
        }
    },
    "global": {
        "players_left": {
            "x": 690,
            "y": 3,
            "w": 115,
            "h": 36
        },
        "paid_places": {
            "x": 1325,
            "y": 3,
            "w": 92,
            "h": 36
        },
        "buy_in": {
            "x": 1415,
            "y": 3,
            "w": 205,
            "h": 36
        },
        "stage_color_banner": {
            "x": 380,
            "y": 3,
            "w": 1240,
            "h": 36
        }
    },
    "seats": [
        {
            "seat_no": 1,
            "position_name": "seat_top",
            "name": {
                "x": 728,
                "y": 115,
                "w": 184,
                "h": 40
            },
            "stack_chips": {
                "x": 735,
                "y": 154,
                "w": 170,
                "h": 38
            }
        },
        {
            "seat_no": 2,
            "position_name": "seat_top_right",
            "name": {
                "x": 1084,
                "y": 165,
                "w": 182,
                "h": 40
            },
            "stack_chips": {
                "x": 1098,
                "y": 205,
                "w": 150,
                "h": 36
            }
        },
        {
            "seat_no": 3,
            "position_name": "seat_right",
            "name": {
                "x": 1362,
                "y": 406,
                "w": 128,
                "h": 34
            },
            "stack_chips": {
                "x": 1365,
                "y": 443,
                "w": 120,
                "h": 34
            },
            "dealer_button": {
                "x": 1204,
                "y": 387,
                "w": 42,
                "h": 42
            }
        },
        {
            "seat_no": 4,
            "position_name": "seat_bottom_right",
            "name": {
                "x": 1028,
                "y": 813,
                "w": 203,
                "h": 40
            },
            "stack_chips": {
                "x": 1092,
                "y": 852,
                "w": 145,
                "h": 38
            }
        },
        {
            "seat_no": 5,
            "position_name": "seat_bottom",
            "name": {
                "x": 758,
                "y": 860,
                "w": 116,
                "h": 34
            },
            "stack_chips": {
                "x": 742,
                "y": 900,
                "w": 154,
                "h": 36
            }
        },
        {
            "seat_no": 6,
            "position_name": "seat_bottom_left",
            "name": {
                "x": 395,
                "y": 815,
                "w": 130,
                "h": 38
            },
            "stack_chips": {
                "x": 370,
                "y": 856,
                "w": 175,
                "h": 36
            }
        },
        {
            "seat_no": 7,
            "position_name": "seat_left",
            "name": {
                "x": 107,
                "y": 414,
                "w": 132,
                "h": 40
            },
            "stack_chips": {
                "x": 105,
                "y": 455,
                "w": 138,
                "h": 38
            }
        },
        {
            "seat_no": 8,
            "position_name": "seat_top_left",
            "name": {
                "x": 355,
                "y": 168,
                "w": 210,
                "h": 40
            },
            "stack_chips": {
                "x": 372,
                "y": 209,
                "w": 155,
                "h": 40
            }
        }
    ],
    "derived_rules": {
        "stage_by_banner_color": {
            "orange": "late_reg_or_running",
            "dark": "unknown",
            "red": "final_table_or_alert",
            "green": "in_the_money"
        },
        "table_size_supported": [
            8
        ],
        "stack_buckets_bb": [
            "0-10",
            "10-20",
            "20-40",
            "40+"
        ]
    }
}

with open("roi-template-v2.json", "w", encoding="utf-8") as f:
    json.dump(roi_template, f, indent=2, ensure_ascii=False)

annotated = img.copy()

def draw_zone(zone, color, label):
    x, y, ww, hh = zone["x"], zone["y"], zone["w"], zone["h"]
    cv2.rectangle(annotated, (x, y), (x+ww, y+hh), color, 2)
    cv2.putText(annotated, label, (x, max(18, y-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

for name, z in roi_template["layout_regions"].items():
    draw_zone(z, (0, 0, 255), f"layout:{name}")

for name, z in roi_template["chat_regions"].items():
    draw_zone(z, (255, 0, 255), f"chat:{name}")

for name, z in roi_template["table_regions"].items():
    draw_zone(z, (0, 255, 255), f"table:{name}")

for name, z in roi_template["global"].items():
    draw_zone(z, (255, 255, 0), f"global:{name}")

for seat in roi_template["seats"]:
    draw_zone(seat["name"], (0, 255, 0), f"s{seat['seat_no']} name")
    draw_zone(seat["stack_chips"], (255, 200, 0), f"s{seat['seat_no']} stack")
    if "dealer_button" in seat:
        draw_zone(seat["dealer_button"], (0, 165, 255), f"s{seat['seat_no']} dealer")

cv2.imwrite("layout_analysis_fixed.png", annotated)
print("Created roi-template-v2.json")
print("Created layout_analysis_fixed.png")
