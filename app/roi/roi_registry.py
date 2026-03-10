"""ROI Template loader and utilities.

Supports chat-first architecture:
- layout_regions (table, chat)
- chat_regions (chat_container, chat_feed, etc.)
- table_regions (pot, board, seats, etc.)
- seats with stack_chips support
"""

from typing import Dict, Any, List, Optional
from pathlib import Path
import json
from dataclasses import dataclass


@dataclass
class ROIZone:
    """Single ROI zone definition."""
    name: str
    x: int
    y: int
    w: int
    h: int
    type: str = "text"  # text, stack_chips, cards, color
    notes: str = ""

    def is_valid(self) -> bool:
        """Check if ROI has non-zero dimensions."""
        return self.w > 0 and self.h > 0

    def to_dict(self) -> Dict[str, int]:
        return {"x": self.x, "y": self.y, "w": self.w, "h": self.h}


class ROITemplate:
    """Loaded ROI template with helper methods.
    
    Supports both legacy (global, hero, seats) and new (chat_regions, table_regions) formats.
    """

    def __init__(self, data: Dict[str, Any]):
        self._data = data
        self.room: str = data.get("room", "PokerDom")
        self.layout_code: str = data.get("layout_code", "default_single_table")
        self.resolution = data.get("resolution_reference", {"width": 2560, "height": 1440})
        
        # Legacy format
        self.global_zones: Dict[str, Dict] = data.get("global", {})
        self.hero_zones: Dict[str, Dict] = data.get("hero", {})
        
        # New chat-first format
        self.layout_regions: Dict[str, Dict] = data.get("layout_regions", {})
        self.chat_regions: Dict[str, Dict] = data.get("chat_regions", {})
        self.table_regions: Dict[str, Dict] = data.get("table_regions", {})
        
        self.seats: List[Dict] = data.get("seats", [])
        self.derived_rules = data.get("derived_rules", {})
        
        # Detect if this is a chat-first template
        self.is_chat_first = bool(self.chat_regions) and bool(self.table_regions)

    def get_global_zone(self, name: str) -> Optional[ROIZone]:
        """Get global ROI zone by name."""
        if name not in self.global_zones:
            return None
        z = self.global_zones[name]
        return ROIZone(name=name, x=z["x"], y=z["y"], w=z["w"], h=z["h"], notes=z.get("notes", ""))
    
    # =====================
    # Chat-first methods
    # =====================
    
    def get_layout_region(self, name: str) -> Optional[ROIZone]:
        """Get layout region (table, chat) by name."""
        if name not in self.layout_regions:
            return None
        z = self.layout_regions[name]
        return ROIZone(name=name, x=z["x"], y=z["y"], w=z["w"], h=z["h"], notes=z.get("notes", ""))
    
    def get_chat_region(self, name: str) -> Optional[ROIZone]:
        """Get chat region by name (chat_container, chat_feed, etc.)."""
        if name not in self.chat_regions:
            return None
        z = self.chat_regions[name]
        return ROIZone(name=name, x=z["x"], y=z["y"], w=z["w"], h=z["h"], notes=z.get("notes", ""))
    
    def get_table_region(self, name: str) -> Optional[ROIZone]:
        """Get table region by name (pot_text_region, board_region, etc.)."""
        if name not in self.table_regions:
            return None
        z = self.table_regions[name]
        return ROIZone(name=name, x=z["x"], y=z["y"], w=z["w"], h=z["h"], notes=z.get("notes", ""))
    
    def get_all_chat_regions(self) -> Dict[str, ROIZone]:
        """Get all chat regions."""
        result = {}
        for name, z in self.chat_regions.items():
            result[name] = ROIZone(name=name, x=z["x"], y=z["y"], w=z["w"], h=z["h"], notes=z.get("notes", ""))
        return result
    
    def get_all_table_regions(self) -> Dict[str, ROIZone]:
        """Get all table regions."""
        result = {}
        for name, z in self.table_regions.items():
            result[name] = ROIZone(name=name, x=z["x"], y=z["y"], w=z["w"], h=z["h"], notes=z.get("notes", ""))
        return result

    def get_hero_zone(self, name: str) -> Optional[ROIZone]:
        """Get hero ROI zone by name."""
        if name not in self.hero_zones:
            return None
        z = self.hero_zones[name]
        return ROIZone(name=f"hero_{name}", x=z["x"], y=z["y"], w=z["w"], h=z["h"], notes=z.get("notes", ""))

    def get_seat_zone(self, seat_no: int, zone_name: str) -> Optional[ROIZone]:
        """Get seat-specific ROI zone."""
        for seat in self.seats:
            if seat.get("seat_no") == seat_no:
                if zone_name in seat:
                    z = seat[zone_name]
                    return ROIZone(
                        name=f"seat_{seat_no}_{zone_name}",
                        x=z["x"], y=z["y"], w=z["w"], h=z["h"],
                        notes=z.get("notes", "")
                    )
        return None

    def get_all_seat_zones(self, seat_no: int) -> Dict[str, ROIZone]:
        """Get all ROI zones for a seat."""
        result = {}
        for seat in self.seats:
            if seat.get("seat_no") == seat_no:
                for zone_name, z in seat.items():
                    if zone_name in ("seat_no", "position_name"):
                        continue
                    if isinstance(z, dict) and all(k in z for k in ["x", "y", "w", "h"]):
                        result[zone_name] = ROIZone(
                            name=f"seat_{seat_no}_{zone_name}",
                            x=z["x"], y=z["y"], w=z["w"], h=z["h"],
                            notes=z.get("notes", "")
                        )
        return result

    def get_all_global_zones(self) -> Dict[str, ROIZone]:
        """Get all global ROI zones."""
        result = {}
        for name, z in self.global_zones.items():
            result[name] = ROIZone(name=name, x=z["x"], y=z["y"], w=z["w"], h=z["h"], notes=z.get("notes", ""))
        return result
    
    def get_seat_position_name(self, seat_no: int) -> Optional[str]:
        """Get position name for a seat (e.g., 'seat_top', 'seat_left')."""
        for seat in self.seats:
            if seat.get("seat_no") == seat_no:
                return seat.get("position_name")
        return None

    def get_stage_by_color(self, color: str) -> str:
        """Map color to stage code."""
        color_map = self.derived_rules.get("stage_by_banner_color", {})
        return color_map.get(color, "unknown")

    def get_table_sizes(self) -> List[int]:
        """Get supported table sizes."""
        return self.derived_rules.get("table_size_supported", [6, 8])

    def get_stack_buckets(self) -> List[str]:
        """Get stack bucket definitions."""
        return self.derived_rules.get("stack_buckets_bb", [])

    @property
    def template_id(self) -> str:
        return f"{self.room}_{self.layout_code}"


def load_roi_template(path: str) -> ROITemplate:
    """Load ROI template from JSON file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"ROI template not found: {path}")
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)
    return ROITemplate(data)


# Legacy compatibility
ROIRegistry = Dict[str, Any]


def load_roi_registry() -> ROIRegistry:
    """Legacy function for compatibility."""
    return {}
