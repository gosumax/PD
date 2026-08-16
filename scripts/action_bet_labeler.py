#!/usr/bin/env python
"""Small, checkpointing Tk GUI for human action/bet ROI labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Any

from PIL import Image, ImageTk


LABELS = (
    ("FOLD", "F"),
    ("CHECK", "K"),
    ("CALL", "C"),
    ("BET", "B"),
    ("RAISE", "R"),
    ("ALL_IN", "A"),
    ("NO_ACTION", "N"),
    ("ANIMATION", "M"),
    ("UNREADABLE", "U"),
    ("OTHER", "O"),
)


def atomic_dump(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


class Labeler:
    def __init__(self, root: tk.Tk, dataset: Path) -> None:
        self.root = root
        self.dataset = dataset.resolve()
        self.labels_path = self.dataset / "labels.json"
        self.payload = json.loads(self.labels_path.read_text(encoding="utf-8"))
        self.samples = self.payload["samples"]
        if not self.samples:
            raise ValueError("Dataset has no samples")
        self.index = next((i for i, row in enumerate(self.samples) if row.get("label") == "UNLABELED"), 0)
        self.photo: ImageTk.PhotoImage | None = None
        self.amount_text = tk.StringVar()
        self.amount_value = tk.StringVar()
        self.notes = tk.StringVar()
        self.status = tk.StringVar()
        self.meta = tk.StringVar()
        self._build()
        self._bind()
        self.show()

    def _build(self) -> None:
        self.root.title("PokerDom action_bet human labeler")
        self.root.geometry("1120x780")
        self.root.minsize(850, 650)
        outer = ttk.Frame(self.root, padding=12)
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, textvariable=self.meta, font=("Segoe UI", 11)).pack(fill="x")
        self.image_label = ttk.Label(outer, anchor="center", relief="solid")
        self.image_label.pack(fill="both", expand=True, pady=10)

        labels = ttk.Frame(outer)
        labels.pack(fill="x")
        for label, shortcut in LABELS:
            ttk.Button(labels, text=f"{label} [{shortcut}]", command=lambda value=label: self.assign(value)).pack(
                side="left", padx=2, pady=2
            )

        fields = ttk.Frame(outer)
        fields.pack(fill="x", pady=8)
        ttk.Label(fields, text="Amount text").grid(row=0, column=0, sticky="w")
        ttk.Entry(fields, textvariable=self.amount_text, width=18).grid(row=0, column=1, padx=5)
        ttk.Label(fields, text="Amount value").grid(row=0, column=2, sticky="w")
        ttk.Entry(fields, textvariable=self.amount_value, width=18).grid(row=0, column=3, padx=5)
        ttk.Label(fields, text="Notes").grid(row=0, column=4, sticky="w")
        ttk.Entry(fields, textvariable=self.notes).grid(row=0, column=5, padx=5, sticky="ew")
        fields.columnconfigure(5, weight=1)

        navigation = ttk.Frame(outer)
        navigation.pack(fill="x")
        ttk.Button(navigation, text="Previous [Left]", command=self.previous).pack(side="left")
        ttk.Button(navigation, text="Save [Ctrl+S]", command=self.save_current).pack(side="left", padx=5)
        ttk.Button(navigation, text="Skip / Next [Space/Right]", command=self.next).pack(side="left")
        ttk.Label(navigation, textvariable=self.status).pack(side="right")

    def _bind(self) -> None:
        self.root.bind("<Left>", lambda _e: self.previous())
        self.root.bind("<Right>", lambda _e: self.next())
        self.root.bind("<space>", lambda _e: self.next())
        self.root.bind("<Control-s>", lambda _e: self.save_current())
        for label, shortcut in LABELS:
            self.root.bind(shortcut.lower(), lambda e, value=label: self._shortcut(e, value))
            self.root.bind(shortcut.upper(), lambda e, value=label: self._shortcut(e, value))
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def _shortcut(self, event: tk.Event, label: str) -> None:
        if isinstance(event.widget, (tk.Entry, ttk.Entry)):
            return
        self.assign(label)

    def show(self) -> None:
        row = self.samples[self.index]
        image = Image.open(self.dataset / row["roi_path"]).convert("RGB")
        scale = min(6.0, 920 / image.width, 480 / image.height)
        image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.Resampling.NEAREST)
        self.photo = ImageTk.PhotoImage(image)
        self.image_label.configure(image=self.photo)
        delta = row.get("stack_delta")
        self.meta.set(
            f"{self.index + 1}/{len(self.samples)}  {row['sample_id']}\n"
            f"{row['hand']}  {row['street']}  seat{row['seat']}  {row.get('nick_if_known') or '?'}  "
            f"t={row['timestamp']:.3f}s  frame={row['frame']}  phase={row.get('phase')}  expected_actor={row.get('expected_actor')}\n"
            f"stack {row.get('stack_before')} -> {row.get('stack_after')} (delta {delta}); "
            f"current bet {row.get('current_bet_before')}; contribution {row.get('street_contribution_before')}"
        )
        self.amount_text.set(str(row.get("amount_text") or ""))
        self.amount_value.set("" if row.get("amount_value") is None else str(row["amount_value"]))
        self.notes.set(str(row.get("notes") or ""))
        labeled = sum(sample.get("label") != "UNLABELED" for sample in self.samples)
        self.status.set(f"Label: {row.get('label')} | labeled {labeled}/{len(self.samples)}")

    def _read_amount_value(self) -> int | float | None:
        text = self.amount_value.get().strip().replace(" ", "").replace(",", "")
        if not text:
            return None
        try:
            value = float(text)
        except ValueError as exc:
            raise ValueError("Amount value must be numeric or blank") from exc
        return int(value) if value.is_integer() else value

    def save_current(self, label: str | None = None) -> bool:
        try:
            amount_value = self._read_amount_value()
        except ValueError as exc:
            messagebox.showerror("Invalid amount", str(exc))
            return False
        row = self.samples[self.index]
        if label is not None:
            row["label"] = label
            row["confidence"] = 1.0
            row["label_source"] = "human"
        row["amount_text"] = self.amount_text.get().strip()
        row["amount_value"] = amount_value
        row["notes"] = self.notes.get().strip()
        atomic_dump(self.labels_path, self.payload)
        self.status.set(f"Saved {row['sample_id']} as {row.get('label')}")
        return True

    def assign(self, label: str) -> None:
        if self.save_current(label):
            self.next(save=False)

    def next(self, save: bool = True) -> None:
        if save and not self.save_current():
            return
        self.index = min(len(self.samples) - 1, self.index + 1)
        self.show()

    def previous(self) -> None:
        if not self.save_current():
            return
        self.index = max(0, self.index - 1)
        self.show()

    def close(self) -> None:
        if self.save_current():
            self.root.destroy()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    args = parser.parse_args()
    root = tk.Tk()
    try:
        Labeler(root, args.dataset)
    except Exception as exc:
        root.destroy()
        raise SystemExit(str(exc)) from exc
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
