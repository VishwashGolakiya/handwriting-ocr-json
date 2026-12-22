"""Desktop viewer for searchable OCR text, labeled boxes, and JSON output."""

from __future__ import annotations

import argparse
import json
import queue
import subprocess
import sys
import threading
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageDraw, ImageFont, ImageTk

from ocr_table import IMAGE_SUFFIXES, validate_cells


PROJECT_DIR = Path(__file__).resolve().parent


def read_image(path: Path) -> Image.Image:
    """Read pixels the same way as the command-line OCR tool."""
    pixels = cv2.imread(str(path))
    if pixels is None:
        raise ValueError(f"Cannot read image: {path}")
    return Image.fromarray(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB))


def text_entries(rows: list[list[dict]]) -> list[dict]:
    """Keep nonempty cells with their row, column, text, and rectangle."""
    return [
        {"row": row_number, "column": column_number, "text": cell["text"],
         "box": cell["bounding_box"]}
        for row_number, row in enumerate(rows, 1)
        for column_number, cell in enumerate(row, 1)
        if cell["text"].strip()
    ]


def save_labeled_image(image: Image.Image, entries: list[dict], path: Path) -> None:
    """Save an image with each recognized text string beside its rectangle."""
    preview = image.copy()
    draw = ImageDraw.Draw(preview)
    try:
        font = ImageFont.truetype("arial.ttf", max(12, min(image.width, image.height) // 65))
    except OSError:
        font = ImageFont.load_default()
    stroke = max(2, min(image.width, image.height) // 500)
    for entry in entries:
        box = entry["box"]
        x0, y0, x1, y1 = (box[key] for key in ("x_min", "y_min", "x_max", "y_max"))
        draw.rectangle((x0, y0, x1, y1), outline=(22, 155, 55), width=stroke)
        label = entry["text"].replace("\n", " ").strip()
        if len(label) > 60:
            label = label[:57] + "..."
        left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
        label_width, label_height = right - left, bottom - top
        label_x = max(0, min(x0, image.width - label_width - 6))
        label_y = max(0, y0 - label_height - 6)
        if label_y == 0 and y0 < label_height + 6:
            label_y = min(image.height - label_height - 4, y0 + 3)
        draw.rectangle((label_x, label_y, label_x + label_width + 5,
                        label_y + label_height + 5), fill=(245, 255, 217))
        draw.text((label_x + 2, label_y + 1 - top), label, fill=(20, 55, 30), font=font)
    path.parent.mkdir(parents=True, exist_ok=True)
    preview.save(path)


class OCRApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Handwriting OCR Viewer")
        self.root.geometry("1250x800")
        self.image_path: Path | None = None
        self.image: Image.Image | None = None
        self.photo = None
        self.rendered_size: tuple[int, int] | None = None
        self.entries: list[dict] = []
        self.visible_indices: list[int] = []
        self.match_indices: set[int] = set()
        self.selected_index: int | None = None
        self.scale = 1.0
        self.fit_mode = True
        self.busy = False
        self.events: queue.Queue = queue.Queue()

        self.output_var = tk.StringVar(value=str(PROJECT_DIR / "gui-output"))
        self.preset_var = tk.StringVar(value="accurate")
        self.search_var = tk.StringVar()
        self.status_var = tk.StringVar(value="Open an image to begin.")

        toolbar = ttk.Frame(root, padding=8)
        toolbar.pack(fill=tk.X)
        ttk.Button(toolbar, text="Open image", command=self.open_image).pack(side=tk.LEFT)
        self.run_button = ttk.Button(toolbar, text="Run OCR", command=self.run_ocr)
        self.run_button.pack(side=tk.LEFT, padx=(8, 0))
        ttk.Button(toolbar, text="Open JSON", command=self.open_json).pack(side=tk.LEFT, padx=(8, 0))
        ttk.Button(toolbar, text="Save labeled image", command=self.save_preview).pack(side=tk.LEFT, padx=(8, 0))
        ttk.Label(toolbar, text="Model:").pack(side=tk.LEFT, padx=(20, 4))
        ttk.Combobox(toolbar, textvariable=self.preset_var, values=("accurate", "fast"),
                     state="readonly", width=10).pack(side=tk.LEFT)
        ttk.Button(toolbar, text="Fit", command=self.fit_image).pack(side=tk.RIGHT)
        ttk.Button(toolbar, text="+", width=3, command=lambda: self.zoom(1.25)).pack(side=tk.RIGHT, padx=3)
        ttk.Button(toolbar, text="−", width=3, command=lambda: self.zoom(0.8)).pack(side=tk.RIGHT)

        location = ttk.Frame(root, padding=(8, 0, 8, 8))
        location.pack(fill=tk.X)
        ttk.Label(location, text="Output folder:").pack(side=tk.LEFT)
        ttk.Entry(location, textvariable=self.output_var).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)
        ttk.Button(location, text="Browse", command=self.choose_output).pack(side=tk.LEFT)

        body = ttk.Panedwindow(root, orient=tk.HORIZONTAL)
        body.pack(fill=tk.BOTH, expand=True, padx=8)
        image_frame = ttk.Frame(body)
        body.add(image_frame, weight=4)
        image_frame.columnconfigure(0, weight=1)
        image_frame.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(image_frame, background="#20252a", highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        xbar = ttk.Scrollbar(image_frame, orient=tk.HORIZONTAL, command=self.canvas.xview)
        ybar = ttk.Scrollbar(image_frame, orient=tk.VERTICAL, command=self.canvas.yview)
        xbar.grid(row=1, column=0, sticky="ew")
        ybar.grid(row=0, column=1, sticky="ns")
        self.canvas.configure(xscrollcommand=xbar.set, yscrollcommand=ybar.set)
        self.canvas.bind("<Configure>", self.on_resize)

        results = ttk.Frame(body, padding=(8, 0, 0, 0))
        body.add(results, weight=1)
        ttk.Label(results, text="Search recognized text").pack(anchor="w")
        ttk.Entry(results, textvariable=self.search_var).pack(fill=tk.X, pady=(3, 8))
        list_frame = ttk.Frame(results)
        list_frame.pack(fill=tk.BOTH, expand=True)
        self.listbox = tk.Listbox(list_frame, activestyle="none", exportselection=False)
        self.listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        list_scroll = ttk.Scrollbar(list_frame, orient=tk.VERTICAL, command=self.listbox.yview)
        list_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.listbox.configure(yscrollcommand=list_scroll.set)
        self.listbox.bind("<<ListboxSelect>>", self.select_result)
        self.search_var.trace_add("write", lambda *_: self.update_search())

        ttk.Label(root, textvariable=self.status_var, padding=8).pack(fill=tk.X)
        self.root.after(100, self.poll_events)

    def choose_output(self) -> None:
        folder = filedialog.askdirectory(title="Choose output folder")
        if folder:
            self.output_var.set(folder)

    def result_dir(self) -> Path:
        return Path(self.output_var.get()).expanduser() / self.preset_var.get()

    def open_image(self) -> None:
        patterns = " ".join(f"*{suffix}" for suffix in sorted(IMAGE_SUFFIXES))
        name = filedialog.askopenfilename(title="Choose an image",
                                          filetypes=[("Images", patterns), ("All files", "*.*")])
        if name:
            self.load_image(Path(name))

    def load_image(self, path: Path) -> None:
        try:
            image = read_image(path)
        except (OSError, ValueError) as error:
            messagebox.showerror("Image error", str(error))
            return
        self.image_path = path
        self.image = image
        self.photo = None
        self.rendered_size = None
        self.entries = []
        self.selected_index = None
        self.fit_mode = True
        self.fit_image()
        self.update_search()
        result = self.result_dir() / f"{path.stem}-grid.json"
        if result.exists():
            self.load_json(result)
        else:
            self.status_var.set(f"Opened {path.name}. Run OCR or open an existing JSON result.")

    def open_json(self) -> None:
        if self.image_path is None:
            messagebox.showinfo("Open image first", "Choose the source image before its JSON result.")
            return
        name = filedialog.askopenfilename(title="Choose OCR JSON", initialdir=str(self.result_dir()),
                                          filetypes=[("JSON", "*.json"), ("All files", "*.*")])
        if name:
            self.load_json(Path(name))

    def load_json(self, path: Path) -> bool:
        if self.image is None:
            return False
        try:
            rows = json.loads(path.read_text(encoding="utf-8"))
            validate_cells(rows, self.image.width, self.image.height)
            entries = text_entries(rows)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
            messagebox.showerror("JSON error", str(error))
            return False
        self.entries = entries
        self.selected_index = None
        self.update_search()
        self.status_var.set(f"Loaded {len(entries)} text boxes from {path.name}.")
        return True

    def run_ocr(self) -> None:
        if self.image_path is None:
            messagebox.showinfo("Open image first", "Choose an image to process.")
            return
        if self.busy:
            return
        image_path = self.image_path
        destination = self.result_dir()
        preset = self.preset_var.get()
        self.busy = True
        self.run_button.configure(state=tk.DISABLED)
        self.status_var.set(f"Running {preset} OCR on {image_path.name}... This may take a while.")

        def worker() -> None:
            command = [sys.executable, "-B", str(PROJECT_DIR / "ocr_table.py"),
                       str(image_path), "--output-dir", str(destination),
                       "--preset", preset]
            try:
                result = subprocess.run(command, cwd=PROJECT_DIR, capture_output=True,
                                        text=True, errors="replace", check=False)
                self.events.put((image_path, destination, result.returncode,
                                 result.stdout, result.stderr))
            except OSError as error:
                self.events.put((image_path, destination, 1, "", str(error)))

        threading.Thread(target=worker, daemon=True).start()

    def poll_events(self) -> None:
        while True:
            try:
                image_path, destination, code, stdout, stderr = self.events.get_nowait()
            except queue.Empty:
                break
            self.busy = False
            self.run_button.configure(state=tk.NORMAL)
            if code:
                detail = (stderr or stdout).strip()[-2500:]
                self.status_var.set("OCR failed. See the error dialog.")
                messagebox.showerror("OCR failed", detail or "The OCR process exited with an error.")
            elif image_path == self.image_path:
                result = destination / f"{image_path.stem}-grid.json"
                if not self.load_json(result):
                    continue
                try:
                    preview = destination / f"{image_path.stem}-labeled.png"
                    save_labeled_image(self.image, self.entries, preview)
                    self.status_var.set(f"Saved {result.name} and {preview.name} in {destination}.")
                except OSError as error:
                    messagebox.showerror("Preview error", str(error))
            else:
                self.status_var.set(f"OCR finished for {image_path.name} in {destination}.")
        self.root.after(100, self.poll_events)

    def save_preview(self) -> None:
        if self.image is None or not self.entries:
            messagebox.showinfo("No OCR results", "Open a JSON result or run OCR first.")
            return
        default_name = f"{self.image_path.stem}-labeled.png"
        name = filedialog.asksaveasfilename(title="Save labeled image", defaultextension=".png",
                                            initialfile=default_name,
                                            filetypes=[("PNG image", "*.png")])
        if name:
            try:
                save_labeled_image(self.image, self.entries, Path(name))
            except OSError as error:
                messagebox.showerror("Save error", str(error))
            else:
                self.status_var.set(f"Saved labeled image to {name}.")

    def update_search(self) -> None:
        query = self.search_var.get().strip().casefold()
        self.visible_indices = [index for index, entry in enumerate(self.entries)
                                if not query or query in entry["text"].casefold()]
        self.match_indices = set(self.visible_indices) if query else set()
        self.listbox.delete(0, tk.END)
        for index in self.visible_indices:
            entry = self.entries[index]
            self.listbox.insert(tk.END, f"{entry['row']}:{entry['column']}  {entry['text']}")
        self.render()
        if query:
            self.status_var.set(f"{len(self.visible_indices)} matching text boxes for '{self.search_var.get()}'.")

    def select_result(self, _event=None) -> None:
        selection = self.listbox.curselection()
        if not selection:
            return
        self.selected_index = self.visible_indices[selection[0]]
        self.render()
        box = self.entries[self.selected_index]["box"]
        full_width = max(1, self.image.width * self.scale)
        full_height = max(1, self.image.height * self.scale)
        self.canvas.xview_moveto(max(0, (box["x_min"] * self.scale - self.canvas.winfo_width() / 3) / full_width))
        self.canvas.yview_moveto(max(0, (box["y_min"] * self.scale - self.canvas.winfo_height() / 3) / full_height))

    def on_resize(self, _event=None) -> None:
        if self.fit_mode:
            self.fit_image()

    def fit_image(self) -> None:
        if self.image is None:
            return
        width = max(1, self.canvas.winfo_width() - 8)
        height = max(1, self.canvas.winfo_height() - 8)
        self.scale = max(0.05, min(width / self.image.width, height / self.image.height, 1.0))
        self.fit_mode = True
        self.render()

    def zoom(self, factor: float) -> None:
        if self.image is None:
            return
        self.scale = max(0.05, min(4.0, self.scale * factor))
        self.fit_mode = False
        self.render()

    def render(self) -> None:
        self.canvas.delete("all")
        if self.image is None:
            return
        width = max(1, round(self.image.width * self.scale))
        height = max(1, round(self.image.height * self.scale))
        if self.photo is None or self.rendered_size != (width, height):
            resized = self.image.resize((width, height), Image.Resampling.LANCZOS)
            self.photo = ImageTk.PhotoImage(resized, master=self.root)
            self.rendered_size = (width, height)
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.photo)
        self.canvas.configure(scrollregion=(0, 0, width, height))
        for index, entry in enumerate(self.entries):
            box = entry["box"]
            x0, y0, x1, y1 = (box[key] * self.scale for key in
                              ("x_min", "y_min", "x_max", "y_max"))
            color = "#2479e0" if index == self.selected_index else (
                "#ef8d21" if index in self.match_indices else "#1aab4d")
            self.canvas.create_rectangle(x0, y0, x1, y1, outline=color, width=2)
            label = entry["text"].replace("\n", " ")
            if len(label) > 34:
                label = label[:31] + "..."
            label_id = self.canvas.create_text(x0 + 2, max(0, y0 - 17), anchor=tk.NW,
                                               text=label, fill="#162622", font=("Segoe UI", 9))
            bounds = self.canvas.bbox(label_id)
            if bounds:
                background = self.canvas.create_rectangle(
                    bounds[0] - 2, bounds[1] - 1, bounds[2] + 2, bounds[3] + 1,
                    fill="#f0ffe3", outline=color)
                self.canvas.tag_lower(background, label_id)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="Open a source image on startup")
    parser.add_argument("--json", type=Path, help="Load existing OCR JSON for --image")
    parser.add_argument("--output-dir", type=Path, help="Default folder for new GUI results")
    parser.add_argument("--preset", choices=("accurate", "fast"), default="accurate")
    args = parser.parse_args(argv)
    if args.json and not args.image:
        parser.error("--json requires --image")
    for label, path in (("--image", args.image), ("--json", args.json)):
        if path is not None and not path.is_file():
            parser.error(f"{label} must be an existing file: {path}")
    root = tk.Tk()
    app = OCRApp(root)
    app.preset_var.set(args.preset)
    if args.output_dir:
        app.output_var.set(str(args.output_dir))
    if args.image:
        app.load_image(args.image)
    if args.json:
        app.load_json(args.json)
    root.mainloop()


if __name__ == "__main__":
    main()
