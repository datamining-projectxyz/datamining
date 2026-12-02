


from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import joblib

try:
    from models.classifier import ContentBasedRecommender
except ModuleNotFoundError:
    from .models.classifier import ContentBasedRecommender


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"


def build_app() -> ContentBasedRecommender:
    model_path = ARTIFACT_DIR / "recommendation_model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(
            "Eğitilmiş model bulunamadı: {}. Önce Pipeline.py dosyasını çalıştırın.".format(
                model_path
            )
        )
    payload = joblib.load(model_path)
    return payload["recommender"]


class RecommendationApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Book Recommendation System")
        self.root.geometry("900x700")

        tk.Label(
            root,
            text="Choose 5 books you like, and similar books will be recommended.",
            font=("Segoe UI", 14, "bold"),
        ).pack(pady=(12, 4))

        search_frame = tk.Frame(root)
        search_frame.pack(fill="x", padx=16)
        tk.Label(search_frame, text="Search books:").pack(side="left")
        self.search_value = tk.StringVar()
        self.search_value.trace_add("write", self.schedule_filter_books)
        tk.Entry(search_frame, textvariable=self.search_value).pack(
            side="left",
            fill="x",
            expand=True,
            padx=(8, 0),
        )

        selection_frame = tk.Frame(root)
        selection_frame.pack(fill="both", expand=True, padx=16, pady=8)
        self.book_canvas = tk.Canvas(
            selection_frame,
            highlightthickness=0,
        )
        scrollbar = ttk.Scrollbar(
            selection_frame,
            orient="vertical",
            command=self.book_canvas.yview,
        )
        self.book_canvas.configure(yscrollcommand=scrollbar.set)
        self.book_canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self.checkbox_frame = tk.Frame(self.book_canvas)
        self.checkbox_window = self.book_canvas.create_window(
            (0, 0),
            window=self.checkbox_frame,
            anchor="nw",
        )
        self.checkbox_frame.bind(
            "<Configure>",
            lambda _event: self.book_canvas.configure(
                scrollregion=self.book_canvas.bbox("all")
            ),
        )
        self.book_canvas.bind(
            "<Configure>",
            lambda event: self.book_canvas.itemconfigure(
                self.checkbox_window,
                width=event.width,
            ),
        )
        self.book_canvas.bind(
            "<MouseWheel>",
            lambda event: self.book_canvas.yview_scroll(
                int(-event.delta / 120),
                "units",
            ),
        )
        self.selected_book_ids = set()

        self.selection_status = tk.Label(root, text="0 / 5 books selected", anchor="w")
        self.selection_status.pack(fill="x", padx=16)
        tk.Button(
            root,
            text="Recommend Books Based on My Selection",
            command=self.recommend,
        ).pack(pady=8)

        columns = ("title", "publisher", "language")
        self.table = ttk.Treeview(root, columns=columns, show="headings", height=12)
        self.table.heading("title", text="Title")
        self.table.heading("publisher", text="Publisher")
        self.table.heading("language", text="Language")
        self.table.column("title", width=390)
        self.table.column("publisher", width=180)
        self.table.column("language", width=70)
        self.table.pack(fill="both", expand=True, padx=12, pady=12)

        self.status = tk.Label(root, text="Loading data...", anchor="w")
        self.status.pack(fill="x", padx=16, pady=4)
        self.root.after(100, self.load_model)

    def load_model(self) -> None:
        try:
            self.recommender = build_app()
            self.books_by_label = {}
            title_counts = {}
            for _, book in self.recommender.books.iterrows():
                title = str(book.get("title", "") or "No Title").strip()
                book_id = str(book["book_id"])
                title_counts[title] = title_counts.get(title, 0) + 1
                label = title
                if label in self.books_by_label:
                    label = "{} ({})".format(title, title_counts[title])
                    while label in self.books_by_label:
                        title_counts[title] += 1
                        label = "{} ({})".format(title, title_counts[title])
                self.books_by_label[label] = book_id
            self.all_book_labels = sorted(
                self.books_by_label,
                key=str.casefold,
            )
            self.filter_books()
            self.status.config(
                text="Ready: {} book catalog loaded".format(
                    len(self.all_book_labels)
                )
            )
        except Exception as exc:
            self.status.config(text="Model could not be loaded.")
            messagebox.showerror("Error", str(exc))

    def schedule_filter_books(self, *_args) -> None:
        if hasattr(self, "_filter_after_id"):
            self.root.after_cancel(self._filter_after_id)
        self._filter_after_id = self.root.after(200, self.filter_books)

    def filter_books(self, *_args) -> None:
        if not hasattr(self, "all_book_labels"):
            return
        query = self.search_value.get().strip().casefold()
        visible_book_labels = [
            label
            for label in self.all_book_labels
            if query in label.casefold()
        ]
        for checkbox in self.checkbox_frame.winfo_children():
            checkbox.destroy()

        for label in visible_book_labels:
            book_id = self.books_by_label[label]
            selected = tk.BooleanVar(
                value=book_id in self.selected_book_ids,
            )
            checkbox = tk.Checkbutton(
                self.checkbox_frame,
                text=label,
                variable=selected,
                anchor="w",
                justify="left",
                command=lambda selected_id=book_id, value=selected: self.toggle_book(
                    selected_id,
                    value.get(),
                    value,
                ),
            )
            checkbox.pack(fill="x", anchor="w")
            checkbox.bind("<MouseWheel>", self.on_mousewheel)
        self.book_canvas.yview_moveto(0)
        self.update_selection_count()

    def on_mousewheel(self, event) -> str:
        self.book_canvas.yview_scroll(int(-event.delta / 120), "units")
        return "break"

    def toggle_book(
        self,
        book_id: str,
        selected: bool,
        checkbox_value: tk.BooleanVar,
    ) -> None:
        if selected:
            if len(self.selected_book_ids) >= 5:
                checkbox_value.set(False)
                messagebox.showwarning(
                    "Maximum 5 Books",
                    "You can select at most 5 books to get recommendations.",
                )
                return
            self.selected_book_ids.add(book_id)
        else:
            self.selected_book_ids.discard(book_id)
        self.update_selection_count()

    def update_selection_count(self) -> None:
        self.selection_status.config(
            text="{} / 5 books selected".format(len(self.selected_book_ids))
        )

    def recommend(self) -> None:
        if not hasattr(self, "recommender"):
            messagebox.showwarning("Please Wait", "Model has not been loaded yet.")
            return

        if len(self.selected_book_ids) != 5:
            messagebox.showwarning(
                "Incomplete Selection",
                "Please select exactly 5 books to get recommendations.",
            )
            return
        selected_ids = list(self.selected_book_ids)

        for item in self.table.get_children():
            self.table.delete(item)

        try:
            results = self.recommender.recommend_for_items(selected_ids, k=5)
        except ValueError as exc:
            messagebox.showinfo("No Results", str(exc))
            return

        if results.empty:
            messagebox.showinfo("No Results", "No recommendations found.")
            return

        for _, row in results.iterrows():
            self.table.insert(
                "",
                "end",
                values=(
                    row.get("title", ""),
                    row.get("publisher", ""),
                    row.get("language_code", ""),
w                ),
            )


def main() -> None:
    root = tk.Tk()
    RecommendationApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
