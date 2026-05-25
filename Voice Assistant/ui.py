"""
ui.py — Minimal Tkinter Chat UI for Gourmet Bistro Voice Assistant

Provides a ChatUI class with:
  - add_message(sender, text)  — appends a chat bubble (sender = "user" | "assistant" | "system")
  - add_state(state_name)      — shows the current state machine state as a small badge
  - set_status(text)           — updates the bottom status bar (e.g. "Listening...", "Speaking...")

All methods are thread-safe (uses root.after() to schedule on the main thread).
Tkinter's mainloop MUST run on the main thread.
"""

import tkinter as tk
from tkinter import font as tkfont

# ── Color Palette ─────────────────────────────────────────────
BG_MAIN      = "#1a1a2e"    # deep navy background
BG_CHAT      = "#16213e"    # slightly lighter chat area
BG_HEADER    = "#0f3460"    # header bar
BG_STATUS    = "#0f3460"    # status bar
BG_USER      = "#e94560"    # user bubble — warm red accent
BG_ASSISTANT = "#1a1a40"    # assistant bubble — dark muted
BG_SYSTEM    = "#533483"    # system messages — purple
BG_STATE     = "#0f3460"    # state badge background
FG_MAIN      = "#eaeaea"    # primary text
FG_DIM       = "#8a8a9a"    # secondary / dimmed text
FG_ACCENT    = "#e94560"    # accent color for highlights
BORDER_COLOR = "#2a2a4a"    # subtle borders


class ChatUI:
    def __init__(self, title="Gourmet Bistro — Voice Assistant"):
        self.root = tk.Tk()
        self.root.title(title)
        self.root.geometry("520x700")
        self.root.minsize(400, 500)
        self.root.configure(bg=BG_MAIN)

        # Try to set a nicer default font; fall back gracefully
        self._body_font = ("Segoe UI", 11)
        self._body_font_bold = ("Segoe UI", 11, "bold")
        self._small_font = ("Segoe UI", 9)
        self._header_font = ("Segoe UI", 14, "bold")
        self._mono_font = ("Consolas", 9)

        self._build_ui()

    # ── UI Construction ───────────────────────────────────────

    def _build_ui(self):
        # Header
        header = tk.Frame(self.root, bg=BG_HEADER, height=50)
        header.pack(fill=tk.X, side=tk.TOP)
        header.pack_propagate(False)

        tk.Label(
            header, text="🍽  Gourmet Bistro", font=self._header_font,
            bg=BG_HEADER, fg=FG_MAIN, anchor="w", padx=16
        ).pack(fill=tk.BOTH, expand=True)

        # Separator line
        tk.Frame(self.root, bg=FG_ACCENT, height=2).pack(fill=tk.X)

        # Chat area — a canvas with a scrollbar for the message list
        chat_container = tk.Frame(self.root, bg=BG_CHAT)
        chat_container.pack(fill=tk.BOTH, expand=True)

        self._canvas = tk.Canvas(
            chat_container, bg=BG_CHAT, highlightthickness=0, bd=0
        )
        self._scrollbar = tk.Scrollbar(
            chat_container, orient=tk.VERTICAL, command=self._canvas.yview,
            bg=BG_MAIN, troughcolor=BG_CHAT, width=8
        )
        self._canvas.configure(yscrollcommand=self._scrollbar.set)

        self._scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self._canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Inner frame that holds all the message widgets
        self._chat_frame = tk.Frame(self._canvas, bg=BG_CHAT)
        self._canvas_window = self._canvas.create_window(
            (0, 0), window=self._chat_frame, anchor="nw"
        )

        # Resize handling
        self._chat_frame.bind("<Configure>", self._on_frame_configure)
        self._canvas.bind("<Configure>", self._on_canvas_configure)

        # Mouse wheel scrolling
        self._canvas.bind_all("<MouseWheel>", self._on_mousewheel)          # Windows
        self._canvas.bind_all("<Button-4>", self._on_mousewheel_linux)      # Linux up
        self._canvas.bind_all("<Button-5>", self._on_mousewheel_linux)      # Linux down

        # Separator
        tk.Frame(self.root, bg=BORDER_COLOR, height=1).pack(fill=tk.X)

        # Status bar
        self._status_frame = tk.Frame(self.root, bg=BG_STATUS, height=32)
        self._status_frame.pack(fill=tk.X, side=tk.BOTTOM)
        self._status_frame.pack_propagate(False)

        self._status_dot = tk.Label(
            self._status_frame, text="●", font=self._small_font,
            bg=BG_STATUS, fg="#4ecca3"
        )
        self._status_dot.pack(side=tk.LEFT, padx=(12, 4))

        self._status_label = tk.Label(
            self._status_frame, text="Initializing...", font=self._small_font,
            bg=BG_STATUS, fg=FG_DIM, anchor="w"
        )
        self._status_label.pack(side=tk.LEFT, fill=tk.X, expand=True)

    # ── Scroll Handling ───────────────────────────────────────

    def _on_frame_configure(self, event):
        self._canvas.configure(scrollregion=self._canvas.bbox("all"))

    def _on_canvas_configure(self, event):
        self._canvas.itemconfig(self._canvas_window, width=event.width)

    def _on_mousewheel(self, event):
        self._canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def _on_mousewheel_linux(self, event):
        if event.num == 4:
            self._canvas.yview_scroll(-3, "units")
        elif event.num == 5:
            self._canvas.yview_scroll(3, "units")

    def _scroll_to_bottom(self):
        self._canvas.update_idletasks()
        self._canvas.yview_moveto(1.0)

    # ── Public API (thread-safe) ──────────────────────────────

    def add_message(self, sender: str, text: str):
        """
        Add a chat message. sender = "user" | "assistant" | "system".
        Thread-safe — can be called from any thread.
        """
        self.root.after(0, self._add_message_impl, sender, text)

    def add_state(self, state_name: str):
        """Show the current state as a small inline badge. Thread-safe."""
        self.root.after(0, self._add_state_impl, state_name)

    def set_status(self, text: str):
        """Update the status bar text. Thread-safe."""
        self.root.after(0, self._set_status_impl, text)

    def run(self):
        """Start the Tkinter mainloop. MUST be called from the main thread."""
        self.root.mainloop()

    def close(self):
        """Destroy the window. Thread-safe."""
        self.root.after(0, self.root.destroy)

    # ── Internal Rendering ────────────────────────────────────

    def _add_message_impl(self, sender, text):
        if sender == "user":
            self._render_bubble(
                label_text="You",
                body_text=text,
                bg=BG_USER,
                label_fg="#ffccd5",
                body_fg=FG_MAIN,
                anchor="e",
                padx_outer=(60, 12),
            )
        elif sender == "assistant":
            self._render_bubble(
                label_text="Bob",
                body_text=text,
                bg=BG_ASSISTANT,
                label_fg=FG_ACCENT,
                body_fg=FG_MAIN,
                anchor="w",
                padx_outer=(12, 60),
                border_color=BORDER_COLOR,
            )
        elif sender == "system":
            self._render_bubble(
                label_text="System",
                body_text=text,
                bg=BG_SYSTEM,
                label_fg="#c9b3e8",
                body_fg=FG_DIM,
                anchor="center",
                padx_outer=(40, 40),
            )

        self._scroll_to_bottom()

    def _render_bubble(self, label_text, body_text, bg, label_fg, body_fg,
                       anchor="w", padx_outer=(12, 12), border_color=None):
        # Outer container for alignment
        row = tk.Frame(self._chat_frame, bg=BG_CHAT)
        row.pack(fill=tk.X, padx=padx_outer, pady=(6, 2))

        # Bubble frame
        if border_color:
            bubble = tk.Frame(row, bg=bg, highlightbackground=border_color,
                              highlightthickness=1, padx=12, pady=8)
        else:
            bubble = tk.Frame(row, bg=bg, padx=12, pady=8)

        if anchor == "e":
            bubble.pack(side=tk.RIGHT)
        elif anchor == "center":
            bubble.pack(anchor="center")
        else:
            bubble.pack(side=tk.LEFT)

        # Sender label
        tk.Label(
            bubble, text=label_text, font=self._body_font_bold,
            bg=bg, fg=label_fg, anchor="w"
        ).pack(anchor="w")

        # Message body — use a Text widget so it wraps properly
        msg = tk.Message(
            bubble, text=body_text, font=self._body_font,
            bg=bg, fg=body_fg, anchor="w", width=320
        )
        msg.pack(anchor="w", pady=(2, 0))

    def _add_state_impl(self, state_name):
        row = tk.Frame(self._chat_frame, bg=BG_CHAT)
        row.pack(fill=tk.X, padx=(12, 12), pady=(2, 2))

        badge = tk.Label(
            row, text=f"  ⚙ {state_name}  ", font=self._mono_font,
            bg=BG_STATE, fg=FG_DIM, padx=6, pady=1
        )
        badge.pack(side=tk.LEFT)

        self._scroll_to_bottom()

    def _set_status_impl(self, text):
        self._status_label.configure(text=text)


# ── Quick test ────────────────────────────────────────────────
if __name__ == "__main__":
    ui = ChatUI()
    ui.run()