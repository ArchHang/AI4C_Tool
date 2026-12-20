"""Accessible hover/focus help, without third-party GUI dependencies."""

import tkinter as tk


class HelpTip:
    def __init__(self, widget, text, delay=300):
        self.widget, self.text, self.delay = widget, text, delay
        self.timer = self.window = None
        for event in ("<Enter>", "<FocusIn>"):
            widget.bind(event, self.schedule, add="+")
        for event in ("<Button-1>", "<Return>", "<space>"):
            widget.bind(event, self.show, add="+")
        for event in ("<Leave>", "<FocusOut>", "<Escape>"):
            widget.bind(event, self.hide, add="+")
        widget.bind("<Destroy>", self._dispose, add="+")

    def _dispose(self, event=None) -> None:
        self.hide()
        self.text = ""  # Drop bound controller methods along with the icon.

    def schedule(self, event=None) -> None:
        if self.timer is None and self.window is None:
            self.timer = self.widget.after(self.delay, self.show)

    def show(self, event=None) -> None:
        """Size the hint off screen and keep it clear of its triggering icon."""
        self._cancel_timer()
        if not self.widget.winfo_exists():
            return
        text = self.text() if callable(self.text) else self.text
        if self.window is not None:
            if self._text == text:
                return
            self.hide()
        self._text = text
        window = self.window = tk.Toplevel(self.widget)
        window.withdraw()
        window.wm_overrideredirect(True)
        window.attributes("-topmost", True)
        screen = self.widget.winfo_screenwidth()
        wrap = min(400, max(120, screen - 48))
        tk.Label(window, text=text, justify="left", wraplength=wrap, bg="#f4fbfc", fg="#24354b",
                 padx=14, pady=12, relief="solid", borderwidth=1,
                 font=("Microsoft YaHei UI", 10)).pack()
        window.update_idletasks()
        if self.window is not window:  # An idle callback may have closed the view.
            return
        x = max(0, min(self.widget.winfo_rootx() + 12, screen - window.winfo_reqwidth() - 6))
        top = self.widget.winfo_rooty()
        y = top + self.widget.winfo_height() + 6
        if y + window.winfo_reqheight() + 6 > self.widget.winfo_screenheight():
            y = max(0, top - window.winfo_reqheight() - 6)
        window.geometry(f"+{x}+{y}")
        window.deiconify()

    def _cancel_timer(self) -> None:
        if self.timer is not None:
            try:
                self.widget.after_cancel(self.timer)
            except tk.TclError:
                pass  # The application may already be destroying the widget.
            self.timer = None

    def hide(self, event=None) -> None:
        self._cancel_timer()
        if self.window is not None:
            try:
                self.window.destroy()
            except tk.TclError:
                pass
            self.window = None


def help_icon(parent, text, background, foreground="#17818d"):
    icon = tk.Canvas(parent, width=21, height=21, bg=background, highlightthickness=0,
                     cursor="hand2", takefocus=1)
    icon.create_oval(3, 3, 18, 18, outline=foreground, width=1.5)
    icon.create_text(10.5, 10.5, text="!", fill=foreground, font=("Segoe UI", 10, "bold"))
    tip = HelpTip(icon, text)
    return icon, tip
