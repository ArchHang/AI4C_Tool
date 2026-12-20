"""Read-only, selectable compatibility checks for a single import attempt."""

import json
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .i18n import labels, tr


_STATUS = labels({
    "passed": ("通过", "#116946"),
    "failed": ("未通过", "#af3026"),
    "needs_input": ("待补充", "#985403"),
    "review": ("待确认", "#985403"),
    "not_run": ("未检查", "#60718a"),
})
_PATH_LABELS = labels({
    "potential": ("待确认    路径记录不完整", "review"),
    "info": ("说明    本次涉及的代码或模块声明", "note"),
    "inactive": ("本次前向未执行    更换入口或输入尺寸后请重新检查", "muted"),
})


class CheckView(ttk.Frame):
    """Show confirmed failures separately from optional static source hints."""

    def __init__(self, parent, retry):
        super().__init__(parent, padding=10)
        self.report = None
        top = ttk.Frame(self)
        top.pack(fill="x", pady=(0, 9))
        self.heading = ttk.Label(top, font=("Microsoft YaHei UI", 12, "bold"))
        self.heading.pack(side="left")
        ttk.Button(top, text=tr("保存 JSON…"), command=self.save).pack(side="right")
        self.retry = ttk.Button(top, text=tr("返回导入向导…"), command=retry)
        self.body = tk.Text(self, state="disabled", bg="white", fg="#16263f",
                            font=("Microsoft YaHei UI", 10), relief="flat", padx=14,
                            pady=10, wrap="char", width=30, height=10, spacing3=3)
        bar = ttk.Scrollbar(self, orient="vertical", command=self.body.yview)
        self.body.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        self.body.pack(fill="both", expand=True)
        for code, (_, color) in _STATUS.items():
            self.body.tag_configure(code, foreground=color,
                                    font=("Microsoft YaHei UI", 10, "bold"), spacing1=8)
        self.body.tag_configure("muted", foreground="#536782")
        self.body.tag_configure("note", foreground="#225dcc", spacing1=6)

    def show(self, report: dict | None, *, retry: bool = False) -> None:
        """Replace every field, including evidence from a previous attempt."""
        self.report = report
        self.retry.pack_forget()
        self.body.configure(state="normal")
        self.body.delete("1.0", "end")
        self.heading.configure(text=report["title"] if report else "")
        if report:
            if retry:
                self.retry.pack(side="right", padx=7)
            self._write(report)
        self.body.configure(state="disabled")
        self.body.yview_moveto(0)

    def _write(self, report: dict) -> None:
        append = self.body.insert
        names = [report.get(key) for key in ("weights_file", "factory", "file")]
        append("end", "   ·   ".join(filter(None, names)) + "\n", "muted")
        append("end", report["action"] + "\n", "note")
        for item in report["checks"]:
            code = item["status"]
            title = f"{_STATUS[code][0]}    {item['name']}"
            if code == "failed":
                title = tr("已确认阻塞    ") + item["name"]
            if item.get("location"):
                title += "    " + item["location"]
            append("end", title + "\n", code)
            if item.get("detail"):
                append("end", item["detail"] + "\n")
            for issue in item.get("issues", []):
                append("end", tr("{0} {1} 项（最多列出 5 项，文件 → 原模型）\n", issue['kind'], issue['count']))
                for example in issue["examples"]:
                    append("end", f"    {example}\n", "muted")
        # The failed stage above already contains the blocking node and line.
        for status, (title, tag) in _PATH_LABELS.items():
            rows = [row for row in report.get("path_checks", [])
                    if row["status"] == status]
            if rows:
                append("end", title + "\n", tag)
                for row in rows:
                    append("end", f"{row['location']}    {row['detail']}\n", "muted")
        if report.get("source_hints"):
            append("end", tr("源码提示    扫描范围为整份文件，可能包含未执行的分支。\n"), "review")
            append("end", "\n".join(report["source_hints"]) + "\n", "muted")

    def save(self) -> None:
        """Keep the standalone report small and never replace an existing file."""
        if not self.report:
            return
        file = filedialog.asksaveasfilename(parent=self, title=tr("另存兼容性报告（新文件名）"),
                                            initialfile="compatibility.json",
                                            defaultextension=".json", filetypes=[("JSON", "*.json")])
        if not file:
            return
        try:
            if Path(file).suffix.lower() != ".json":
                raise ValueError(tr("请使用 .json 文件名。"))
            text = json.dumps(self.report, indent=2, ensure_ascii=False, allow_nan=False)
            with Path(file).open("x", encoding="utf-8") as stream:
                stream.write(text + "\n")
        except (OSError, ValueError) as error:
            messagebox.showerror(tr("无法保存报告"), str(error), parent=self)
