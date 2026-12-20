"""Incremental Tk tables. Rows stay in the analysis report until their tab is used."""


class ReportTables:
    """Bind detail tables to the notebook and keep at most one pending Tk job."""

    BATCH_SIZE = 96

    def __init__(self, notebook, *tables):
        self.notebook = notebook
        self.tables = {str(tab): (tree, key, formatter) for tab, tree, key, formatter in tables}
        self.report = None
        self.offsets = {}
        self.job = None
        notebook.bind("<<NotebookTabChanged>>", self._resume, add="+")

    def cancel(self):
        if self.job is not None:
            self.notebook.after_cancel(self.job)
            self.job = None

    def reset(self, report=None):
        """Never append rows from an old model after a failed import or reanalysis."""
        self.cancel()
        self.report = dict(report) if report is not None else None
        for tree, key, formatter in self.tables.values():
            tree.delete(*tree.get_children())
            self.offsets[key] = 0
            if report is not None and len(report[key]) <= self.BATCH_SIZE:
                self._append(tree, key, formatter)
        self._resume()

    def _append(self, tree, key, formatter):
        rows = self.report[key]
        start = self.offsets[key]
        stop = min(start + self.BATCH_SIZE, len(rows))
        for index in range(start, stop):
            tree.insert("", "end", iid=str(index), values=formatter(rows[index]))
        self.offsets[key] = stop
        return stop < len(rows)

    def replace_rows(self, tab, rows):
        """Filter one table without recomputing statistics or resetting other tabs."""
        if self.report is None:
            return
        tree, key, formatter = self.tables[str(tab)]
        self.cancel()
        tree.delete(*tree.get_children())
        self.offsets[key] = 0
        self.report[key] = rows
        if len(rows) <= self.BATCH_SIZE:
            self._append(tree, key, formatter)
        self._resume()

    def _resume(self, event=None):
        self.cancel()
        self._next_batch()

    def _next_batch(self):
        self.job = None
        if self.report is None:
            return
        table = self.tables.get(self.notebook.select())
        if table and self._append(*table):
            # Give input, scrolling and model changes a turn between batches.
            self.job = self.notebook.after(1, self._next_batch)
