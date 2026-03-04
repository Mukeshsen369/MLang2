# mlang/engine/fileio.py — MLang File I/O Engine
#
# Natural language file operations:
#   read grades from grades.csv
#   save employees to report.json
#   load config from config.json
#   write "hello world" to output.txt
#   append result to log.txt
#   export scores as csv
#   import data.json as products

import os
import json
import csv
import re

# All user files live here
FILES_DIR = os.path.join(os.path.dirname(__file__), "../data/files")


def ensure_dir():
    os.makedirs(FILES_DIR, exist_ok=True)


def resolve_path(filename: str) -> str:
    """Return absolute path for a filename. If no extension, try .json then .csv then .txt."""
    ensure_dir()
    if os.path.isabs(filename):
        return filename
    base = os.path.join(FILES_DIR, filename)
    if os.path.exists(base):
        return base
    for ext in [".json", ".csv", ".txt"]:
        candidate = base if base.endswith(ext) else base + ext
        if os.path.exists(candidate):
            return candidate
    return base  # Will be created if writing


class FileIO:
    def __init__(self, memory):
        self.memory = memory

    # ─────────────────────────────────────────
    # READ
    # ─────────────────────────────────────────

    def read(self, filename: str, as_name: str = None) -> bool:
        """
        Read a file and store it in memory.
        CSV  → stored as table (and list if numeric)
        JSON → stored as variable/list/table depending on structure
        TXT  → stored as variable (string)
        """
        path = resolve_path(filename)
        if not os.path.exists(path):
            print(f"[File] File not found: \"{filename}\"")
            print(f"        Expected location: {path}")
            return False

        name = as_name or self._name_from_file(filename)
        ext  = os.path.splitext(path)[1].lower()

        try:
            if ext == ".csv":
                return self._read_csv(path, name)
            elif ext == ".json":
                return self._read_json(path, name)
            else:
                return self._read_text(path, name)
        except Exception as e:
            print(f"[File] Error reading \"{filename}\": {e}")
            return False

    def _read_csv(self, path: str, name: str) -> bool:
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        if not rows:
            print(f"[File] CSV \"{path}\" is empty.")
            return False

        # Convert numeric strings to numbers
        clean_rows = []
        for row in rows:
            clean = {}
            for k, v in row.items():
                try:
                    num = float(v.strip())
                    clean[k] = int(num) if num == int(num) else num
                except (ValueError, AttributeError):
                    clean[k] = v.strip() if isinstance(v, str) else v
            clean_rows.append(clean)

        self.memory.set_table(name, clean_rows)

        # Also create flat list if single numeric column
        cols = list(clean_rows[0].keys())
        if len(cols) == 1:
            vals = [row[cols[0]] for row in clean_rows]
            if all(isinstance(v, (int, float)) for v in vals):
                self.memory.set_list(name, vals)
                print(f"[File] Read {len(vals)} values from \"{os.path.basename(path)}\" → list \"{name}\"")
                return True

        print(f"[File] Read {len(clean_rows)} rows from \"{os.path.basename(path)}\" → table \"{name}\"")
        print(f"        Columns: {', '.join(cols)}")
        return True

    def _read_json(self, path: str, name: str) -> bool:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, list):
            if data and isinstance(data[0], dict):
                self.memory.set_table(name, data)
                print(f"[File] Read {len(data)} records from JSON → table \"{name}\"")
            else:
                self.memory.set_list(name, data)
                print(f"[File] Read {len(data)} items from JSON → list \"{name}\"")
        elif isinstance(data, dict):
            # Each key becomes a variable
            for k, v in data.items():
                if isinstance(v, (int, float, str, bool)):
                    self.memory.set_variable(k, v)
                elif isinstance(v, list):
                    self.memory.set_list(k, v)
            print(f"[File] Read config from JSON → {len(data)} variable(s) set")
            for k, v in data.items():
                if isinstance(v, (int, float, str)):
                    print(f"        {k} = {v}")
        else:
            self.memory.set_variable(name, str(data))
            print(f"[File] Read JSON value → {name} = {data}")
        return True

    def _read_text(self, path: str, name: str) -> bool:
        with open(path, encoding="utf-8") as f:
            content = f.read().strip()
        self.memory.set_variable(name, content)
        lines = content.count("\n") + 1
        print(f"[File] Read {lines} line(s) from \"{os.path.basename(path)}\" → \"{name}\"")
        return True

    # ─────────────────────────────────────────
    # WRITE / SAVE
    # ─────────────────────────────────────────

    def write(self, data_name: str, filename: str, mode: str = "w") -> bool:
        """
        Save a memory value to a file.
        Auto-detects format from extension.
        mode: "w" = overwrite, "a" = append
        """
        ensure_dir()
        path = os.path.join(FILES_DIR, filename)
        if not os.path.splitext(filename)[1]:
            # Infer extension
            if self.memory.has_table(data_name) or self.memory.has_list(data_name):
                path += ".json"
            else:
                path += ".txt"

        ext = os.path.splitext(path)[1].lower()

        try:
            if self.memory.has_table(data_name):
                return self._write_table(self.memory.get_table(data_name), path, ext, mode)
            elif self.memory.has_list(data_name):
                return self._write_list(self.memory.get_list(data_name), path, ext, mode)
            elif self.memory.has_variable(data_name):
                val = self.memory.get_variable(data_name)
                return self._write_value(val, path, ext, mode)
            else:
                # Treat data_name as a literal string
                return self._write_value(data_name, path, ".txt", mode)
        except Exception as e:
            print(f"[File] Error writing to \"{filename}\": {e}")
            return False

    def _write_table(self, rows: list, path: str, ext: str, mode: str) -> bool:
        if ext == ".csv":
            if not rows:
                print("[File] Nothing to write — table is empty.")
                return False
            cols = list(rows[0].keys())
            write_mode = mode if mode == "a" else "w"
            with open(path, write_mode, newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=cols)
                if write_mode == "w" or not os.path.exists(path):
                    writer.writeheader()
                writer.writerows(rows)
        else:
            with open(path, mode, encoding="utf-8") as f:
                json.dump(rows, f, indent=2, default=str)

        print(f"[File] Saved {len(rows)} rows → \"{os.path.basename(path)}\"")
        return True

    def _write_list(self, items: list, path: str, ext: str, mode: str) -> bool:
        if ext == ".csv":
            with open(path, mode, newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                for item in items:
                    writer.writerow([item])
        elif ext == ".txt":
            with open(path, mode, encoding="utf-8") as f:
                f.write("\n".join(str(x) for x in items) + "\n")
        else:
            with open(path, mode, encoding="utf-8") as f:
                json.dump(items, f, indent=2, default=str)

        print(f"[File] Saved {len(items)} items → \"{os.path.basename(path)}\"")
        return True

    def _write_value(self, value, path: str, ext: str, mode: str) -> bool:
        if ext == ".json":
            with open(path, mode, encoding="utf-8") as f:
                json.dump(value, f, indent=2, default=str)
        else:
            with open(path, mode, encoding="utf-8") as f:
                f.write(str(value) + "\n")

        print(f"[File] Saved → \"{os.path.basename(path)}\"")
        return True

    def append(self, data_name: str, filename: str) -> bool:
        return self.write(data_name, filename, mode="a")

    # ─────────────────────────────────────────
    # LIST FILES
    # ─────────────────────────────────────────

    def list_files(self):
        ensure_dir()
        files = os.listdir(FILES_DIR)
        if not files:
            print("[File] No files saved yet.")
            return
        print(f"[File] Saved files ({len(files)}):")
        for f in sorted(files):
            path = os.path.join(FILES_DIR, f)
            size = os.path.getsize(path)
            print(f"  {f}  ({size} bytes)")

    def delete_file(self, filename: str) -> bool:
        path = resolve_path(filename)
        if os.path.exists(path):
            os.remove(path)
            print(f"[File] Deleted \"{filename}\".")
            return True
        print(f"[File] File not found: \"{filename}\".")
        return False

    # ─────────────────────────────────────────
    # CREATE DEMO FILES (for testing)
    # ─────────────────────────────────────────

    def create_sample_files(self):
        ensure_dir()
        # grades.csv
        csv_path = os.path.join(FILES_DIR, "grades.csv")
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["student", "score", "grade"])
            w.writerows([
                ["Alice",   92, "A"], ["Bob",   78, "B+"],
                ["Charlie", 95, "A+"], ["Diana",  61, "D"],
                ["Eve",     88, "B+"], ["Frank",  74, "C+"],
            ])

        # config.json
        cfg_path = os.path.join(FILES_DIR, "config.json")
        with open(cfg_path, "w") as f:
            json.dump({
                "max_temperature": 40,
                "min_pressure": 100,
                "alert_threshold": 90,
                "project": "MLang Demo",
                "version": 3
            }, f, indent=2)

        # numbers.txt
        txt_path = os.path.join(FILES_DIR, "numbers.txt")
        with open(txt_path, "w") as f:
            f.write("\n".join(str(x) for x in [10, 25, 33, 47, 52, 68, 79, 81, 90]))

        print(f"[File] Created sample files: grades.csv, config.json, numbers.txt")
        print(f"        Location: {FILES_DIR}")

    # ─────────────────────────────────────────
    # HELPERS
    # ─────────────────────────────────────────

    def _name_from_file(self, filename: str) -> str:
        base = os.path.basename(filename)
        name = os.path.splitext(base)[0]
        return re.sub(r"[^a-zA-Z0-9_]", "_", name)
