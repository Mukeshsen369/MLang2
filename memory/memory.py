# mlang/memory/memory.py — MLang v3
# Full memory: variables, lists, tables, functions, definitions,
# semantic rules, execution trace, call stack, return values

import json
import os
from copy import deepcopy

MEMORY_FILE = os.path.join(os.path.dirname(__file__), "../data/mlang_memory.json")


class Memory:
    def __init__(self):
        self.variables      = {}
        self.lists          = {}
        self.tables         = {}
        self.definitions    = {}
        self.functions      = {}
        self.semantic_rules = {}
        self.trace          = []
        self.call_stack     = []
        self.return_value   = None
        self.last_result    = None
        self.pipe_data      = None
        self.load()

    def set_variable(self, name, value):
        self.variables[name] = value; self.last_result = value; self.save()
    def get_variable(self, name):
        return self.variables.get(name)
    def has_variable(self, name):
        return name in self.variables
    def all_variables(self):
        return dict(self.variables)
    def delete_variable(self, name):
        self.variables.pop(name, None); self.save()

    def set_list(self, name, items):
        self.lists[name] = list(items); self.last_result = list(items); self.save()
    def get_list(self, name):
        return self.lists.get(name)
    def has_list(self, name):
        return name in self.lists
    def all_lists(self):
        return dict(self.lists)
    def append_to_list(self, name, value):
        if name not in self.lists: self.lists[name] = []
        self.lists[name].append(value); self.save()
    def prepend_to_list(self, name, value):
        if name not in self.lists: self.lists[name] = []
        self.lists[name].insert(0, value); self.save()
    def remove_from_list(self, name, value):
        if name in self.lists:
            try: self.lists[name].remove(value); self.save()
            except ValueError: pass
    def pop_from_list(self, name, index=-1):
        if name in self.lists and self.lists[name]:
            val = self.lists[name].pop(index); self.save(); return val
        return None
    def list_length(self, name):
        return len(self.lists.get(name, []))
    def list_item(self, name, index):
        lst = self.lists.get(name)
        if lst is None: return None
        try: return lst[int(index)]
        except IndexError: return None

    def set_table(self, name, rows):
        self.tables[name] = list(rows); self.save()
    def get_table(self, name):
        return self.tables.get(name)
    def has_table(self, name):
        return name in self.tables
    def add_row(self, name, row):
        if name not in self.tables: self.tables[name] = []
        self.tables[name].append(row); self.save()
    def all_tables(self):
        return dict(self.tables)

    def set_definition(self, name, instruction):
        self.definitions[name] = instruction; self.save()
    def get_definition(self, name):
        return self.definitions.get(name)
    def has_definition(self, name):
        return name in self.definitions
    def all_definitions(self):
        return dict(self.definitions)

    def set_function(self, name, params, body, return_expr=None):
        self.functions[name] = {"params": params, "body": body, "return_expr": return_expr}
        self.save()
    def get_function(self, name):
        return self.functions.get(name)
    def has_function(self, name):
        return name in self.functions
    def all_functions(self):
        return dict(self.functions)

    def set_semantic_rule(self, phrase, variable, operator, value):
        self.semantic_rules[phrase] = {"variable": variable, "operator": operator, "value": value}
        self.save()
    def get_semantic_rule(self, phrase):
        return self.semantic_rules.get(phrase)
    def has_semantic_rule(self, phrase):
        return phrase in self.semantic_rules
    def all_semantic_rules(self):
        return dict(self.semantic_rules)

    def push_call(self, name):
        self.call_stack.append(name)
    def pop_call(self):
        if self.call_stack: self.call_stack.pop()
    def is_in_call(self, name):
        return self.call_stack.count(name) > 0
    def call_depth(self):
        return len(self.call_stack)

    def set_return(self, value):
        self.return_value = value; self.last_result = value
    def get_return(self):
        val = self.return_value; self.return_value = None; return val

    def set_pipe(self, data): self.pipe_data = data
    def get_pipe(self): return self.pipe_data
    def clear_pipe(self): self.pipe_data = None

    def record_trace(self, entry):
        self.trace.append(entry)
    def clear_trace(self):
        self.trace = []
    def get_trace(self):
        return list(self.trace)
    def has_trace(self):
        return len(self.trace) > 0

    def resolve(self, name):
        if name in self.variables: return self.variables[name]
        if name in self.lists: return self.lists[name]
        if name in self.tables: return self.tables[name]
        return None

    def has_any(self, name):
        return name in self.variables or name in self.lists or name in self.tables

    def snapshot_variables(self):
        return deepcopy(self.variables)
    def restore_variables(self, snap):
        self.variables = snap

    def save(self):
        data = {
            "variables": self.variables, "lists": self.lists,
            "tables": self.tables, "definitions": self.definitions,
            "functions": self.functions, "semantic_rules": self.semantic_rules,
        }
        os.makedirs(os.path.dirname(MEMORY_FILE), exist_ok=True)
        with open(MEMORY_FILE, "w") as f:
            json.dump(data, f, indent=2)

    def load(self):
        if not os.path.exists(MEMORY_FILE): return
        try:
            with open(MEMORY_FILE) as f: data = json.load(f)
            self.variables      = data.get("variables", {})
            self.lists          = data.get("lists", {})
            self.tables         = data.get("tables", {})
            self.definitions    = data.get("definitions", {})
            self.functions      = data.get("functions", {})
            self.semantic_rules = data.get("semantic_rules", {})
        except Exception:
            pass

    def clear_all(self):
        self.variables = {}; self.lists = {}; self.tables = {}
        self.definitions = {}; self.functions = {}; self.semantic_rules = {}
        self.trace = []; self.call_stack = []; self.return_value = None
        self.last_result = None; self.pipe_data = None; self.save()

    def show_all(self):
        print("\n[MLang Memory]")
        if self.variables:
            print("  Variables:")
            for k, v in self.variables.items(): print(f"    {k} = {v}")
        if self.lists:
            print("  Lists:")
            for k, v in self.lists.items(): print(f"    {k} = {v}")
        if self.tables:
            print("  Tables:")
            for k, rows in self.tables.items():
                print(f"    {k}: {len(rows)} row(s)" + (f"  cols: {list(rows[0].keys())}" if rows else ""))
        if self.definitions:
            print("  Definitions:")
            for k, v in self.definitions.items(): print(f"    {k}: \"{v}\"")
        if self.functions:
            print("  Functions:")
            for name, fn in self.functions.items():
                print(f"    {name}({', '.join(fn['params'])}): \"{fn['body']}\"")
        if self.semantic_rules:
            print("  Learned phrases:")
            for phrase, rule in self.semantic_rules.items():
                print(f"    \"{phrase}\" means {rule['variable']} {rule['operator']} {rule['value']}")
        print()

    def set_last_result(self, value):
        self.last_result = value

    def get_last_result(self):
        return self.last_result

    def get_call_stack(self):
        """Return the call stack list (mutable reference)."""
        return self.call_stack

    def get_all_functions(self):
        """Return dict of all defined functions."""
        return dict(self.functions)
