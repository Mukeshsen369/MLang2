# mlang/engine/rules.py — MLang Rules & Events Engine
#
# Two systems:
#
# RULES: reactive, fire whenever watched variables change
#   "whenever temperature changes, if temperature > 30, turn on fan"
#   "rule hot_alert: if temperature > 40 and humidity > 80, trigger alarm"
#   "always when score updates, print score"
#
# EVENTS: threshold/named triggers
#   "when score exceeds 100, run celebration"
#   "on change of pressure, if pressure > 200, trigger emergency"
#
# Both are persistent (stored in memory), deterministic (same state → same output).

import re
from copy import deepcopy


class Rule:
    """A single reactive rule that watches variables and fires on change."""

    def __init__(self, name: str, watches: list, condition: dict,
                 action: str, trigger_type: str = "whenever"):
        self.name         = name          # "hot_alert", "score_tracker"
        self.watches      = watches       # ["temperature", "humidity"]
        self.condition    = condition     # parsed condition dict (or None = always fire)
        self.action       = action        # raw instruction string to execute
        self.trigger_type = trigger_type  # "whenever", "always", "once"
        self.fired_count  = 0
        self.enabled      = True

    def to_dict(self) -> dict:
        return {
            "name":         self.name,
            "watches":      self.watches,
            "condition":    self.condition,
            "action":       self.action,
            "trigger_type": self.trigger_type,
            "fired_count":  self.fired_count,
            "enabled":      self.enabled,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Rule":
        r = cls(
            name=d["name"], watches=d["watches"],
            condition=d.get("condition"), action=d["action"],
            trigger_type=d.get("trigger_type", "whenever"),
        )
        r.fired_count = d.get("fired_count", 0)
        r.enabled     = d.get("enabled", True)
        return r


class Event:
    """A named threshold event that fires when a condition becomes true."""

    def __init__(self, name: str, condition: dict, action: str,
                 repeatable: bool = True):
        self.name       = name
        self.condition  = condition    # must evaluate to True to fire
        self.action     = action
        self.repeatable = repeatable   # if False, fires only once ever
        self.last_state = None         # last evaluated state (edge detection)
        self.fire_count = 0
        self.enabled    = True

    def to_dict(self) -> dict:
        return {
            "name":       self.name,
            "condition":  self.condition,
            "action":     self.action,
            "repeatable": self.repeatable,
            "last_state": self.last_state,
            "fire_count": self.fire_count,
            "enabled":    self.enabled,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Event":
        e = cls(
            name=d["name"], condition=d["condition"],
            action=d["action"], repeatable=d.get("repeatable", True),
        )
        e.last_state = d.get("last_state")
        e.fire_count = d.get("fire_count", 0)
        e.enabled    = d.get("enabled", True)
        return e


class RulesEngine:
    """
    Manages all rules and events.
    Called by executor after every variable write.
    """

    def __init__(self, memory, executor_ref=None):
        self.memory   = memory
        self.executor = executor_ref    # set after executor is built
        self._rules   = {}              # name → Rule
        self._events  = {}              # name → Event
        self._loading = False           # prevent re-entry during rule execution
        self._load()

    def set_executor(self, executor):
        self.executor = executor

    # ─────────────────────────────────────────
    # RULE MANAGEMENT
    # ─────────────────────────────────────────

    def add_rule(self, rule: Rule):
        self._rules[rule.name] = rule
        self._save()
        print(f"[Rules] Rule \"{rule.name}\" registered.")
        print(f"         Watches: {', '.join(rule.watches)}")
        print(f"         Action:  \"{rule.action}\"")

    def remove_rule(self, name: str):
        if name in self._rules:
            del self._rules[name]
            self._save()
            print(f"[Rules] Rule \"{name}\" removed.")
            return True
        return False

    def enable_rule(self, name: str):
        if name in self._rules:
            self._rules[name].enabled = True
            self._save()
            print(f"[Rules] Rule \"{name}\" enabled.")

    def disable_rule(self, name: str):
        if name in self._rules:
            self._rules[name].enabled = False
            self._save()
            print(f"[Rules] Rule \"{name}\" disabled.")

    def list_rules(self):
        if not self._rules:
            print("[Rules] No rules defined.")
            return
        print("[Rules] Active rules:")
        for name, rule in self._rules.items():
            status = "✓" if rule.enabled else "✗"
            print(f"  {status} {name}  watches={rule.watches}  fires={rule.fired_count}×")
            print(f"      action: \"{rule.action}\"")

    def get_rule(self, name: str):
        return self._rules.get(name)

    def all_rules(self) -> dict:
        return dict(self._rules)

    # ─────────────────────────────────────────
    # EVENT MANAGEMENT
    # ─────────────────────────────────────────

    def add_event(self, event: Event):
        self._events[event.name] = event
        self._save()
        print(f"[Events] Event \"{event.name}\" registered.")
        print(f"          Action: \"{event.action}\"")

    def remove_event(self, name: str):
        if name in self._events:
            del self._events[name]
            self._save()
            print(f"[Events] Event \"{name}\" removed.")
            return True
        return False

    def list_events(self):
        if not self._events:
            print("[Events] No events defined.")
            return
        print("[Events] Registered events:")
        for name, ev in self._events.items():
            status = "✓" if ev.enabled else "✗"
            print(f"  {status} {name}  fires={ev.fire_count}×  repeatable={ev.repeatable}")
            print(f"      action: \"{ev.action}\"")

    def get_event(self, name: str):
        return self._events.get(name)

    # ─────────────────────────────────────────
    # FIRE — called after every variable change
    # ─────────────────────────────────────────

    def on_variable_changed(self, var_name: str, new_value):
        """Called by executor whenever a variable is set."""
        if self._loading or not self.executor:
            return
        self._loading = True
        try:
            self._check_rules(var_name)
            self._check_events()
        finally:
            self._loading = False

    def _check_rules(self, changed_var: str):
        """Fire rules that watch the changed variable."""
        for rule in list(self._rules.values()):
            if not rule.enabled:
                continue
            if changed_var not in rule.watches and "*" not in rule.watches:
                continue
            # Check condition (None = always fire)
            if rule.condition:
                ok, _ = self.executor._evaluate_condition(rule.condition)
            else:
                ok = True

            if ok:
                rule.fired_count += 1
                print(f"\n  [Rule \"{rule.name}\" fired] → {rule.action}")
                self._run(rule.action)
                # Disable once-rules after first fire
                if rule.trigger_type == "once":
                    rule.enabled = False
        self._save()

    def _check_events(self):
        """Check all events for rising-edge transitions."""
        for event in list(self._events.values()):
            if not event.enabled:
                continue
            if not event.condition:
                continue
            current, _ = self.executor._evaluate_condition(event.condition)

            # Edge detection: fire only when transitioning False → True
            was_true = event.last_state
            event.last_state = current

            if current and not was_true:
                if not event.repeatable and event.fire_count > 0:
                    continue
                event.fire_count += 1
                print(f"\n  [Event \"{event.name}\" triggered] → {event.action}")
                self._run(event.action)
                if not event.repeatable:
                    event.enabled = False

        self._save()

    def _run(self, instruction: str):
        """Execute an instruction string."""
        parsed = self.executor.parser.parse(instruction)
        self.executor._dispatch(parsed, instruction)

    # ─────────────────────────────────────────
    # PERSISTENCE
    # ─────────────────────────────────────────

    RULES_FILE = None   # Set at instance level below

    def _get_rules_file(self):
        import os
        return os.path.join(os.path.dirname(__file__), "../data/mlang_rules.json")

    def _save(self):
        import json, os
        data = {
            "rules":  {k: v.to_dict() for k, v in self._rules.items()},
            "events": {k: v.to_dict() for k, v in self._events.items()},
        }
        path = self._get_rules_file()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    def _load(self):
        import json, os
        path = self._get_rules_file()
        if not os.path.exists(path):
            return
        try:
            with open(path) as f:
                data = json.load(f)
            for name, d in data.get("rules", {}).items():
                self._rules[name] = Rule.from_dict(d)
            for name, d in data.get("events", {}).items():
                self._events[name] = Event.from_dict(d)
        except Exception:
            pass

    def clear_all(self):
        self._rules = {}
        self._events = {}
        self._save()
