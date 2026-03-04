# mlang/runtime/explainer.py
# MLang Explainer — turns every execution step into plain English
# The user always knows exactly what MLang did and why.
# Every explanation is deterministic — same action always produces same explanation.

from memory.memory import Memory


class Explainer:
    def __init__(self, memory: Memory):
        self.memory = memory

    # ─────────────────────────────────────────
    # VARIABLE OPERATIONS
    # ─────────────────────────────────────────

    def explain_set(self, name: str, value, previous=None):
        if previous is None:
            print(f"[MLang] Got it. {name} = {value}")
        else:
            print(f"[MLang] Updated. {name} changed from {previous} → {value}")

    def explain_multi_set(self, variables: dict):
        print(f"[MLang] Got it. I've stored:")
        for name, value in variables.items():
            print(f"         {name} = {value}")

    def explain_get(self, name: str, value):
        print(f"[MLang] {name} is currently {value}")

    def explain_variable_not_found(self, name: str):
        print(f"[MLang] I don't know \"{name}\" yet. Try: \"the {name} is 35\"")

    # ─────────────────────────────────────────
    # ARITHMETIC
    # ─────────────────────────────────────────

    def explain_arithmetic(self, name: str, old_value, operator: str, amount, new_value):
        op_words = {
            "+": "increased by",
            "-": "decreased by",
            "*": "multiplied by",
            "/": "divided by"
        }
        word = op_words.get(operator, operator)
        print(f"[MLang] {name} {word} {amount}")
        print(f"         {old_value} {operator} {amount} = {new_value}")
        print(f"         {name} is now {new_value}")

    # ─────────────────────────────────────────
    # CONDITIONS
    # ─────────────────────────────────────────

    def explain_condition_start(self, trigger: str = "if"):
        print(f"[MLang] Checking condition...")

    def explain_comparison(self, variable: str, operator: str, value,
                           actual_value, result: bool, resolved_from: str = None):
        """Explain a single comparison step."""
        op_english = self._op_to_english(operator)

        # If this came from a semantic rule, show that too
        if resolved_from:
            print(f"         \"{resolved_from}\" means {variable} {op_english} {value}")

        # Show the actual check
        tick = "✓ TRUE" if result else "✗ FALSE"
        print(f"         {variable} ({actual_value}) {op_english} {value} → {tick}")

    def explain_and(self, left_result: bool, right_result: bool, final: bool):
        tick = "✓ TRUE" if final else "✗ FALSE"
        print(f"         Both conditions must be true:")
        print(f"           Left  → {'✓ TRUE' if left_result else '✗ FALSE'}")
        print(f"           Right → {'✓ TRUE' if right_result else '✗ FALSE'}")
        print(f"         Combined (AND) → {tick}")

    def explain_or(self, left_result: bool, right_result: bool, final: bool):
        tick = "✓ TRUE" if final else "✗ FALSE"
        print(f"         At least one condition must be true:")
        print(f"           Left  → {'✓ TRUE' if left_result else '✗ FALSE'}")
        print(f"           Right → {'✓ TRUE' if right_result else '✗ FALSE'}")
        print(f"         Combined (OR) → {tick}")

    def explain_not(self, inner_result: bool, final: bool):
        tick = "✓ TRUE" if final else "✗ FALSE"
        print(f"         NOT applied: {'✓ TRUE' if inner_result else '✗ FALSE'} → {tick}")

    def explain_condition_result(self, result: bool):
        if result:
            print(f"[MLang] Condition is TRUE → running action")
        else:
            print(f"[MLang] Condition is FALSE → no action taken")

    # ─────────────────────────────────────────
    # ACTIONS
    # ─────────────────────────────────────────

    def explain_action_turn_on(self, target: str):
        print(f"[MLang] ✓ {target} turned ON")

    def explain_action_turn_off(self, target: str):
        print(f"[MLang] ✓ {target} turned OFF")

    def explain_action_print(self, value):
        print(f"[MLang] → {value}")

    def explain_action_set(self, name: str, value):
        print(f"[MLang] ✓ {name} set to {value}")

    def explain_action_unknown(self, target: str):
        print(f"[MLang] I tried to perform: \"{target}\" but I'm not sure how.")
        print(f"         Try: turn on, turn off, or print")

    # ─────────────────────────────────────────
    # LOOPS
    # ─────────────────────────────────────────

    def explain_loop_start(self, count: int, instruction: str):
        print(f"[MLang] Repeating {count} time{'s' if count != 1 else ''}:")
        print(f"         Instruction: \"{instruction}\"")

    def explain_loop_iteration(self, current: int, total: int):
        print(f"         [{current}/{total}]", end=" ")

    def explain_loop_done(self, count: int):
        print(f"[MLang] Done. Repeated {count} time{'s' if count != 1 else ''}.")

    # ─────────────────────────────────────────
    # DEFINITIONS
    # ─────────────────────────────────────────

    def explain_define(self, name: str, instruction: str):
        print(f"[MLang] Saved. \"{name}\" is now defined as:")
        print(f"         \"{instruction}\"")
        print(f"         You can run it anytime by saying: run {name}")

    def explain_run_definition(self, name: str, instruction: str):
        print(f"[MLang] Running \"{name}\":")
        print(f"         → \"{instruction}\"")

    def explain_definition_not_found(self, name: str):
        known = list(self.memory.all_definitions().keys())
        print(f"[MLang] I don't have a definition called \"{name}\".")
        if known:
            print(f"         Known definitions: {', '.join(known)}")
        else:
            print(f"         You haven't defined anything yet.")
            print(f"         Try: define cooling as: if temperature is above 30, turn on fan")

    # ─────────────────────────────────────────
    # MEMORY
    # ─────────────────────────────────────────

    def explain_show_memory(self):
        variables = self.memory.all_variables()
        definitions = self.memory.all_definitions()
        rules = self.memory.all_semantic_rules()

        print(f"\n[MLang] Here's everything I know:\n")

        if variables:
            print("  Variables:")
            for name, value in variables.items():
                print(f"    {name} = {value}")
        else:
            print("  Variables: (none yet)")

        if definitions:
            print("\n  Definitions:")
            for name, instruction in definitions.items():
                print(f"    {name}: \"{instruction}\"")
        else:
            print("\n  Definitions: (none yet)")

        if rules:
            print("\n  Learned phrases:")
            for phrase, rule in rules.items():
                op_english = self._op_to_english(rule["operator"])
                print(f"    \"{phrase}\" means {rule['variable']} {op_english} {rule['value']}")
        else:
            print("\n  Learned phrases: (none yet)")

        print()

    def explain_clear_memory(self):
        print(f"[MLang] Memory cleared. Starting fresh.")

    # ─────────────────────────────────────────
    # ERRORS & UNKNOWN
    # ─────────────────────────────────────────

    def explain_unknown(self, original: str):
        print(f"\n[MLang] I didn't understand: \"{original}\"")
        print(f"         Here are some things you can say:")
        print(f"           \"the temperature is 35\"")
        print(f"           \"if temperature is above 30, turn on fan\"")
        print(f"           \"increase temperature by 5\"")
        print(f"           \"repeat 3 times: say hello\"")
        print(f"           \"define cooling as: if temperature is above 30, turn on fan\"")
        print(f"           \"run cooling\"")
        print(f"           \"what is temperature\"")
        print(f"           \"show all variables\"")

    def explain_variable_missing_for_condition(self, variable: str):
        print(f"[MLang] I can't check the condition because \"{variable}\" has no value yet.")
        print(f"         Try: \"the {variable} is 35\" first, then check the condition.")

    def explain_division_by_zero(self, name: str):
        print(f"[MLang] Cannot divide {name} by zero.")

    # ─────────────────────────────────────────
    # WELCOME / SESSION
    # ─────────────────────────────────────────

    def explain_welcome(self):
        variables = self.memory.all_variables()
        definitions = self.memory.all_definitions()

        print("\n" + "="*50)
        print("  MLang — Just talk to me.")
        print("="*50)

        if variables or definitions:
            print(f"[MLang] Welcome back! I remember {len(variables)} variable(s)"
                  f" and {len(definitions)} definition(s) from last time.")
            print(f"         Say \"show all\" to see everything.")
        else:
            print(f"[MLang] Hello! I'm MLang. Just talk to me naturally.")
            print(f"         Try: \"the temperature is 35\"")

        print(f"         Say \"forget everything\" to start fresh.")
        print(f"         Press Ctrl+C to exit.\n")

    def explain_goodbye(self):
        print(f"\n[MLang] Goodbye! Everything has been saved.")

    # ─────────────────────────────────────────
    # HELPER
    # ─────────────────────────────────────────

    def _op_to_english(self, op: str) -> str:
        mapping = {
            ">":  "is greater than",
            "<":  "is less than",
            "==": "is equal to",
            "!=": "is not equal to",
            ">=": "is at least",
            "<=": "is at most"
        }
        return mapping.get(op, op)

    # ─────────────────────────────────────────
    # FUNCTIONS WITH PARAMETERS
    # ─────────────────────────────────────────

    def explain_define_function(self, name: str, params: list, body: str):
        param_str = ", ".join(params)
        print(f"[MLang] Saved function \"{name}\".")
        print(f"         Parameters: {param_str}")
        print(f"         Body: \"{body}\"")
        print(f"         Call it with: run {name} with <{param_str}>")
        print(f"         Or: {name}({', '.join(['<'+p+'>' for p in params])})")

    def explain_call_function(self, name: str, params: list, args: dict, resolved_body: str):
        print(f"[MLang] Running function \"{name}\"...")
        for param, val in args.items():
            print(f"         {param} = {val}")
        print(f"         Resolved instruction: \"{resolved_body}\"")
        print()

    def explain_function_not_found(self, name: str):
        funcs = list(self.memory.all_functions().keys())
        print(f"[MLang] I don't have a function called \"{name}\".")
        if funcs:
            print(f"         Known functions: {', '.join(funcs)}")

    def explain_function_arg_mismatch(self, name: str, params: list, got: int):
        print(f"[MLang] \"{name}\" needs {len(params)} argument(s): {', '.join(params)}")
        print(f"         But I got {got}.")

    def explain_function_in_show_memory(self):
        functions = self.memory.all_functions()
        if functions:
            print("  Functions:")
            for name, fn in functions.items():
                params = ", ".join(fn["params"])
                print(f"    {name}({params}): \"{fn['body']}\"")

    # ─────────────────────────────────────────
    # EXPLAIN LAST  ("why did you do that?")
    # ─────────────────────────────────────────

    def explain_why(self):
        trace = self.memory.get_trace()

        if not trace:
            print("[MLang] I haven't done anything yet in this session.")
            print("         Try giving me an instruction first.")
            return

        print("[MLang] Here's what I did and why:\n")

        for i, entry in enumerate(trace, 1):
            etype = entry.get("type", "")
            text  = entry.get("text", "")
            result = entry.get("result", None)

            if etype == "instruction":
                print(f"  You said: \"{text}\"")
                print()

            elif etype == "function_call":
                name = entry.get("name", "")
                args = entry.get("args", {})
                body = entry.get("body", "")
                print(f"  Called function \"{name}\" with:")
                for p, v in args.items():
                    print(f"    {p} = {v}")
                print(f"  Which resolved to: \"{body}\"")
                print()

            elif etype == "comparison":
                variable = entry.get("variable", "")
                operator = entry.get("operator", "")
                value    = entry.get("value", "")
                actual   = entry.get("actual", "")
                resolved = entry.get("resolved_from", "")
                tick = "✓ TRUE" if result else "✗ FALSE"
                op_en = self._op_to_english(operator)
                if resolved:
                    print(f"  Step {i}: Checked \"{resolved}\" → {variable} {op_en} {value}")
                else:
                    print(f"  Step {i}: Checked if {variable} {op_en} {value}")
                print(f"           {variable} was {actual} → {tick}")

            elif etype == "logic":
                logic_type = entry.get("logic", "AND")
                left  = "✓" if entry.get("left") else "✗"
                right = "✓" if entry.get("right") else "✗"
                tick  = "✓ TRUE" if result else "✗ FALSE"
                print(f"  Step {i}: Combined ({logic_type}): left={left}, right={right} → {tick}")

            elif etype == "not":
                inner = "✓" if entry.get("inner") else "✗"
                tick  = "✓ TRUE" if result else "✗ FALSE"
                print(f"  Step {i}: NOT applied: {inner} flipped → {tick}")

            elif etype == "action":
                action_type = entry.get("action_type", "")
                target      = entry.get("target", "")
                if action_type == "TURN_ON":
                    print(f"  Step {i}: Turned ON \"{target}\"")
                elif action_type == "TURN_OFF":
                    print(f"  Step {i}: Turned OFF \"{target}\"")
                elif action_type == "PRINT":
                    print(f"  Step {i}: Printed → \"{target}\"")
                elif action_type == "SET_VARIABLE":
                    print(f"  Step {i}: Set {target} = {entry.get('value', '')}")
                else:
                    print(f"  Step {i}: Action — {text}")

            elif etype == "condition_result":
                tick = "✓ TRUE" if result else "✗ FALSE"
                print(f"  → Condition was {tick}")
                if not result:
                    else_action = entry.get("else_action")
                    if else_action:
                        print(f"  → Ran else action instead")
                print()

            elif etype == "arithmetic":
                name  = entry.get("name", "")
                old   = entry.get("old", "")
                op    = entry.get("operator", "")
                amt   = entry.get("amount", "")
                new   = entry.get("new", "")
                print(f"  Step {i}: {name} {old} {op} {amt} = {new}")

            elif etype == "loop":
                count = entry.get("count", 0)
                instr = entry.get("instruction", "")
                print(f"  Step {i}: Repeated {count} time(s): \"{instr}\"")

            elif etype == "while_loop":
                iterations = entry.get("iterations", 0)
                instr      = entry.get("instruction", "")
                print(f"  Step {i}: While loop ran {iterations} time(s): \"{instr}\"")

            elif etype == "set":
                name = entry.get("name", "")
                val  = entry.get("value", "")
                prev = entry.get("previous", None)
                if prev is None:
                    print(f"  Step {i}: Set {name} = {val}")
                else:
                    print(f"  Step {i}: Updated {name}: {prev} → {val}")

        print()
        print("[MLang] That's the full reasoning for the last instruction.")

    # ─────────────────────────────────────────
    # HELP
    # ─────────────────────────────────────────

    def explain_help(self):
        print("""
[MLang] Here's everything I can do — just talk to me naturally:

  ── VARIABLES ──────────────────────────────────────
  the temperature is 35          → store a variable
  x = 42, y = 10, z = 5         → set multiple at once
  what is temperature?           → look up a value
  increase score by 10           → arithmetic in English
  x += 5   |   x = x * 2        → programming syntax works too

  ── LISTS & DATA ───────────────────────────────────
  create list scores = 10, 20, 30, 45, 60
  add 75 to scores
  sort scores
  filter scores > 50
  average of scores
  for each item in scores, print item

  ── TABLES ─────────────────────────────────────────
  create table students with columns name, grade, age
  add row to students: name=Ali, grade=90, age=20
  query students where grade > 80
  show students

  ── PIPELINES ──────────────────────────────────────
  take scores | filter > 40 | sort | top 3
  take students | filter grade > 85 | show

  ── CONDITIONS ─────────────────────────────────────
  if temperature > 30, turn on fan
  if x > 5 and x < 100, turn on alarm, otherwise turn off alarm
  if temp is above 40, then if humidity < 70, turn on fan

  ── LOOPS ──────────────────────────────────────────
  for i from 1 to 10, print i
  while score is below 100, increase score by 5
  repeat 5 times: print i
  for each item in scores, increase item by 10

  ── FUNCTIONS ──────────────────────────────────────
  define area(radius) as: return 3.14159 * radius * radius
  area(5)                        → call with argument
  define greet with name as: say hello name
  run greet with name is Alice

  ── MATH & SCIENCE ─────────────────────────────────
  factorial of 10
  fibonacci of 20
  sin of 45  |  cos of 60  |  sqrt of 144
  convert 100 celsius to fahrenheit
  compound interest 1000 5 12 3  → (P=1000, r=5%, n=12, t=3yrs)
  bmi 70 1.75                    → body mass index
  force 10 9.8                   → F = ma
  circle area 7                  → area with radius 7

  ── KNOWLEDGE ──────────────────────────────────────
  what is DNA?
  tell me about black holes
  explain the Pythagorean theorem
  what is pi?  |  what is gravity?

  ── META ───────────────────────────────────────────
  show all                       → see everything in memory
  why did you do that?           → explain last action
  forget everything              → clear all memory
  help                           → show this guide
""")

    # ─────────────────────────────────────────
    # UNKNOWN
    # ─────────────────────────────────────────

    def explain_unknown_v3(self, text: str):
        print(f"[MLang] I'm not sure what to do with: \"{text}\"")
        print(f"         Try \"help\" to see what I can do.")
        print(f"         Or rephrase — I understand natural English.")
