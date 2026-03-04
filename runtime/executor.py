# mlang/runtime/executor.py — MLang v3
# Universal executor: handles all domains, data structures, functions,
# loops, pipelines, knowledge queries, and everything in between.

import re
import math
from memory.memory import Memory
from parser.parser  import Intent, ParsedIntent, Parser
from runtime.explainer import Explainer


class Executor:
    MAX_RECURSION = 50

    def __init__(self, memory: Memory, parser: Parser,
                 clarifier, explainer: Explainer):
        self.memory    = memory
        self.parser    = parser
        self.clarifier = clarifier
        self.explainer = explainer
        self._last_instruction = None

        # Engine modules (lazy init to avoid circular imports)
        from engine.rules  import RulesEngine
        from engine.fileio import FileIO
        self.rules_engine = RulesEngine(memory, executor_ref=self)
        self.file_io      = FileIO(memory)

    # ─────────────────────────────────────────
    # MAIN ENTRY
    # ─────────────────────────────────────────

    def run(self, text: str):
        # ── Plotter (plot/graph/chart requests) ─────────────────────────────
        try:
            from language.plotter import is_plot_request, solve_plot
            if is_plot_request(text):
                r = solve_plot(text)
                if r:
                    print(f"[MLang] {r}")
                    return
        except Exception:
            pass
        # ── Stepwise solver (step by step requests) ─────────────────────────
        try:
            from language.stepwise import is_stepwise_request, solve_stepwise
            if is_stepwise_request(text):
                r = solve_stepwise(text)
                if r:
                    print(f"[MLang] {r}")
                    return
        except Exception:
            pass
        # ── Units system (dimensional analysis, compound units) ────────────
        try:
            from math_engine.units import solve_units
            units_result = solve_units(text)
            if units_result is not None:
                print(f"[MLang] {units_result}")
                self.memory.set_variable("result", units_result)
                return
        except Exception:
            pass
        # ── Phase 3: Language Maturity (explain, word problems, units, etc) ──
        p3_error = None  # save error messages to show only if nothing else works
        try:
            from language.phase3 import solve_phase3, helpful_error
            p3_result = solve_phase3(text)
            if p3_result is not None:
                # Defer helpful error messages — let math/knowledge engines try first
                _error_prefixes = ("I need more detail", "I didn't understand")
                if any(p3_result.startswith(e) for e in _error_prefixes):
                    p3_error = p3_result
                else:
                    print(f"[MLang] {p3_result}")
                    self.memory.set_variable("result", p3_result)
                    return
        except Exception:
            pass
        # ── Phase 4: Live Data ──────────────────────────────────────────────
        try:
            from live_data.parser import solve_live
            live_result = solve_live(text)
            if live_result is not None:
                print(f"[MLang] {live_result}")
                self.memory.set_variable("result", live_result)
                return
        except Exception:
            pass
        # ── Try math engine first ──────────────────────────────────────────
        try:
            from math_engine.parser import solve_math
            import re as _re
            math_result = solve_math(text)
            if math_result is not None:
                # Detect garbage results: many single-letter products for natural language input
                _words = text.lower().split()
                _is_nl = len(_words) >= 3 and any(w in ('the','a','an','of','in','with','for','is','are') for w in _words)
                _is_garbage = _is_nl and bool(_re.search(r'[A-Za-z]\s*\*\s*[A-Za-z]', math_result))
                if _is_garbage:
                    pass  # skip, let other engines try
                else:
                    print(f"[MLang] {math_result}")
                    self.memory.set_variable("result", math_result)
                    return
        except Exception:
            pass
        # ── Try knowledge layer (Phase 2) ──────────────────────────────────
        try:
            from knowledge.parser import solve_knowledge
            know_result = solve_knowledge(text)
            if know_result is not None:
                print(f"[MLang] {know_result}")
                self.memory.set_variable("result", know_result)
                return
        except Exception:
            pass
        # ── Try science engine ─────────────────────────────────────────────
        try:
            from science_engine.parser import solve_science
            science_result = solve_science(text)
            if science_result is not None:
                print(f"[MLang] {science_result}")
                self.memory.set_variable("result", science_result)
                return
        except Exception:
            pass
        # ── Show helpful error if all engines failed ──────────────────────
        if p3_error:
            print(f"[MLang] {p3_error}")
            return
        # ── Fall through to MLang parser ───────────────────────────────────
        parsed = self.parser.parse(text)
        # Don't clear trace for explain — we need it
        if parsed.intent_type != "EXPLAIN_LAST":
            self.memory.clear_trace()
            self.memory.record_trace({"type": "instruction", "text": text})
        self._dispatch(parsed, text)

    # ─────────────────────────────────────────
    # DISPATCH
    # ─────────────────────────────────────────

    def _dispatch(self, parsed: ParsedIntent, original: str):
        if parsed is None:
            return
        t = parsed.intent_type

        dispatch = {
            Intent.SET_VARIABLE:    self._exec_set_variable,
            Intent.GET_VARIABLE:    self._exec_get_variable,
            Intent.DELETE_VARIABLE: lambda p: (self.memory.delete_variable(p.data["name"]),
                                                print(f"[MLang] Deleted \"{p.data['name']}\".")),
            Intent.ARITHMETIC:      self._exec_arithmetic,
            Intent.EXPR_EVALUATE:   self._exec_evaluate_expr,

            Intent.CONDITION:       lambda p: (self._exec_condition(p), setattr(self, '_last_instruction', original)),
            Intent.NESTED_COND:     lambda p: (self._exec_nested_condition(p), setattr(self, '_last_instruction', original)),
            Intent.WHILE_LOOP:      lambda p: (self._exec_while_loop(p), setattr(self, '_last_instruction', original)),
            Intent.FOR_LOOP:        self._exec_for_loop,
            Intent.FOREACH_LOOP:    self._exec_foreach_loop,
            Intent.LOOP:            self._exec_loop,

            Intent.DEFINE_FUNCTION: self._exec_define_function,
            Intent.CALL_FUNCTION:   self._exec_call_function,
            Intent.RETURN_VALUE:    self._exec_return_value,
            Intent.DEFINE:          lambda p: self._exec_define(p, original),
            Intent.RUN_DEFINITION:  self._exec_run_definition,

            Intent.CREATE_LIST:     self._exec_create_list,
            Intent.APPEND_LIST:     self._exec_append_list,
            Intent.PREPEND_LIST:    lambda p: (self.memory.prepend_to_list(p.data["name"], p.data["value"]),
                                               print(f"[MLang] Added {p.data['value']} to front of \"{p.data['name']}\".")),
            Intent.REMOVE_LIST:     lambda p: (self.memory.remove_from_list(p.data["name"], p.data["value"]),
                                               print(f"[MLang] Removed {p.data['value']} from \"{p.data['name']}\".")),
            Intent.GET_LIST_ITEM:   self._exec_get_list_item,
            Intent.LIST_OP:         self._exec_list_op,
            Intent.SHOW_LIST:       self._exec_show_list,

            Intent.CREATE_TABLE:    self._exec_create_table,
            Intent.ADD_ROW:         self._exec_add_row,
            Intent.QUERY_TABLE:     self._exec_query_table,
            Intent.SHOW_TABLE:      self._exec_show_table,

            Intent.PIPELINE:        self._exec_pipeline,
            Intent.DOMAIN_CALL:     self._exec_domain_call,

            Intent.KNOWLEDGE_QUERY: self._exec_knowledge_query,
            Intent.EXPLAIN_LAST:    lambda p: self.explainer.explain_why(),
            Intent.HELP:            lambda p: self.explainer.explain_help(),

            Intent.PRINT:           self._exec_print,
            Intent.SHOW_MEMORY:     lambda p: (self.memory.show_all()),
            Intent.CLEAR_MEMORY:    lambda p: (self.memory.clear_all(), self.rules_engine.clear_all(),
                                               print("[MLang] Memory cleared. Starting fresh.")),

            # Rules & Events
            "DEFINE_RULE":          self._exec_define_rule,
            "DEFINE_EVENT":         self._exec_define_event,
            "REMOVE_RULE":          self._exec_remove_rule,
            "REMOVE_EVENT":         self._exec_remove_event,
            "LIST_RULES":           lambda p: self.rules_engine.list_rules(),
            "LIST_EVENTS":          lambda p: self.rules_engine.list_events(),

            # Multi-line programs
            "PROGRAM":              self._exec_program,

            # File I/O
            "FILE_READ":            self._exec_file_read,
            "FILE_WRITE":           self._exec_file_write,
            "FILE_APPEND":          self._exec_file_append,
            "FILE_LIST":            lambda p: self.file_io.list_files(),
            "FILE_DELETE":          lambda p: self.file_io.delete_file(p.data.get("filename", "")),

            Intent.UNKNOWN:         lambda p: self.explainer.explain_unknown(p.data.get("original", "")),
        }

        fn = dispatch.get(t)
        if fn:
            fn(parsed)
        else:
            self.explainer.explain_unknown(original)

    # ─────────────────────────────────────────
    # VARIABLES
    # ─────────────────────────────────────────

    def _exec_set_variable(self, parsed: ParsedIntent):
        data = parsed.data
        if data.get("multi"):
            for name, value in data["variables"].items():
                self.memory.set_variable(name, value)
            print(f"[MLang] Stored {len(data['variables'])} variables:")
            for n, v in data["variables"].items():
                print(f"         {n} = {v}")
            self.memory.record_trace({"type": "multi_set", "variables": data["variables"]})
            return
        name     = data["name"]
        value    = data["value"]
        previous = self.memory.get_variable(name)
        self.memory.set_variable(name, value)
        if previous is None:
            print(f"[MLang] Got it. {name} = {value}")
        else:
            print(f"[MLang] Updated. {name}: {previous} → {value}")
        self.memory.record_trace({"type": "set", "name": name, "value": value, "previous": previous})
        # Fire reactive rules/events
        self.rules_engine.on_variable_changed(name, value)

    def _exec_get_variable(self, parsed: ParsedIntent):
        name = parsed.data["name"]
        if self.memory.has_list(name):
            self._exec_show_list(ParsedIntent(Intent.SHOW_LIST, {"name": name}))
        elif self.memory.has_table(name):
            self._exec_show_table(ParsedIntent(Intent.SHOW_TABLE, {"name": name}))
        elif self.memory.has_variable(name):
            value = self.memory.get_variable(name)
            print(f"[MLang] {name} = {value}")
        else:
            print(f"[MLang] I don't know \"{name}\" yet.")

    # ─────────────────────────────────────────
    # ARITHMETIC
    # ─────────────────────────────────────────

    def _exec_arithmetic(self, parsed: ParsedIntent):
        data     = parsed.data
        name     = data["name"]
        operator = data["operator"]
        amount   = data["amount"]
        source   = data.get("source", name)

        old = self.memory.get_variable(source)
        if old is None:
            print(f"[MLang] \"{source}\" is not set yet.")
            return
        try:
            old = float(old)
        except (ValueError, TypeError):
            print(f"[MLang] \"{source}\" is not a number.")
            return

        if   operator == "+": new = old + amount
        elif operator == "-": new = old - amount
        elif operator == "*": new = old * amount
        elif operator == "/":
            if amount == 0: print(f"[MLang] Cannot divide by zero."); return
            new = old / amount
        elif operator == "**": new = old ** amount
        elif operator == "%": new = old % amount
        else: print(f"[MLang] Unknown operator: {operator}"); return

        if isinstance(new, float) and new == int(new):
            new = int(new)

        self.memory.set_variable(name, new)
        op_words = {"+":"increased by","-":"decreased by","*":"multiplied by","/":"divided by",
                    "**":"raised to","% ":"mod"}
        word = op_words.get(operator, operator)
        print(f"[MLang] {name} {word} {amount}")
        print(f"         {old} {operator} {amount} = {new}")
        print(f"         {name} is now {new}")
        self.memory.record_trace({"type": "arithmetic", "name": name, "old": old,
                                   "operator": operator, "amount": amount, "new": new})
        # Fire reactive rules/events
        self.rules_engine.on_variable_changed(name, new)

    # ─────────────────────────────────────────
    # EXPRESSION EVALUATOR
    # ─────────────────────────────────────────

    def _exec_evaluate_expr(self, parsed: ParsedIntent):
        from stdlib.domains import STDLIB
        expr = parsed.data.get("expr", "")
        result = self._eval_expr(expr)
        if result is not None:
            print(f"[MLang] {expr} = {result}")
            self.memory.set_last_result(result)
            self.memory.set_variable("result", result)

    def _eval_expr(self, expr: str):
        """Evaluate a math/domain expression, resolving MLang function calls recursively."""
        from stdlib.domains import STDLIB
        expr_str = str(expr).strip()

        # Try domain call first: "factorial of 10", "sqrt of 144"
        m = re.match(r"(\w[\w\s]*?) of ([\-]?\d+\.?\d*(?:\s+and\s+[\-]?\d+\.?\d*)*)", expr_str.lower())
        if m:
            op_key = m.group(1).strip().replace(" ", "_")
            fn = STDLIB.lookup(op_key)
            if fn:
                nums = [self._to_num(n) for n in re.findall(r"[\-]?\d+\.?\d*", m.group(2))]
                try:
                    return fn["fn"](*nums)
                except Exception as e:
                    print(f"[MLang] Error: {e}")
                    return None

        # STEP 1: Variable substitution FIRST (so fact(n-1) becomes fact(3-1))
        for var, val in sorted(self.memory.all_variables().items(), key=lambda x: -len(x[0])):
            if isinstance(val, (int, float)):
                expr_str = re.sub(r"\b" + re.escape(var) + r"\b", str(val), expr_str)

        # STEP 2: Resolve MLang function calls: fact(2), fib(5), etc.
        fn_call_re = re.compile(r"([a-zA-Z_]\w*)\(([^()]+)\)")
        math_builtins = {"sin","cos","tan","sqrt","log","ln","abs","round","pow",
                         "floor","ceil","exp","max","min"}
        MAX_RESOLVE = 60
        iters = 0
        while iters < MAX_RESOLVE:
            found = fn_call_re.search(expr_str)
            if not found:
                break
            fname = found.group(1)
            inner_expr = found.group(2)
            if fname.lower() in math_builtins:
                break
            fn_def = self.memory.get_function(fname)
            if fn_def is None:
                break
            # Evaluate the (now numeric) argument
            try:
                allowed_inner = {"__builtins__": {}, "abs": abs}
                arg_val = eval(inner_expr, {"__builtins__": {}}, allowed_inner)
            except Exception:
                break
            # Call the MLang function
            # We need the result to substitute into expr_str, not to persist in memory yet
            import io as _io, contextlib as _ctx
            buf = _io.StringIO()
            with _ctx.redirect_stdout(buf):
                self._exec_call_function_by_name(fname, [arg_val])
            fn_result = self.memory.get_variable("result")
            if fn_result is None:
                break
            # Substitute in expression
            expr_str = expr_str[:found.start()] + str(fn_result) + expr_str[found.end():]
            iters += 1

        allowed = {
            "sin": lambda x: math.sin(math.radians(x)),
            "cos": lambda x: math.cos(math.radians(x)),
            "tan": lambda x: math.tan(math.radians(x)),
            "sqrt": math.sqrt, "log": math.log10, "ln": math.log,
            "exp": math.exp, "abs": abs, "round": round,
            "floor": math.floor, "ceil": math.ceil,
            "pi": math.pi, "e": math.e, "tau": 2*math.pi,
            "pow": pow, "max": max, "min": min,
        }
        try:
            clean = expr_str.replace("^", "**")
            clean = re.sub(r"[^0-9+\-*/().%, \w]", "", clean)
            val = eval(clean, {"__builtins__": {}}, allowed)
            if isinstance(val, float) and val == int(val):
                val = int(val)
            return val
        except Exception as e:
            print(f"[MLang] Could not evaluate \"{expr}\": {e}")
            return None

    def _exec_call_function_by_name(self, fname: str, arg_vals: list):
        """Call a named MLang function with given argument values (supports recursion)."""
        fn = self.memory.get_function(fname)
        if fn is None:
            return
        params = fn.get("params", [])
        body   = fn.get("body", "")
        # Check recursion depth
        stack = self.memory.get_call_stack()
        if len(stack) >= self.MAX_RECURSION:
            print(f"[MLang] Maximum recursion depth reached in \"{fname}\".")
            return
        # Save current param values
        saved = {p: self.memory.get_variable(p) for p in params}
        saved_result = self.memory.get_variable("result")
        # Bind new params
        for i, p in enumerate(params):
            if i < len(arg_vals):
                self.memory.set_variable(p, arg_vals[i])
        self.memory.set_variable("result", None)
        # Execute
        stack.append(fname)
        parsed_body = self.parser.parse(body)
        self._dispatch(parsed_body, body)
        stack.pop()
        fn_result = self.memory.get_variable("result")
        # Restore params
        for p, v in saved.items():
            if v is not None:
                self.memory.set_variable(p, v)
            else:
                self.memory.delete_variable(p)
        if fn_result is not None:
            self.memory.set_variable("result", fn_result)

    # ─────────────────────────────────────────
    # DOMAIN CALL
    # ─────────────────────────────────────────

    def _exec_domain_call(self, parsed: ParsedIntent):
        from stdlib.domains import STDLIB
        op   = parsed.data.get("op", "")
        args = parsed.data.get("args", [])
        raw  = parsed.data.get("raw", "")

        # Special ops not in stdlib
        if op == "string_op":
            return self._exec_string_domain(parsed)

        if op == "number_check":
            return self._exec_number_check(parsed)

        if op == "delete_var":
            return self._exec_delete_var(parsed)

        if op == "create_range":
            return self._exec_create_range(parsed)

        if op == "type_check":
            return self._exec_type_check(parsed)

        if op == "format_number":
            return self._exec_format_number(parsed)

        if op == "try_catch":
            return self._exec_try_catch(parsed)

        if op == "table_row_get":
            return self._exec_table_row_get(parsed)

        if op == "table_lookup":
            return self._exec_table_lookup(parsed)

        if op == "table_group_by":
            return self._exec_table_group_by(parsed)

        if op == "number_list":
            return self._exec_number_list(parsed)

        if op == "multiples":
            return self._exec_multiples(parsed)

        if op == "prime_sieve":
            return self._exec_prime_sieve(parsed)

        if op == "fib_sequence":
            return self._exec_fib_sequence(parsed)

        if op == "running_total":
            return self._exec_running_total(parsed)

        if op == "pct_change":
            return self._exec_pct_change(parsed)

        if op == "str_pad":
            return self._exec_str_pad(parsed)

        if op == "parse_number":
            return self._exec_parse_number(parsed)

        if op == "date_diff":
            return self._exec_date_diff(parsed)

        if op == "today":
            return self._exec_today(parsed)

        if op == "date_add":
            return self._exec_date_add(parsed)

        if op == "create_record":
            return self._exec_create_record(parsed)

        if op == "dot_method":
            return self._exec_dot_method(parsed)

        if op == "direct_compute":
            result = args[0] if args else 0
            expr = parsed.data.get("expr", op)
            if isinstance(result, float) and result == int(result):
                result = int(result)
            print(f"[MLang] {expr} = {result}")
            self.memory.set_variable("result", result)
            return

        if op == "divide_by_zero":
            print(f"[MLang] ✗ Cannot divide by zero.")
            return

        if op == "percent_of" and len(args) >= 2:
            return self._exec_percent_of(args[0], args[1])

        if op == "percent_of_var":
            pct   = parsed.data.get("pct", 0)
            vname = parsed.data.get("var", "result")
            val   = self.memory.get_variable(vname)
            if val is None:
                val = self.memory.resolve(vname)
            if val is None:
                print(f"[MLang] Variable {repr(vname)} is not set.")
                return
            try:
                return self._exec_percent_of(pct, float(val))
            except (ValueError, TypeError):
                print(f"[MLang] {repr(vname)} = {val} is not a number.")
                return
        if op == "percent_increase" and len(args) >= 2:
            result = round(args[1] * (1 + args[0]/100), 4)
            print(f"[MLang] {args[1]} + {args[0]}% = {result}")
            self.memory.set_variable("result", result)
            return
        if op == "days_until":
            return self._exec_days_until(args[0] if args else "")
        if op == "days_since":
            return self._exec_days_since(args[0] if args else "")

        # Date/time
        if op == "today_date":   return self._exec_today_date()
        if op == "current_time": return self._exec_current_time()
        if op == "current_year": return self._exec_current_year()
        if op == "now":          return self._exec_now()

        # Random
        if op == "roll_dice":       return self._exec_roll_dice(args[0] if args else 1)
        if op == "flip_coin":       return self._exec_flip_coin()
        if op == "random_between":  return self._exec_random_between(args[0], args[1])
        if op == "random_from":     return self._exec_random_from(args[0] if args else "")

        # Type
        if op == "type_of":   return self._exec_type_of(args[0] if args else "")

        # Round
        if op == "round_to":  return self._exec_round_to(args[0] if args else "", args[1] if len(args)>1 else 0)

        # Concat
        if op == "concat" and len(args) >= 2: return self._exec_concat(args[0], args[1])

        # String count / analysis
        if op == "string_count": return self._exec_string_count(parsed)

        fn = STDLIB.lookup(op)
        if not fn:
            # Try resolving from raw text
            for var, val in self.memory.all_variables().items():
                if isinstance(val, (int, float)):
                    args.append(val)
            if not args:
                print(f"[MLang] I know of \"{op}\" but couldn't find the numbers to use.")
                return

        # Resolve variable names in args
        resolved = []
        for a in args:
            if isinstance(a, str) and self.memory.has_variable(a):
                resolved.append(self.memory.get_variable(a))
            else:
                resolved.append(a)

        try:
            result = fn["fn"](*resolved)
            desc   = fn.get("desc", op)

            # Format result nicely
            if isinstance(result, float):
                if result == int(result):
                    result = int(result)
                else:
                    result = round(result, 6)

            print(f"[MLang] {op.replace('_', ' ')} of {resolved} = {result}")
            if desc and desc != op:
                print(f"         Formula: {desc}")

            self.memory.set_variable("result", result)
            self.memory.set_last_result(result)
            self.memory.record_trace({"type": "domain_call", "op": op, "args": resolved, "result": result})
        except Exception as e:
            print(f"[MLang] Error running \"{op}\": {e}")

    # ─────────────────────────────────────────
    # CONDITIONS
    # ─────────────────────────────────────────

    def _exec_condition(self, parsed: ParsedIntent):
        condition   = parsed.data.get("condition")
        action      = parsed.data.get("action")
        else_action = parsed.data.get("else_action")

        if condition and condition.get("type") == "LITERAL":
            self._execute_action(action)
            return

        print("[MLang] Checking condition...")
        result, _ = self._evaluate_condition(condition)
        self.memory.record_trace({"type": "condition_result", "result": result})

        if result:
            print(f"[MLang] Condition is TRUE → running action")
            if action:
                self._execute_action(action)
        else:
            print(f"[MLang] Condition is FALSE")
            if else_action:
                print(f"[MLang] Running else action...")
                self._execute_action(else_action)
            else:
                print(f"         No action taken.")

    def _exec_nested_condition(self, parsed: ParsedIntent):
        outer = parsed.data.get("outer_condition")
        inner = parsed.data.get("inner_condition")
        action = parsed.data.get("action")

        print("[MLang] Checking outer condition...")
        outer_res, _ = self._evaluate_condition(outer)
        if not outer_res:
            print("[MLang] Outer FALSE — skipping inner.")
            return
        print("[MLang] Outer TRUE → checking inner condition...")
        inner_res, _ = self._evaluate_condition(inner)
        if inner_res:
            print("[MLang] Inner TRUE → running action")
            self._execute_action(action)
        else:
            print("[MLang] Inner FALSE — no action.")

    def _evaluate_condition(self, condition: dict) -> tuple:
        if not condition:
            return False, {}
        ctype = condition.get("type")

        if ctype == "LITERAL":
            return condition.get("value", False), {}

        if ctype == "COMPARISON":
            variable      = condition["variable"]
            operator      = condition["operator"]
            value         = condition["value"]
            resolved_from = condition.get("resolved_from")

            # Handle numeric literal on left side (happens after variable substitution in fn bodies)
            try:
                actual = float(variable)
            except (ValueError, TypeError):
                actual = None

            if actual is None:
                actual = self.memory.get_variable(variable)
            if actual is None:
                actual = self.memory.resolve(variable)
            if actual is None:
                return False, {}

            if isinstance(value, str):
                resolved_val = self.memory.get_variable(value)
                if resolved_val is not None:
                    value = resolved_val

            try:
                result = self._compare(float(actual), operator, float(value))
            except (ValueError, TypeError):
                result = self._compare(actual, operator, value)

            tick = "✓ TRUE" if result else "✗ FALSE"
            label = f"\"{resolved_from}\"" if resolved_from else f"{variable} {operator} {value}"
            print(f"         {label}: {variable}={actual} → {tick}")
            self.memory.record_trace({
                "type": "comparison", "variable": variable, "operator": operator,
                "value": value, "actual": actual, "result": result,
                "resolved_from": resolved_from
            })
            return result, {}

        if ctype in ("AND", "OR"):
            left,  _ = self._evaluate_condition(condition["left"])
            right, _ = self._evaluate_condition(condition["right"])
            final = (left and right) if ctype == "AND" else (left or right)
            sym = "✓" if final else "✗"
            print(f"         {ctype}: {left} {ctype.lower()} {right} → {sym} {final}")
            self.memory.record_trace({"type": "logic", "logic": ctype,
                                       "left": left, "right": right, "result": final})
            return final, {}

        if ctype == "NOT":
            inner, _ = self._evaluate_condition(condition["operand"])
            final = not inner
            print(f"         NOT {inner} → {final}")
            self.memory.record_trace({"type": "not", "inner": inner, "result": final})
            return final, {}

        return False, {}

    def _compare(self, a, op, b) -> bool:
        if   op == ">":  return a > b
        elif op == "<":  return a < b
        elif op == ">=": return a >= b
        elif op == "<=": return a <= b
        elif op == "==": return a == b
        elif op == "!=": return a != b
        return False

    # ─────────────────────────────────────────
    # ACTIONS
    # ─────────────────────────────────────────

    def _execute_action(self, action: dict):
        if not action:
            return
        atype = action.get("type")

        if atype == "TURN_ON":
            target = action["target"]
            print(f"[MLang] ✓ {target} turned ON")
            self.memory.record_trace({"type": "action", "action_type": "TURN_ON", "target": target})

        elif atype == "TURN_OFF":
            target = action["target"]
            print(f"[MLang] ✓ {target} turned OFF")
            self.memory.record_trace({"type": "action", "action_type": "TURN_OFF", "target": target})

        elif atype == "PRINT":
            target = action["target"]
            val = self.memory.get_variable(target)
            display = f"{target} = {val}" if val is not None else target
            print(f"[MLang] → {display}")
            self.memory.record_trace({"type": "action", "action_type": "PRINT", "target": display})

        elif atype == "SET_VARIABLE":
            name = action["name"]
            val  = action["value"]
            prev = self.memory.get_variable(name)
            self.memory.set_variable(name, val)
            print(f"[MLang] {name} = {val}")
            self.memory.record_trace({"type": "action", "action_type": "SET_VARIABLE",
                                       "target": name, "value": val})

        elif atype == "ARITHMETIC":
            inner_parsed = action.get("parsed")
            if inner_parsed:
                self._exec_arithmetic(inner_parsed)

        elif atype == "UNKNOWN_ACTION":
            # Try to re-parse the action text as a full instruction
            target = action.get("target", "")
            if target:
                inner = self.parser.parse(target)
                if inner.intent_type != Intent.UNKNOWN:
                    self._dispatch(inner, target)
                else:
                    print(f"[MLang] Action: {target}")

    # ─────────────────────────────────────────
    # LOOPS
    # ─────────────────────────────────────────

    def _exec_while_loop(self, parsed: ParsedIntent):
        cond      = parsed.data["condition"]
        instr     = parsed.data["instruction"]
        is_until  = parsed.data.get("is_until", False)
        max_iters = parsed.data.get("max_iterations", 10000)

        word = "until" if is_until else "while"
        print(f"[MLang] Starting {word} loop (max {max_iters} iterations)...")
        i = 0
        while True:
            result, _ = self._evaluate_condition(cond)
            go = (not result) if is_until else result
            if not go:
                print(f"\n[MLang] Loop condition no longer met. Ran {i} iteration(s).")
                break
            if i >= max_iters:
                print(f"\n[MLang] Safety cap ({max_iters}) reached.")
                break
            i += 1
            print(f"  [Iter {i}] ", end="")
            inner = self.parser.parse(instr)
            self._dispatch(inner, instr)

        self.memory.record_trace({"type": "while_loop", "iterations": i, "instruction": instr})

    def _exec_for_loop(self, parsed: ParsedIntent):
        var   = parsed.data["var"]
        start = parsed.data["start"]
        end   = parsed.data["end"]
        step  = parsed.data.get("step", 1)
        body  = parsed.data.get("body")

        if not body:
            print(f"[MLang] Counting {var} from {start} to {end} step {step}:")
            values = list(range(int(start), int(end)+1, int(step))) if step > 0 else list(range(int(start), int(end)-1, int(step)))
            print(f"         {values}")
            return

        print(f"[MLang] For {var} from {start} to {end} (step {step}):")
        snap = self.memory.snapshot_variables()
        iters = range(int(start), int(end) + (1 if step > 0 else -1), int(step))
        for val in iters:
            self.memory.set_variable(var, val)
            resolved = self._substitute(body, {var: val})
            inner = self.parser.parse(resolved)
            self._dispatch(inner, resolved)
        # Don't restore — arithmetic side effects should persist
        self.memory.delete_variable(var)  # clean up loop var
        print(f"[MLang] For loop done.")

    def _exec_foreach_loop(self, parsed: ParsedIntent):
        var  = parsed.data["var"]
        lst_name = parsed.data["list"]
        body = parsed.data.get("body")
        lst  = self.memory.get_list(lst_name)

        if lst is None:
            print(f"[MLang] No list named \"{lst_name}\".")
            return

        print(f"[MLang] For each {var} in {lst_name} ({len(lst)} items):")
        for item in lst:
            self.memory.set_variable(var, item)
            if body:
                resolved = self._substitute(body, {var: item})
                inner = self.parser.parse(resolved)
                self._dispatch(inner, resolved)
            else:
                print(f"  {var} = {item}")
        # Don't restore — side effects (like total += n) should persist
        self.memory.delete_variable(var)  # but clean up loop var
        print(f"[MLang] Foreach done.")

    def _exec_loop(self, parsed: ParsedIntent):
        count = parsed.data["count"]
        instr = parsed.data["instruction"]

        if instr == "__last__":
            if self._last_instruction:
                instr = self._last_instruction
            else:
                print("[MLang] No previous instruction to repeat.")
                return

        print(f"[MLang] Repeating {count} times: \"{instr}\"")
        for i in range(1, count + 1):
            print(f"  [Run {i}] ", end="")
            inner = self.parser.parse(instr)
            self._dispatch(inner, instr)
        print(f"[MLang] Done. Ran {count} time(s).")
        self._last_instruction = instr
        self.memory.record_trace({"type": "loop", "count": count, "instruction": instr})

    # ─────────────────────────────────────────
    # FUNCTIONS
    # ─────────────────────────────────────────

    def _exec_define_function(self, parsed: ParsedIntent):
        name   = parsed.data["name"]
        params = parsed.data["params"]
        body   = parsed.data["body"]
        self.memory.set_function(name, params, body)
        param_str = ", ".join(params)
        print(f"[MLang] Function \"{name}\" saved.")
        print(f"         Parameters: {param_str}")
        print(f"         Body: \"{body}\"")
        print(f"         Call: {name}({', '.join('<'+p+'>' for p in params)})")

    def _exec_call_function(self, parsed: ParsedIntent):
        name = parsed.data["name"]
        fn   = self.memory.get_function(name)
        if not fn:
            print(f"[MLang] No function named \"{name}\".")
            return

        if self.memory.call_depth() >= self.MAX_RECURSION:
            print(f"[MLang] Maximum recursion depth ({self.MAX_RECURSION}) reached.")
            return

        params = fn["params"]
        body   = fn["body"]

        # Build arg binding
        if "kwargs" in parsed.data:
            kwargs = parsed.data["kwargs"]
            bound  = {}
            for p in params:
                if p in kwargs:
                    bound[p] = kwargs[p]
                else:
                    v = self.memory.get_variable(p)
                    if v is not None:
                        bound[p] = v
                    else:
                        print(f"[MLang] Missing argument \"{p}\" for \"{name}\".")
                        return
        elif "args" in parsed.data:
            args = parsed.data["args"]
            if len(params) > 0 and len(args) != len(params):
                print(f"[MLang] \"{name}\" needs {len(params)} argument(s), got {len(args)}.")
                return
            bound = dict(zip(params, args))
        else:
            bound = {}

        # Substitute params into body — use word boundaries to avoid corrupting other text
        import re as _re
        resolved = body
        for p in sorted(bound.keys(), key=len, reverse=True):
            resolved = _re.sub(r"\b" + _re.escape(p) + r"\b", str(bound[p]), resolved)

        print(f"[MLang] Calling \"{name}\" with {bound}")
        print(f"         → \"{resolved}\"")
        print()

        # Execute with scoped variables
        snap = self.memory.snapshot_variables()
        for p, v in bound.items():
            self.memory.set_variable(p, v)

        self.memory.push_call(name)
        self.memory.record_trace({"type": "function_call", "name": name,
                                   "args": bound, "body": resolved})

        inner = self.parser.parse(resolved)
        self._dispatch(inner, resolved)

        self.memory.pop_call()
        ret = self.memory.get_return()
        if ret is not None:
            print(f"[MLang] \"{name}\" returned: {ret}")
            self.memory.set_variable("result", ret)

        self.memory.restore_variables(snap)
        if ret is not None:
            self.memory.set_variable("result", ret)

        self._last_instruction = resolved

    def _exec_return_value(self, parsed: ParsedIntent):
        expr   = parsed.data.get("expr", "")
        result = self._eval_expr(expr)
        if result is None:
            result = self.memory.get_variable(expr.strip())
        if result is not None:
            self.memory.set_return(result)
            self.memory.set_variable("result", result)   # ← critical for recursion
            print(f"[MLang] Returning: {result}")
        else:
            print(f"[MLang] Could not evaluate return expression: \"{expr}\"")

    def _exec_define(self, parsed: ParsedIntent, original: str):
        name  = parsed.data["name"]
        instr = parsed.data["instruction"]
        if instr == "__last__":
            if self._last_instruction:
                instr = self._last_instruction
            else:
                print("[MLang] No previous instruction to save.")
                return
        self.memory.set_definition(name, instr)
        print(f"[MLang] Saved \"{name}\" → \"{instr}\"")

    def _exec_run_definition(self, parsed: ParsedIntent):
        name  = parsed.data["name"]
        instr = self.memory.get_definition(name)
        print(f"[MLang] Running \"{name}\"...")
        inner = self.parser.parse(instr)
        self._dispatch(inner, instr)
        self._last_instruction = instr

    # ─────────────────────────────────────────
    # LISTS
    # ─────────────────────────────────────────

    def _exec_create_list(self, parsed: ParsedIntent):
        name = parsed.data["name"]

        # List comprehension: squares = n*n for n in 1 to 5
        if parsed.data.get("comprehension"):
            expr  = parsed.data["expr"]
            var   = parsed.data["var"]
            start = parsed.data["start"]
            end   = parsed.data["end"]
            step  = parsed.data.get("step", 1)
            items = []
            for val in range(start, end + 1, step):
                resolved_expr = expr.replace(var, str(val))
                result = self._eval_expr(resolved_expr)
                items.append(result if result is not None else val)
            self.memory.set_list(name, items)
            print(f"[MLang] List \"{name}\" = [{', '.join(str(x) for x in items)}]")
            print(f"         Generated {len(items)} items via comprehension")
            return

        items = parsed.data["items"]
        self.memory.set_list(name, items)
        print(f"[MLang] List \"{name}\" created with {len(items)} item(s): {items}")

    def _exec_append_list(self, parsed: ParsedIntent):
        name = parsed.data["name"]
        val  = parsed.data["value"]
        self.memory.append_to_list(name, val)
        lst = self.memory.get_list(name)
        print(f"[MLang] Added {val} to \"{name}\". Now: {lst}")

    def _exec_get_list_item(self, parsed: ParsedIntent):
        name  = parsed.data["name"]
        index = parsed.data["index"]
        item  = self.memory.list_item(name, index)
        if item is not None:
            print(f"[MLang] {name}[{index}] = {item}")
            self.memory.set_variable("result", item)
        else:
            lst = self.memory.get_list(name)
            size = len(lst) if lst else 0
            print(f"[MLang] Index {index} out of range for \"{name}\" (length {size}).")

    def _exec_list_op(self, parsed: ParsedIntent):
        name = parsed.data["name"]
        op   = parsed.data["op"]

        # Route table-specific ops before the list null-check
        if op == "sort_by":
            return self._exec_sort_table_by(parsed)
        if op.startswith("table_"):
            return self._exec_table_agg(parsed)

        lst  = self.memory.get_list(name)

        if lst is None:
            print(f"[MLang] No list named \"{name}\".")
            return

        if op == "sort":
            desc   = parsed.data.get("descending", False)
            result = sorted(lst, reverse=desc)
            self.memory.set_list(name, result)
            print(f"[MLang] Sorted \"{name}\"{'  descending' if desc else ''}: {result}")

        elif op == "reverse":
            result = list(reversed(lst))
            self.memory.set_list(name, result)
            print(f"[MLang] Reversed \"{name}\": {result}")

        elif op == "shuffle":
            import random
            result = lst[:]
            random.shuffle(result)
            self.memory.set_list(name, result)
            print(f"[MLang] Shuffled \"{name}\": {result}")

        elif op == "unique":
            result = list(dict.fromkeys(lst))
            self.memory.set_list(name, result)
            print(f"[MLang] Unique items in \"{name}\": {result}")

        elif op == "filter":
            oper  = parsed.data.get("operator", ">")
            value = parsed.data.get("value", 0)
            result = [x for x in lst if self._compare(x, oper, value)]
            print(f"[MLang] Filtered \"{name}\" {oper} {value}: {result}  ({len(result)} items)")
            self.memory.set_last_result(result)
            self.memory.set_variable("result", len(result))

        elif op == "sum":
            result = sum(x for x in lst if isinstance(x, (int, float)))
            print(f"[MLang] Sum of \"{name}\" = {result}")
            self.memory.set_variable("result", result)

        elif op == "avg":
            nums = [x for x in lst if isinstance(x, (int, float))]
            if nums:
                result = round(sum(nums)/len(nums), 4)
                print(f"[MLang] Average of \"{name}\" = {result}")
                self.memory.set_variable("result", result)

        elif op == "min":
            nums = [x for x in lst if isinstance(x, (int, float))]
            if nums:
                result = min(nums)
                print(f"[MLang] Minimum of \"{name}\" = {result}")
                self.memory.set_variable("result", result)

        elif op == "max":
            nums = [x for x in lst if isinstance(x, (int, float))]
            if nums:
                result = max(nums)
                print(f"[MLang] Maximum of \"{name}\" = {result}")
                self.memory.set_variable("result", result)

        elif op == "count":
            result = len(lst)
            print(f"[MLang] Length of \"{name}\" = {result}")
            self.memory.set_variable("result", result)

        elif op == "map":
            expr = parsed.data.get("expr", "")
            results = []
            for item in lst:
                mapped = self._eval_expr(expr.replace("item", str(item)).replace("x", str(item)))
                results.append(mapped if mapped is not None else item)
            print(f"[MLang] Mapped \"{name}\": {results}")
            self.memory.set_list(name, results)

        elif op == "unique":
            seen = []
            for x in lst:
                if x not in seen: seen.append(x)
            self.memory.set_list(name, seen)
            print(f"[MLang] Unique values in \"{name}\": {seen}  ({len(seen)} distinct)")
            self.memory.set_variable("result", len(seen))

        elif op == "shuffle":
            import random
            shuffled = lst[:]
            random.shuffle(shuffled)
            self.memory.set_list(name, shuffled)
            print(f"[MLang] Shuffled \"{name}\": {shuffled}")

        elif op == "minmax":
            mn, mx = min(lst), max(lst)
            print(f"[MLang] \"{name}\": min={mn}, max={mx}, range={mx-mn}")
            self.memory.set_variable("min", mn)
            self.memory.set_variable("max", mx)
            self.memory.set_variable("result", mx - mn)

        elif op == "sort_by":
            return self._exec_sort_table_by(parsed)

        elif op.startswith("table_"):
            return self._exec_table_agg(parsed)

        elif op == "dedup":
            seen = set(); result = []
            for item in lst:
                key = str(item)
                if key not in seen: seen.add(key); result.append(item)
            self.memory.set_list(name, result)
            print(f"[MLang] Deduplicated \"{name}\": {result}  ({len(lst)-len(result)} removed)")

        elif op == "flatten":
            flat = []
            for item in lst:
                if isinstance(item, (list, tuple)): flat.extend(item)
                else: flat.append(item)
            self.memory.set_list(name, flat)
            print(f"[MLang] Flattened \"{name}\": {flat}")

        elif op == "zip":
            name2 = parsed.data.get("name2", "")
            lst2 = self.memory.get_list(name2)
            if lst2 is None:
                print(f'[MLang] No list \"{name2}\".')
                return
            paired = list(zip(lst, lst2))
            zname = f"{name}_{name2}_zipped"
            self.memory.set_list(zname, [list(p) for p in paired])
            print(f"[MLang] Zipped \"{name}\" with \"{name2}\":")
            for p in paired[:8]:
                print(f"         {p[0]} ↔ {p[1]}")
            if len(paired) > 8: print(f"         … ({len(paired)} pairs total)")

        elif op == "intersection":
            name2 = parsed.data.get("name2", "")
            lst2  = self.memory.get_list(name2) or []
            result = [x for x in lst if x in lst2]
            self.memory.set_list(f"{name}_intersect_{name2}", result)
            print(f"[MLang] {name} ∩ {name2} = {result}")

        elif op == "union":
            name2 = parsed.data.get("name2", "")
            lst2  = self.memory.get_list(name2) or []
            seen = set(); result = []
            for x in lst + lst2:
                if x not in seen: seen.add(x); result.append(x)
            self.memory.set_list(f"{name}_union_{name2}", result)
            print(f"[MLang] {name} ∪ {name2} = {result}")

        elif op == "difference":
            name2 = parsed.data.get("name2", "")
            lst2  = set(self.memory.get_list(name2) or [])
            result = [x for x in lst if x not in lst2]
            self.memory.set_list(f"{name}_diff_{name2}", result)
            print(f"[MLang] {name} minus {name2} = {result}")

        elif op == "count_where":
            op_sym = parsed.data.get("op_sym", ">")
            val    = parsed.data.get("val", 0)
            ops    = {">": lambda x: x > val, "<": lambda x: x < val,
                     ">=": lambda x: x >= val, "<=": lambda x: x <= val, "==": lambda x: x == val}
            fn = ops.get(op_sym, lambda x: False)
            result = sum(1 for x in lst if isinstance(x, (int, float)) and fn(x))
            print(f"[MLang] Items in \"{name}\" {op_sym} {val}: {result}")
            self.memory.set_variable("result", result)

        elif op == "shuffle":
            import random
            result = lst[:]
            random.shuffle(result)
            self.memory.set_list(name, result)
            print(f"[MLang] Shuffled \"{name}\": {result}")

        elif op == "sample":
            import random
            n_items = parsed.data.get("n", 1)
            result = random.sample(lst, min(n_items, len(lst)))
            self.memory.set_list("sample", result)
            print(f"[MLang] Sample of {n_items} from \"{name}\": {result}")

        elif op.startswith("stat_"):
            stat_name = op[5:]
            extra = parsed.data.get("p")
            return self._exec_stat_op(stat_name, lst, extra)

    def _exec_show_list(self, parsed: ParsedIntent):
        name = parsed.data["name"]
        lst  = self.memory.get_list(name)
        if lst is None:
            print(f"[MLang] No list named \"{name}\".")
            return
        print(f"[MLang] {name} ({len(lst)} items):")
        for i, item in enumerate(lst):
            print(f"  [{i}] {item}")

    # ─────────────────────────────────────────
    # TABLES
    # ─────────────────────────────────────────

    def _exec_create_table(self, parsed: ParsedIntent):
        name    = parsed.data["name"]
        columns = parsed.data["columns"]
        self.memory.set_table(name, [])
        print(f"[MLang] Table \"{name}\" created.")
        print(f"         Columns: {', '.join(columns)}")
        self.memory.set_variable(f"_table_{name}_cols", str(columns))

    def _exec_add_row(self, parsed: ParsedIntent):
        name = parsed.data["name"]
        row  = parsed.data["row"]
        self.memory.add_row(name, row)
        tbl = self.memory.get_table(name)
        print(f"[MLang] Row added to \"{name}\": {row}")
        print(f"         Table now has {len(tbl)} row(s).")

    def _exec_query_table(self, parsed: ParsedIntent):
        name   = parsed.data["name"]
        col    = parsed.data["column"]
        op     = parsed.data["operator"]
        value  = parsed.data["value"]
        tbl    = self.memory.get_table(name)

        if tbl is None:
            print(f"[MLang] No table named \"{name}\".")
            return

        results = []
        for row in tbl:
            if col in row:
                try:
                    if self._compare(float(row[col]), op, float(value)):
                        results.append(row)
                except (ValueError, TypeError):
                    if self._compare(row[col], op, value):
                        results.append(row)

        print(f"[MLang] Query \"{name}\" where {col} {op} {value}:")
        if results:
            for row in results:
                print(f"  {row}")
        else:
            print("  (no matches)")
        print(f"  Found {len(results)} row(s).")
        self.memory.set_variable("result", len(results))

    def _exec_show_table(self, parsed: ParsedIntent):
        name = parsed.data["name"]
        tbl  = self.memory.get_table(name)
        if tbl is None:
            print(f"[MLang] No table named \"{name}\".")
            return
        if not tbl:
            print(f"[MLang] Table \"{name}\" is empty.")
            return

        cols = list(tbl[0].keys())
        widths = {c: max(len(c), max(len(str(row.get(c, ""))) for row in tbl)) for c in cols}

        print(f"\n[MLang] Table: {name} ({len(tbl)} rows)")
        header = "  " + " | ".join(c.ljust(widths[c]) for c in cols)
        print(header)
        print("  " + "-" * (len(header) - 2))
        for row in tbl:
            print("  " + " | ".join(str(row.get(c, "")).ljust(widths[c]) for c in cols))
        print()

    # ─────────────────────────────────────────
    # PIPELINE
    # ─────────────────────────────────────────

    def _exec_pipeline(self, parsed: ParsedIntent):
        steps = parsed.data["steps"]
        data  = None

        for step in steps:
            step = step.strip().lower()

            # "take X" — initialize
            m = re.match(r"take (\w+)", step)
            if m:
                name = m.group(1)
                data = self.memory.get_list(name) or self.memory.get_table(name)
                if data is None:
                    print(f"[MLang] No data named \"{name}\".")
                    return
                print(f"  [pipeline] Source: {name} ({len(data)} items)")
                continue

            if data is None:
                # First step might be data reference
                data = self.memory.get_list(step) or self.memory.get_table(step)
                if data:
                    print(f"  [pipeline] Source: {step} ({len(data)} items)")
                    continue

            # "filter > 50" / "filter where item > 50"
            m = re.match(r"filter(?:\s+where)?(?:\s+\w+)?\s*([><=!]+)\s*([\-]?\d+\.?\d*)", step)
            if m and isinstance(data, list):
                op  = m.group(1)
                val = self._to_num(m.group(2))
                data = [x for x in data if isinstance(x, (int, float)) and self._compare(x, op, val)]
                print(f"  [pipeline] Filter {op} {val}: {len(data)} items")
                continue

            # "sort" / "sort descending"
            if "sort" in step:
                desc = "desc" in step or "reverse" in step
                data = sorted([x for x in data if isinstance(x, (int, float))], reverse=desc)
                print(f"  [pipeline] Sort{'↓' if desc else '↑'}: {data}")
                continue

            # "reverse"
            if step == "reverse" or step == "reversed":
                data = list(reversed(data))
                print(f"  [pipeline] Reversed")
                continue

            # "top N" / "first N" / "last N"
            m = re.match(r"(?:top|first) (\d+)", step)
            if m:
                data = data[:int(m.group(1))]
                print(f"  [pipeline] Top {m.group(1)}: {data}")
                continue

            m = re.match(r"last (\d+)", step)
            if m:
                data = data[-int(m.group(1)):]
                print(f"  [pipeline] Last {m.group(1)}: {data}")
                continue

            # "sum" / "average" / "max" / "min" / "count"
            if step in ("sum", "total"):
                result = sum(x for x in data if isinstance(x, (int, float)))
                print(f"  [pipeline] Sum = {result}")
                self.memory.set_variable("result", result)
                data = [result]
                continue

            if step in ("average", "avg", "mean"):
                nums = [x for x in data if isinstance(x, (int, float))]
                result = round(sum(nums)/len(nums), 4) if nums else 0
                print(f"  [pipeline] Average = {result}")
                self.memory.set_variable("result", result)
                data = [result]
                continue

            if step in ("max", "maximum"):
                result = max(x for x in data if isinstance(x, (int, float)))
                print(f"  [pipeline] Max = {result}")
                self.memory.set_variable("result", result)
                continue

            if step in ("min", "minimum"):
                result = min(x for x in data if isinstance(x, (int, float)))
                print(f"  [pipeline] Min = {result}")
                self.memory.set_variable("result", result)
                continue

            if step in ("count", "length", "size"):
                result = len(data)
                print(f"  [pipeline] Count = {result}")
                self.memory.set_variable("result", result)
                continue

            # "print" / "show" / "display"
            if step in ("print", "show", "display", "output"):
                print(f"  [pipeline] Result: {data}")
                continue

            # "save as X" / "store in X"
            m = re.match(r"(?:save|store)(?: as| in| to)? (\w+)", step)
            if m:
                self.memory.set_list(m.group(1), data)
                print(f"  [pipeline] Saved as \"{m.group(1)}\"")
                continue

            # "map * 2" / "map x + 1"
            m = re.match(r"map\s+(.+)", step)
            if m:
                expr = m.group(1)
                result = []
                for x in data:
                    val = self._eval_expr(expr.replace("x", str(x)).replace("item", str(x)))
                    result.append(val if val is not None else x)
                data = result
                print(f"  [pipeline] Mapped: {data}")
                continue

        # Pipeline done — store pipe result
        if data is not None:
            self.memory.set_pipe(data)
            if isinstance(data, list) and len(data) > 1:
                print(f"  [pipeline] Final: {data}")

    # ─────────────────────────────────────────
    # KNOWLEDGE QUERY
    # ─────────────────────────────────────────

    def _exec_knowledge_query(self, parsed: ParsedIntent):
        query = parsed.data.get("query", "")
        lower = query.lower()

        # Check if it's a simple "what is X" for a known variable first
        import re as _re
        m = _re.match(r"(?:what(?:'s| is)|what's|show|print|display) (?:the |my )?(\w+)\??$", lower)
        if m:
            name = m.group(1)
            if self.memory.has_variable(name):
                val = self.memory.get_variable(name)
                print(f"[MLang] {name} = {val}")
                return
            if self.memory.has_list(name):
                self._exec_show_list(ParsedIntent("SHOW_LIST", {"name": name}))
                return
            if self.memory.has_table(name):
                self._exec_show_table(ParsedIntent("SHOW_TABLE", {"name": name}))
                return

        # Try to resolve with stdlib constants / known facts first
        from stdlib.domains import STDLIB
        KNOWN = {
            "gravity": (9.80665, "m/s²", "The acceleration due to Earth's gravity"),
            "pi": (3.14159265358979, "", "The ratio of a circle's circumference to its diameter"),
            "speed of light": (299792458, "m/s", "The speed of light in a vacuum"),
            "avogadro": (6.022e23, "mol⁻¹", "The number of particles in one mole of a substance"),
            "absolute zero": (-273.15, "°C", "The coldest possible temperature"),
            "golden ratio": (1.61803398875, "", "φ = (1+√5)/2, appears throughout nature and art"),
            "planck constant": (6.626e-34, "J·s", "Fundamental quantum of action"),
            "boltzmann constant": (1.381e-23, "J/K", "Relates temperature to thermal energy"),
        }
        for key, (val, unit, desc) in KNOWN.items():
            if key in lower:
                print(f"[MLang] {key.title()}: {val} {unit}")
                print(f"         {desc}")
                return

        # Mathematical facts
        math_facts = {
            "prime": lambda: "A prime number is divisible only by 1 and itself. E.g.: 2, 3, 5, 7, 11, 13...",
            "fibonacci": lambda: "The Fibonacci sequence: 0, 1, 1, 2, 3, 5, 8, 13, 21... each number = sum of previous two.",
            "pythagorean theorem": lambda: "a² + b² = c², where c is the hypotenuse of a right triangle.",
            "quadratic formula": lambda: "x = (-b ± √(b²-4ac)) / 2a, for ax² + bx + c = 0",
            "euler's number": lambda: f"e ≈ {math.e:.10f}. Base of natural logarithms.",
        }
        for key, fn in math_facts.items():
            if key in lower:
                print(f"[MLang] {fn()}")
                return

        # Try to find a computation embedded in the query
        nums = re.findall(r"[\-]?\d+\.?\d*", query)
        for trigger in ["factorial", "fibonacci", "sqrt", "square root", "sin", "cos", "tan"]:
            if trigger in lower and nums:
                op = trigger.replace(" ", "_").replace("square_root", "sqrt")
                fn = STDLIB.lookup(op)
                if fn:
                    try:
                        result = fn["fn"](float(nums[0]))
                        if isinstance(result, float) and result == int(result):
                            result = int(result)
                        print(f"[MLang] {trigger}({nums[0]}) = {result}")
                        return
                    except Exception:
                        pass

        # General knowledge — provide factual response
        print(f"[MLang] Here's what I know about: {query}")
        print()
        responses = self._knowledge_response(lower, query)
        for line in responses:
            print(f"  {line}")

    def _knowledge_response(self, lower: str, original: str) -> list:
        """Return lines of knowledge about the query."""
        kb = {
            # Science
            "dna": ["DNA (Deoxyribonucleic acid) carries genetic information.",
                    "Discovered by Watson & Crick in 1953 (with Franklin's X-ray data).",
                    "Double helix structure with base pairs: A-T, G-C."],
            "photosynthesis": ["Converts CO₂ + H₂O + sunlight → glucose + O₂",
                                "Equation: 6CO₂ + 6H₂O + light → C₆H₁₂O₆ + 6O₂",
                                "Occurs in chloroplasts of plant cells."],
            "newton": ["Isaac Newton (1643–1727), English mathematician & physicist.",
                       "Laws of Motion: Inertia, F=ma, Action-Reaction.",
                       "Also developed calculus and the law of gravitation."],
            "einstein": ["Albert Einstein (1879–1955), theoretical physicist.",
                         "Developed Special and General Relativity.",
                         "E = mc² — mass-energy equivalence.",
                         "Nobel Prize in Physics (1921) for photoelectric effect."],
            "black hole": ["A region of spacetime where gravity is so strong nothing can escape.",
                            "Formed from collapsed massive stars.",
                            "Event horizon = the point of no return.",
                            "First image captured in 2019 (M87 galaxy)."],
            "quantum": ["Quantum mechanics describes nature at atomic/subatomic scales.",
                         "Key principles: wave-particle duality, superposition, entanglement.",
                         "Planck, Heisenberg, Schrödinger, Bohr were key founders."],
            "relativity": ["Special Relativity: time dilates and length contracts near light speed.",
                            "General Relativity: mass curves spacetime, causing gravity.",
                            "GPS satellites must correct for both effects."],
            # Math
            "calculus": ["Calculus has two branches: differential and integral.",
                          "Differential: rates of change (derivatives).",
                          "Integral: accumulation / area under curves.",
                          "Invented independently by Newton and Leibniz."],
            "prime number": ["A prime has exactly 2 factors: 1 and itself.",
                              "Infinitely many primes exist (Euclid's proof).",
                              "Largest known prime (2024): 2^136,279,841 − 1"],
            # CS
            "algorithm": ["A step-by-step procedure for solving a problem.",
                           "Key properties: correctness, efficiency, termination.",
                           "Big O notation measures time/space complexity."],
            "sorting": ["Common sorting: Bubble O(n²), Merge O(n log n), Quick O(n log n) avg.",
                         "Best known lower bound for comparison sort: O(n log n).",
                         "Python's Timsort is O(n log n) and very fast in practice."],
            "recursion": ["A function that calls itself with a smaller input.",
                           "Needs a base case to terminate.",
                           "Examples: factorial(n) = n * factorial(n-1), fibonacci."],
            "binary search": ["Finds target in sorted array in O(log n) time.",
                               "Compare target to middle, halve the search space.",
                               "Far faster than linear search O(n) for large data."],
            # Geography
            "india": ["Area: 3.287 million km². Population: 1.4 billion.",
                       "7th largest country by area, 2nd most populous.",
                       "Capital: New Delhi. GDP: ~$3.7 trillion (2024)."],
            "earth": ["3rd planet from the Sun. Only known planet with life.",
                       "Diameter: 12,742 km. Mass: 5.97 × 10²⁴ kg.",
                       "1 revolution: 365.25 days. 1 rotation: 24 hours."],
            "sun": ["Type G main-sequence star. Age: 4.6 billion years.",
                     "Mass: 1.99 × 10³⁰ kg (99.86% of solar system).",
                     "Core temp: ~15 million °C. Surface temp: ~5,500 °C."],
            "moon": ["Earth's natural satellite. Distance: ~384,400 km.",
                      "Diameter: 3,474 km. No atmosphere.",
                      "First human landing: Apollo 11, July 20, 1969."],
            # History
            "world war 2": ["1939–1945. Allied Powers vs Axis Powers.",
                             "~70–85 million deaths, including ~6 million in Holocaust.",
                             "Ended with Germany's surrender (May 8) and Japan's (Sep 2, 1945)."],
            "french revolution": ["1789–1799. Overthrew French monarchy.",
                                   "Key ideas: Liberty, Equality, Fraternity.",
                                   "Led to rise of Napoleon Bonaparte."],
        }

        for key, lines in kb.items():
            if key in lower or any(word in lower for word in key.split()):
                return lines

        return [
            "I don't have a specific entry for that query.",
            "Try using MLang's computation features:",
            "  \"factorial of 10\"  →  computes 10!",
            "  \"sin of 45\"        →  trig calculation",
            "  \"convert 100 celsius to fahrenheit\"",
            "  \"what is pi\"       →  mathematical constant",
            "",
            "For live knowledge, please use a web search."
        ]

    # ─────────────────────────────────────────
    # PRINT
    # ─────────────────────────────────────────

    def _exec_print(self, parsed: ParsedIntent):
        target = parsed.data.get("target", "")
        interpolate = parsed.data.get("interpolate", False)

        # String interpolation: {varname} → value
        if interpolate or ("{" in target and "}" in target):
            import re as _re
            def replacer(m):
                vname = m.group(1)
                val = self.memory.get_variable(vname)
                if val is None: val = self.memory.resolve(vname)
                return str(val) if val is not None else m.group(0)
            message = _re.sub(r"\{(\w+)\}", replacer, target)
            print(f"[MLang] → {message}")
            self.memory.set_variable("result", message)
            return

        if self.memory.has_list(target):
            self._exec_show_list(ParsedIntent(Intent.SHOW_LIST, {"name": target}))
        elif self.memory.has_table(target):
            self._exec_show_table(ParsedIntent(Intent.SHOW_TABLE, {"name": target}))
        elif self.memory.has_variable(target):
            val = self.memory.get_variable(target)
            print(f"[MLang] {target} = {val}")
        else:
            # Multi-word: try resolving each word as a variable
            words = target.split()
            resolved = []
            for w in words:
                val = self.memory.get_variable(w)
                resolved.append(str(val) if val is not None else w)
            message = " ".join(resolved)
            if message != target:
                print(f"[MLang] → {message}")
                self.memory.set_variable("result", message)
            else:
                # Evaluate as expression
                result = self._eval_expr(target)
                if result is not None:
                    print(f"[MLang] {target} = {result}")
                else:
                    print(f"[MLang] → {target}")

    # ─────────────────────────────────────────
    # HELPERS
    # ─────────────────────────────────────────

    def _substitute(self, text: str, bindings: dict) -> str:
        for k, v in bindings.items():
            text = re.sub(r"\b" + re.escape(k) + r"\b", str(v), text)
        return text

    def _to_num(self, s):
        try:
            val = float(str(s).strip())
            return int(val) if val == int(val) else val
        except (ValueError, TypeError):
            return s


    # ─────────────────────────────────────────
    # RULES & EVENTS EXECUTION
    # ─────────────────────────────────────────

    def _exec_define_rule(self, parsed: ParsedIntent):
        from engine.rules import Rule
        data = parsed.data
        rule = Rule(
            name=data["name"],
            watches=data["watches"],
            condition=data.get("condition"),
            action=data["action"],
            trigger_type=data.get("trigger_type", "whenever"),
        )
        self.rules_engine.add_rule(rule)

    def _exec_define_event(self, parsed: ParsedIntent):
        from engine.rules import Event
        data  = parsed.data
        event = Event(
            name=data["name"],
            condition=data["condition"],
            action=data["action"],
            repeatable=data.get("repeatable", True),
        )
        self.rules_engine.add_event(event)

    def _exec_remove_rule(self, parsed: ParsedIntent):
        name = parsed.data.get("name", "")
        if not self.rules_engine.remove_rule(name):
            print(f"[Rules] No rule named \"{name}\".")

    def _exec_remove_event(self, parsed: ParsedIntent):
        name = parsed.data.get("name", "")
        if not self.rules_engine.remove_event(name):
            print(f"[Events] No event named \"{name}\".")

    # ─────────────────────────────────────────
    # FILE I/O EXECUTION
    # ─────────────────────────────────────────

    def _exec_file_read(self, parsed: ParsedIntent):
        filename = parsed.data.get("filename", "")
        as_name  = parsed.data.get("as_name")
        self.file_io.read(filename, as_name)

    def _exec_file_write(self, parsed: ParsedIntent):
        data_name = parsed.data.get("data_name", "")
        filename  = parsed.data.get("filename", "")
        self.file_io.write(data_name, filename)

    def _exec_file_append(self, parsed: ParsedIntent):
        data_name = parsed.data.get("data_name", "")
        filename  = parsed.data.get("filename", "")
        self.file_io.append(data_name, filename)


    # ─────────────────────────────────────────
    # NATURAL MATH EXTENSIONS
    # ─────────────────────────────────────────

    def _exec_percent_of(self, pct, total):
        result = round(pct / 100 * total, 4)
        if result == int(result): result = int(result)
        print(f"[MLang] {pct}% of {total} = {result}")
        self.memory.set_variable("result", result)
        return result

    def _exec_days_until(self, date_str):
        import datetime
        try:
            target = datetime.date.fromisoformat(str(date_str))
            today  = datetime.date.today()
            delta  = (target - today).days
            if delta > 0:
                print(f"[MLang] {delta} days until {date_str}")
            elif delta == 0:
                print(f"[MLang] {date_str} is today!")
            else:
                print(f"[MLang] {date_str} was {abs(delta)} days ago")
            self.memory.set_variable("result", delta)
        except ValueError:
            print(f"[MLang] Invalid date: \"{date_str}\" — use YYYY-MM-DD format")

    def _exec_days_since(self, date_str):
        import datetime
        try:
            past  = datetime.date.fromisoformat(str(date_str))
            today = datetime.date.today()
            delta = (today - past).days
            print(f"[MLang] {delta} days since {date_str}")
            self.memory.set_variable("result", delta)
        except ValueError:
            print(f"[MLang] Invalid date: \"{date_str}\"")


    # ─────────────────────────────────────────
    # PROGRAM EXECUTION (multi-line)
    # ─────────────────────────────────────────

    def _exec_program(self, parsed):
        lines = parsed.data.get("lines", [])
        print(f"[MLang] Running program ({len(lines)} steps)...")
        print()
        for i, line in enumerate(lines, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            print(f"  [{i}] {line}")
            inner = self.parser.parse(line)
            self._dispatch(inner, line)
            print()
        print(f"[MLang] Program complete.")

    # ─────────────────────────────────────────
    # STRING OPERATIONS
    # ─────────────────────────────────────────

    def _exec_string_op(self, op: str, args: list):
        """Execute string operations not in stdlib."""
        if op == "concatenate":
            parts = [str(self.memory.get_variable(a) or a) for a in args]
            result = "".join(parts)
            self.memory.set_variable("result", result)
            print(f"[MLang] Concatenated: \"{result}\"")

        elif op == "interpolate":
            template = args[0] if args else ""
            result = self.parser._interpolate(template)
            self.memory.set_variable("result", result)
            print(f"[MLang] → \"{result}\"")

        elif op == "format_number":
            n = args[0] if args else 0
            try:
                val = float(str(n))
                formatted = f"{val:,.2f}"
                print(f"[MLang] {n} → \"{formatted}\"")
                self.memory.set_variable("result", formatted)
            except (ValueError, TypeError):
                print(f"[MLang] Cannot format \"{n}\" as number")


    # ─────────────────────────────────────────
    # STRING OPERATIONS
    # ─────────────────────────────────────────

    def _exec_string_domain(self, parsed):
        sub    = parsed.data.get("sub", "")
        target = parsed.data.get("target", "")
        raw    = parsed.data.get("raw", "")

        # Resolve target: try as variable, list→join, else literal
        resolved = self.memory.get_variable(target)
        if resolved is None:
            resolved = target  # treat as literal string

        s = str(resolved)

        if sub in ("reverse", "reverse_string"):
            result = s[::-1]
            print(f"[MLang] reverse(\"{s}\") = \"{result}\"")

        elif sub in ("uppercase", "upper"):
            result = s.upper()
            print(f"[MLang] uppercase(\"{s}\") = \"{result}\"")

        elif sub in ("lowercase", "lower"):
            result = s.lower()
            print(f"[MLang] lowercase(\"{s}\") = \"{result}\"")

        elif sub in ("title_case", "title"):
            result = s.title()
            print(f"[MLang] title_case(\"{s}\") = \"{result}\"")

        elif sub == "capitalize":
            result = s.capitalize()
            print(f"[MLang] capitalize(\"{s}\") = \"{result}\"")

        elif sub == "length":
            result = len(s)
            print(f"[MLang] length(\"{s}\") = {result}")

        elif sub == "word_count":
            result = len(s.split())
            print(f"[MLang] word_count(\"{s}\") = {result}")

        elif sub == "split":
            sep  = parsed.data.get("sep", " ")
            parts = s.split(sep)
            result = parts
            list_name = f"parts"
            self.memory.set_list(list_name, parts)
            print(f"[MLang] split(\"{s}\", \"{sep}\") = {parts}")
            print(f"         Saved as list \"{list_name}\"")

        elif sub == "contains":
            sub2 = parsed.data.get("sub2", "")
            result = sub2 in s
            sym = "✓ YES" if result else "✗ NO"
            print(f"[MLang] \"{s}\" contains \"{sub2}\" → {sym}")

        elif sub == "palindrome":
            clean = s.lower().replace(" ", "")
            result = clean == clean[::-1]
            sym = "✓ YES" if result else "✗ NO"
            print(f"[MLang] is \"{s}\" a palindrome? → {sym}")

        elif sub == "find":
            needle = parsed.data.get("needle", "")
            idx = s.find(needle)
            result = idx
            if idx >= 0:
                print(f'[MLang] \"{needle}\" found in \"{s}\" at position {idx}')
            else:
                print(f'[MLang] \"{needle}\" not found in \"{s}\"')

        elif sub == "replace":
            needle      = parsed.data.get("needle", "")
            replacement = parsed.data.get("replacement", "")
            result = s.replace(needle, replacement)
            print(f'[MLang] replace(\"{needle}\" → \"{replacement}\") in \"{s}\" = \"{result}\"')

        elif sub == "starts_with":
            needle = parsed.data.get("needle", "")
            result = s.startswith(needle)
            sym = "✓ YES" if result else "✗ NO"
            print(f'[MLang] \"{s}\" starts with \"{needle}\" → {sym}')

        elif sub == "ends_with":
            needle = parsed.data.get("needle", "")
            result = s.endswith(needle)
            sym = "✓ YES" if result else "✗ NO"
            print(f'[MLang] \"{s}\" ends with \"{needle}\" → {sym}')

        else:
            print(f"[MLang] Unknown string operation: {sub}")
            result = None

        if result is not None:
            self.memory.set_variable("result", result)
            self.memory.set_last_result(result)

    # ─────────────────────────────────────────
    # NUMBER CHECK (is N prime? even? odd?)
    # ─────────────────────────────────────────

    def _exec_number_check(self, parsed):
        n     = parsed.data.get("n", 0)
        check = parsed.data.get("check", "")
        from stdlib.domains import STDLIB
        import math

        if check == "prime":
            fn = STDLIB.lookup("is_prime")
            result = fn["fn"](int(n)) if fn else self._is_prime(int(n))
            sym = "✓ YES, prime" if result else "✗ NO, not prime"
            print(f"[MLang] Is {int(n)} prime? → {sym}")

        elif check == "even":
            result = int(n) % 2 == 0
            sym = "✓ YES, even" if result else "✗ NO, odd"
            print(f"[MLang] Is {int(n)} even? → {sym}")

        elif check == "odd":
            result = int(n) % 2 != 0
            sym = "✓ YES, odd" if result else "✗ NO, even"
            print(f"[MLang] Is {int(n)} odd? → {sym}")

        elif check == "perfect":
            divisors = [i for i in range(1, int(n)) if int(n) % i == 0]
            result = sum(divisors) == int(n)
            sym = "✓ YES, perfect number" if result else f"✗ NO (sum of divisors = {sum(divisors)})"
            print(f"[MLang] Is {int(n)} a perfect number? → {sym}")

        elif check.startswith("divisible by "):
            d = int(check.split("divisible by ")[1])
            result = int(n) % d == 0
            sym = "✓ YES" if result else "✗ NO"
            print(f"[MLang] Is {int(n)} divisible by {d}? → {sym}")

        else:
            result = False
            print(f"[MLang] Unknown check: {check}")

        self.memory.set_variable("result", result)

    def _is_prime(self, n):
        if n < 2: return False
        if n == 2: return True
        if n % 2 == 0: return False
        import math
        for i in range(3, int(math.sqrt(n))+1, 2):
            if n % i == 0: return False
        return True

    # ─────────────────────────────────────────
    # TABLE COLUMN OPERATIONS
    # ─────────────────────────────────────────

    def _exec_table_agg(self, parsed):
        """Aggregate a column in a table: sum, avg, min, max, count."""
        op   = parsed.data.get("op", "")
        name = parsed.data.get("name", "")
        col  = parsed.data.get("col", "")
        tbl  = self.memory.get_table(name)

        if tbl is None:
            print(f"[MLang] No table named \"{name}\".")
            return

        vals = []
        for row in tbl:
            if col in row:
                try:
                    vals.append(float(row[col]))
                except (ValueError, TypeError):
                    pass

        if not vals:
            print(f"[MLang] No numeric values in column \"{col}\" of \"{name}\".")
            return

        if op == "table_sum":
            result = sum(vals)
            print(f"[MLang] sum({col}) in \"{name}\" = {result}")
        elif op == "table_avg":
            result = round(sum(vals)/len(vals), 4)
            print(f"[MLang] average({col}) in \"{name}\" = {result}")
        elif op == "table_max":
            result = max(vals)
            print(f"[MLang] max({col}) in \"{name}\" = {result}")
        elif op == "table_min":
            result = min(vals)
            print(f"[MLang] min({col}) in \"{name}\" = {result}")
        elif op == "table_count":
            result = len(vals)
            print(f"[MLang] count({col}) in \"{name}\" = {result}")
        else:
            result = sum(vals)

        self.memory.set_variable("result", result)

    def _exec_sort_table_by(self, parsed):
        """Sort a table by a column."""
        name = parsed.data.get("name", "")
        key  = parsed.data.get("key", "")
        desc = parsed.data.get("descending", False)
        tbl  = self.memory.get_table(name)

        if tbl is None:
            print(f"[MLang] No table named \"{name}\".")
            return

        def sort_key(row):
            v = row.get(key, "")
            try: return (0, float(v))
            except (ValueError, TypeError): return (1, str(v))

        sorted_tbl = sorted(tbl, key=sort_key, reverse=desc)
        self.memory.set_table(name, sorted_tbl)
        direction = "↓ descending" if desc else "↑ ascending"
        print(f"[MLang] Sorted \"{name}\" by \"{key}\" {direction}:")
        self._exec_show_table(type('P', (), {'data': {'name': name}})())


    # ─────────────────────────────────────────
    # RANDOM OPERATIONS
    # ─────────────────────────────────────────

    def _exec_roll_dice(self, count=1):
        import random
        rolls = [random.randint(1, 6) for _ in range(count)]
        if count == 1:
            print(f"[MLang] 🎲 Rolled: {rolls[0]}")
        else:
            print(f"[MLang] 🎲 Rolled {count} dice: {rolls}  (total: {sum(rolls)})")
        self.memory.set_variable("result", rolls[0] if count == 1 else sum(rolls))

    def _exec_flip_coin(self):
        import random
        result = random.choice(["Heads", "Tails"])
        sym = "👑" if result == "Heads" else "🪙"
        print(f"[MLang] {sym} {result}!")
        self.memory.set_variable("result", result)

    def _exec_random_between(self, lo, hi):
        import random
        result = random.randint(int(lo), int(hi))
        print(f"[MLang] Random between {lo} and {hi}: {result}")
        self.memory.set_variable("result", result)

    def _exec_random_from(self, list_name):
        import random
        lst = self.memory.get_list(list_name)
        if not lst:
            print(f"[MLang] No list \"{list_name}\".")
            return
        result = random.choice(lst)
        print(f"[MLang] Random item from \"{list_name}\": {result}")
        self.memory.set_variable("result", result)

    # ─────────────────────────────────────────
    # DATE / TIME
    # ─────────────────────────────────────────

    def _exec_today_date(self):
        import datetime
        today = datetime.date.today()
        days = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
        day_name = days[today.weekday()]
        formatted = today.strftime("%B %d, %Y")
        print(f"[MLang] Today is {day_name}, {formatted}")
        self.memory.set_variable("today", str(today))
        self.memory.set_variable("result", str(today))

    def _exec_current_time(self):
        import datetime
        now = datetime.datetime.now()
        formatted = now.strftime("%H:%M:%S")
        print(f"[MLang] Current time: {formatted}")
        self.memory.set_variable("result", formatted)

    def _exec_current_year(self):
        import datetime
        now = datetime.datetime.now()
        print(f"[MLang] Current year: {now.year}, month: {now.month}")
        self.memory.set_variable("year", now.year)
        self.memory.set_variable("month", now.month)
        self.memory.set_variable("result", now.year)

    def _exec_now(self):
        import datetime
        now = datetime.datetime.now()
        formatted = now.strftime("%Y-%m-%d %H:%M:%S")
        print(f"[MLang] Now: {formatted}")
        self.memory.set_variable("result", formatted)

    # ─────────────────────────────────────────
    # TYPE CHECK
    # ─────────────────────────────────────────

    def _exec_type_of(self, arg):
        val = self.memory.get_variable(arg)
        if val is None:
            # Check lists and tables
            if self.memory.has_list(arg):
                print(f"[MLang] type(\"{arg}\") = list  ({len(self.memory.get_list(arg))} items)")
                return
            elif self.memory.has_table(arg):
                print(f"[MLang] type(\"{arg}\") = table  ({len(self.memory.get_table(arg))} rows)")
                return
            # Try as literal
            try:
                float(arg)
                print(f"[MLang] type of {arg} = number")
            except ValueError:
                print(f"[MLang] type of \"{arg}\" = string")
            return

        if isinstance(val, bool):
            t = "boolean"
        elif isinstance(val, int):
            t = "integer"
        elif isinstance(val, float):
            t = "float"
        elif isinstance(val, str):
            try:
                float(val)
                t = "number (stored as string)"
            except ValueError:
                t = "string"
        else:
            t = type(val).__name__

        print(f"[MLang] type(\"{arg}\") = {t}  (value: {val})")
        self.memory.set_variable("result", t)

    # ─────────────────────────────────────────
    # ROUND
    # ─────────────────────────────────────────

    def _exec_round_to(self, arg, decimals):
        val = self.memory.get_variable(arg)
        if val is None:
            val = self.memory.resolve(arg)
        if val is None:
            try:
                val = float(arg)
            except (ValueError, TypeError):
                print(f"[MLang] \"{arg}\" is not a number.")
                return
        try:
            result = round(float(val), int(decimals))
            if decimals == 0:
                result = int(result)
            print(f"[MLang] round({val}, {decimals}) = {result}")
            self.memory.set_variable("result", result)
            if self.memory.has_variable(arg):
                self.memory.set_variable(arg, result)
        except (ValueError, TypeError):
            print(f"[MLang] Cannot round \"{val}\".")

    # ─────────────────────────────────────────
    # STRING CONCAT
    # ─────────────────────────────────────────

    def _exec_concat(self, a, b):
        def resolve(s):
            v = self.memory.get_variable(s)
            return str(v) if v is not None else s
        result = resolve(a) + resolve(b)
        print(f"[MLang] concat(\"{a}\", \"{b}\") = \"{result}\"")
        self.memory.set_variable("result", result)


    # ─────────────────────────────────────────
    # STATISTICS
    # ─────────────────────────────────────────

    def _exec_stat_op(self, op: str, lst: list, extra=None):
        import math as _math
        n = len(lst)
        if n == 0:
            print(f"[MLang] List is empty — cannot compute {op}.")
            return None

        if op == "stdev":
            mean = sum(lst) / n
            variance = sum((x - mean) ** 2 for x in lst) / (n - 1) if n > 1 else 0
            result = round(_math.sqrt(variance), 6)
            print(f"[MLang] Standard deviation = {result}")

        elif op == "variance":
            mean = sum(lst) / n
            result = round(sum((x - mean) ** 2 for x in lst) / (n - 1) if n > 1 else 0, 6)
            print(f"[MLang] Variance = {result}")

        elif op == "median":
            s = sorted(lst)
            if n % 2 == 1:
                result = s[n // 2]
            else:
                result = (s[n // 2 - 1] + s[n // 2]) / 2
            print(f"[MLang] Median = {result}")

        elif op == "mode":
            from collections import Counter
            counts = Counter(lst)
            max_count = max(counts.values())
            modes = [k for k, v in counts.items() if v == max_count]
            result = modes[0] if len(modes) == 1 else modes
            print(f"[MLang] Mode = {result}  (appears {max_count}×)")

        elif op == "percentile":
            p = extra if extra is not None else 50
            s = sorted(lst)
            idx = (p / 100) * (n - 1)
            lo, hi = int(idx), min(int(idx) + 1, n - 1)
            result = round(s[lo] + (idx - lo) * (s[hi] - s[lo]), 6)
            print(f"[MLang] {p}th percentile = {result}")

        else:
            result = None

        if result is not None:
            self.memory.set_variable("result", result)
        return result

    # ─────────────────────────────────────────
    # STRING COUNT / ANALYSIS
    # ─────────────────────────────────────────

    def _exec_string_count(self, parsed):
        sub    = parsed.data.get("sub", "")
        target = parsed.data.get("target", "")
        substr = parsed.data.get("substr", "")

        val = self.memory.get_variable(target)
        s   = str(val) if val is not None else target

        VOWELS = set("aeiouAEIOU")
        if sub == "vowels":
            result = sum(1 for c in s if c in VOWELS)
            print(f"[MLang] Vowels in \"{s}\" = {result}")
        elif sub == "consonants":
            result = sum(1 for c in s if c.isalpha() and c not in VOWELS)
            print(f"[MLang] Consonants in \"{s}\" = {result}")
        elif sub == "digits":
            result = sum(1 for c in s if c.isdigit())
            print(f"[MLang] Digits in \"{s}\" = {result}")
        elif sub == "spaces":
            result = s.count(" ")
            print(f"[MLang] Spaces in \"{s}\" = {result}")
        elif sub in ("words", "word"):
            result = len(s.split())
            print(f"[MLang] Words in \"{s}\" = {result}")
        elif sub in ("characters", "letters", "chars"):
            result = len(s.replace(" ", "")) if sub == "letters" else len(s)
            print(f"[MLang] Characters in \"{s}\" = {result}")
        elif sub == "substring":
            import re as _re
            # Try whole-word count first, fall back to substring count
            word_count = len(_re.findall(r'\b' + _re.escape(substr) + r'\b', s))
            char_count = s.count(substr)
            result = word_count if word_count > 0 else char_count
            unit = "word" if word_count > 0 else "time"
            print(f'[MLang] "{substr}" appears {result}× in "{s[:40]}"')
        else:
            result = len(s)
            print(f"[MLang] Length of \"{s}\" = {result}")

        self.memory.set_variable("result", result)


    # ─────────────────────────────────────────
    # DELETE VARIABLE
    # ─────────────────────────────────────────
    def _exec_delete_var(self, parsed):
        name = parsed.data.get("name", "")
        if self.memory.has_variable(name):
            self.memory.delete_variable(name)
            print(f'[MLang] Deleted variable "{name}".')
        elif self.memory.has_list(name):
            del self.memory._lists[name]
            print(f'[MLang] Deleted list "{name}".')
        elif self.memory.has_table(name):
            del self.memory._tables[name]
            print(f'[MLang] Deleted table "{name}".')
        else:
            print(f'[MLang] "{name}" is not defined.')

    # ─────────────────────────────────────────
    # CREATE RANGE
    # ─────────────────────────────────────────
    def _exec_create_range(self, parsed):
        start = parsed.data["start"]
        end   = parsed.data["end"]
        step  = parsed.data["step"]
        name  = parsed.data["name"]
        items = []
        if step > 0:
            x = start
            while x <= end + 1e-9:
                items.append(int(x) if x == int(x) else x)
                x += step
        else:
            x = start
            while x >= end - 1e-9:
                items.append(int(x) if x == int(x) else x)
                x += step
        self.memory.set_list(name, items)
        print(f'[MLang] Range "{name}" = [{", ".join(str(x) for x in items[:10])}'
              f'{"…" if len(items)>10 else ""}]  ({len(items)} items)')

    # ─────────────────────────────────────────
    # TYPE CHECK
    # ─────────────────────────────────────────
    def _exec_type_check(self, parsed):
        var      = parsed.data.get("var", "")
        expected = parsed.data.get("expected", "")
        val = self.memory.get_variable(var)
        if val is None and self.memory.has_list(var):
            val_type = "list"
            result = expected in ("list",)
        elif val is None:
            val_type = "undefined"
            result = expected in ("defined", "set")
            result = False
        else:
            if isinstance(val, bool):
                val_type = "boolean"
            elif isinstance(val, (int, float)):
                val_type = "number"
            else:
                val_type = "string"
            result = (
                (expected in ("number", "integer", "float") and val_type == "number") or
                (expected in ("string", "text") and val_type == "string") or
                (expected in ("boolean", "bool") and val_type == "boolean") or
                (expected in ("defined", "set") and val is not None)
            )
        sym = "✓ YES" if result else "✗ NO"
        print(f'[MLang] Is "{var}" a {expected}? → {sym}  (actual: {val_type}={val})')
        self.memory.set_variable("result", result)

    # ─────────────────────────────────────────
    # FORMAT NUMBER
    # ─────────────────────────────────────────
    def _exec_format_number(self, parsed):
        target = parsed.data.get("target", "")
        fmt    = parsed.data.get("fmt", "")
        raw = self.memory.get_variable(target)
        if raw is None:
            try:
                raw = float(target)
            except (ValueError, TypeError):
                print(f'[MLang] Cannot format "{target}" — not a number.')
                return
        n = float(raw)
        if fmt == "currency":
            result = f"${n:,.2f}"
        elif fmt in ("percent", "percentage"):
            result = f"{n:.2%}"
        elif fmt == "scientific":
            result = f"{n:.4e}"
        elif fmt == "binary":
            result = bin(int(n))
        elif fmt == "hex":
            result = hex(int(n))
        elif fmt == "octal":
            result = oct(int(n))
        else:
            result = str(n)
        print(f'[MLang] format({n}, {fmt}) = {result}')
        self.memory.set_variable("result", result)


    # ─────────────────────────────────────────
    # TRY / CATCH
    # ─────────────────────────────────────────
    def _exec_try_catch(self, parsed):
        body    = parsed.data.get("body", "")
        handler = parsed.data.get("handler", "")
        try:
            import io, contextlib as _ctx
            buf = io.StringIO()
            with _ctx.redirect_stdout(buf):
                self.run(body)
            output = buf.getvalue().strip()
            if "Error" in output or "didn't understand" in output or "Cannot" in output:
                raise RuntimeError(output)
            print(output)
            print(f"[MLang] ✓ Completed: {body}")
        except Exception as exc:
            msg = str(exc).split(chr(10))[0][:80]
            print(f"[MLang] ⚠ Error caught: {msg}")
            inner = self.parser.parse(handler)
            self._dispatch(inner, handler)

    # ─────────────────────────────────────────
    # TABLE ROW ACCESS + GROUP BY
    # ─────────────────────────────────────────
    def _exec_table_row_get(self, parsed):
        tname = parsed.data["table"]
        col   = parsed.data["col"]
        idx   = parsed.data["idx"]
        tbl   = self.memory.get_table(tname)
        if not tbl:
            print(f'[MLang] No table "{tname}".')
            return
        row = tbl[idx] if -len(tbl) <= idx < len(tbl) else None
        if row is None:
            print(f'[MLang] Row index {idx} out of range (table has {len(tbl)} rows).')
            return
        val = row.get(col)
        print(f'[MLang] {tname}[{idx}].{col} = {val}')
        self.memory.set_variable("result", val)

    def _exec_table_lookup(self, parsed):
        tname   = parsed.data["table"]
        col     = parsed.data["col"]
        key_col = parsed.data["key_col"]
        key_val = str(parsed.data["key_val"]).lower()
        tbl     = self.memory.get_table(tname)
        if not tbl:
            print(f'[MLang] No table "{tname}".')
            return
        matches = [r for r in tbl if str(r.get(key_col,"")).lower() == key_val]
        if not matches:
            print(f'[MLang] No row where {key_col} = "{key_val}" in "{tname}".')
            return
        results = [str(r.get(col, "—")) for r in matches]
        if len(results) == 1:
            print(f'[MLang] {col} where {key_col}={key_val} in "{tname}" = {results[0]}')
            self.memory.set_variable("result", matches[0].get(col))
        else:
            print(f'[MLang] {col} where {key_col}={key_val} in "{tname}" = {results}')
            self.memory.set_variable("result", results)

    def _exec_table_group_by(self, parsed):
        tname = parsed.data["table"]
        col   = parsed.data["col"]
        tbl   = self.memory.get_table(tname)
        if not tbl:
            print(f'[MLang] No table "{tname}".')
            return
        groups = {}
        for row in tbl:
            key = str(row.get(col, "—"))
            groups.setdefault(key, []).append(row)
        print(f'[MLang] Grouped "{tname}" by "{col}": {len(groups)} groups')
        for key, rows in sorted(groups.items()):
            print(f'  {key}: {len(rows)} row(s)')
        # Store each group as a sub-table
        for key, rows in groups.items():
            safe_key = key.replace(" ", "_")
            self.memory.set_table(f"{tname}_{col}_{safe_key}", rows)
        self.memory.set_variable("result", len(groups))

    # ─────────────────────────────────────────
    # CONDITIONAL NUMBER LISTS
    # ─────────────────────────────────────────
    def _exec_number_list(self, parsed):
        kind  = parsed.data["kind"]   # "even" or "odd"
        start = parsed.data["start"]
        end   = parsed.data["end"]
        items = [n for n in range(start, end+1) if (n % 2 == 0) == (kind == "even")]
        name  = f"{kind}_numbers"
        self.memory.set_list(name, items)
        print(f'[MLang] {kind.capitalize()} numbers {start}–{end}: {items}')
        print(f'         Saved as "{name}" ({len(items)} items)')

    def _exec_multiples(self, parsed):
        n     = parsed.data["n"]
        limit = parsed.data["limit"]
        items = list(range(n, limit+1, n))
        name  = f"multiples_of_{n}"
        self.memory.set_list(name, items)
        print(f'[MLang] Multiples of {n} up to {limit}: {items}')
        print(f'         Saved as "{name}" ({len(items)} items)')

    # ─────────────────────────────────────────
    # PRIME SIEVE
    # ─────────────────────────────────────────
    def _exec_prime_sieve(self, parsed):
        limit = parsed.data["limit"]
        sieve = [True] * (limit + 1)
        sieve[0] = sieve[1] = False
        for i in range(2, int(limit**0.5)+1):
            if sieve[i]:
                for j in range(i*i, limit+1, i):
                    sieve[j] = False
        primes = [i for i, v in enumerate(sieve) if v]
        self.memory.set_list("primes", primes)
        print(f'[MLang] Primes up to {limit}: {primes[:12]}{"…" if len(primes)>12 else ""}')
        print(f'         {len(primes)} primes found. Saved as "primes".')
        self.memory.set_variable("result", len(primes))

    # ─────────────────────────────────────────
    # FIBONACCI SEQUENCE
    # ─────────────────────────────────────────
    def _exec_fib_sequence(self, parsed):
        limit = parsed.data["limit"]
        fibs = []
        a, b = 0, 1
        while a <= limit:
            fibs.append(a)
            a, b = b, a + b
        self.memory.set_list("fibonacci", fibs)
        print(f'[MLang] Fibonacci up to {limit}: {fibs}')
        print(f'         {len(fibs)} terms. Saved as "fibonacci".')

    # ─────────────────────────────────────────
    # RUNNING TOTAL / CUMULATIVE SUM
    # ─────────────────────────────────────────
    def _exec_running_total(self, parsed):
        name = parsed.data["name"]
        lst  = self.memory.get_list(name)
        if not lst:
            print(f'[MLang] No list "{name}".')
            return
        running = []
        total = 0
        for x in lst:
            total += float(x)
            running.append(round(total, 10) if total != int(total) else int(total))
        result_name = f"{name}_cumulative"
        self.memory.set_list(result_name, running)
        print(f'[MLang] Cumulative sum of "{name}":', running)
        print(f'         Saved as "{result_name}". Final total: {running[-1]}')
        self.memory.set_variable("result", running[-1])

    # ─────────────────────────────────────────
    # PERCENTAGE CHANGE
    # ─────────────────────────────────────────
    def _exec_pct_change(self, parsed):
        old_v = parsed.data["old"]
        new_v = parsed.data["new"]
        if old_v == 0:
            print(f'[MLang] Cannot compute percentage change from 0.')
            return
        change = (new_v - old_v) / old_v * 100
        direction = "↑ increase" if change > 0 else "↓ decrease"
        print(f'[MLang] {old_v} → {new_v}: {abs(change):.2f}% {direction}')
        self.memory.set_variable("result", round(change, 4))

    # ─────────────────────────────────────────
    # STRING PADDING
    # ─────────────────────────────────────────
    def _exec_str_pad(self, parsed):
        target = parsed.data["target"]
        width  = parsed.data["width"]
        raw_char = parsed.data.get("char", " ") or " "
        # "zeros" -> "0", "spaces" -> " ", "dashes" -> "-"
        word_map = {"zeros": "0", "zero": "0", "spaces": " ", "space": " ",
                    "dashes": "-", "dash": "-", "dots": ".", "dot": ".",
                    "stars": "*", "star": "*", "x": "x"}
        char = word_map.get(raw_char.strip().lower(), raw_char.strip()[0] if raw_char.strip() else " ")
        align  = parsed.data.get("align", "right")  # left = ljust, right = rjust
        val    = str(self.memory.get_variable(target) or target)
        # "left pad" means characters go on the LEFT -> rjust
        # "right pad" / plain "pad" means characters go on the RIGHT -> ljust  
        if align == "left":
            result = val.rjust(width, char)
        else:
            result = val.ljust(width, char)
        print(f'[MLang] pad("{val}", {width}, "{char}") = "{result}"')
        self.memory.set_variable("result", result)

    # ─────────────────────────────────────────
    # PARSE NUMBER
    # ─────────────────────────────────────────
    def _exec_parse_number(self, parsed):
        kind   = parsed.data["kind"]
        source = str(parsed.data["source"])
        import re as _re
        nums = _re.findall(r'[-]?\d+\.?\d*', source)
        if not nums:
            print(f'[MLang] No number found in "{source}".')
            return
        raw = nums[0]
        result = int(float(raw)) if kind == "int" else float(raw)
        print(f'[MLang] parse_{kind}("{source}") = {result}')
        self.memory.set_variable("result", result)

    # ─────────────────────────────────────────
    # DATE OPERATIONS
    # ─────────────────────────────────────────
    def _exec_date_diff(self, parsed):
        from datetime import date as _date
        d1 = _date.fromisoformat(parsed.data["d1"])
        d2 = _date.fromisoformat(parsed.data["d2"])
        unit = parsed.data.get("unit", "days")
        delta = (d2 - d1).days
        if unit == "weeks":
            result = round(delta / 7, 2)
            print(f'[MLang] {d1} → {d2}: {result} weeks ({delta} days)')
        elif unit == "months":
            result = round(delta / 30.44, 2)
            print(f'[MLang] {d1} → {d2}: {result} months ({delta} days)')
        elif unit == "years":
            result = round(delta / 365.25, 2)
            print(f'[MLang] {d1} → {d2}: {result} years ({delta} days)')
        else:
            result = delta
            print(f'[MLang] {d1} → {d2}: {delta} days')
        self.memory.set_variable("result", result)

    def _exec_today(self, parsed):
        from datetime import date as _date
        today = str(_date.today())
        print(f'[MLang] Today: {today}')
        self.memory.set_variable("today", today)
        self.memory.set_variable("result", today)

    def _exec_date_add(self, parsed):
        from datetime import date as _date, timedelta as _td
        n    = parsed.data["n"]
        base = parsed.data["date"]
        if base == "today":
            base_date = _date.today()
        else:
            base_date = _date.fromisoformat(base)
        result = str(base_date + _td(days=n))
        print(f'[MLang] {base} + {n} days = {result}')
        self.memory.set_variable("result", result)

    # ─────────────────────────────────────────
    # CREATE RECORD (named object)
    # ─────────────────────────────────────────
    def _exec_create_record(self, parsed):
        name   = parsed.data["name"]
        data   = parsed.data["data"]
        # Store as a single-row table
        if not self.memory.has_table(name):
            self.memory.set_table(name, [])
        self.memory.get_table(name)  # ensure it exists
        self.memory.set_table(name, [data])
        print(f'[MLang] Record "{name}" created:')
        for k, v in data.items():
            print(f'  {k}: {v}')
        self.memory.set_variable("result", name)

    # ─────────────────────────────────────────
    # DOT METHOD CALL: scores.sort()
    # ─────────────────────────────────────────
    def _exec_dot_method(self, parsed):
        target = parsed.data["target"]
        method = parsed.data["method"]
        lst    = self.memory.get_list(target)
        if lst is None:
            print(f'[MLang] No list "{target}".')
            return
        if method in ("sort",):
            result = sorted(lst)
            self.memory.set_list(target, result)
            print(f'[MLang] {target}.sort() = {result}')
        elif method == "reverse":
            result = list(reversed(lst))
            self.memory.set_list(target, result)
            print(f'[MLang] {target}.reverse() = {result}')
        elif method == "shuffle":
            import random
            result = lst[:]
            random.shuffle(result)
            self.memory.set_list(target, result)
            print(f'[MLang] {target}.shuffle() = {result}')
        elif method in ("length", "count"):
            result = len(lst)
            print(f'[MLang] {target}.{method}() = {result}')
            self.memory.set_variable("result", result)
        elif method == "sum":
            result = sum(float(x) for x in lst)
            print(f'[MLang] {target}.sum() = {result}')
            self.memory.set_variable("result", result)
        elif method in ("average", "avg"):
            result = sum(float(x) for x in lst) / len(lst) if lst else 0
            result = round(result, 6)
            print(f'[MLang] {target}.avg() = {result}')
            self.memory.set_variable("result", result)
        elif method == "min":
            result = min(lst)
            print(f'[MLang] {target}.min() = {result}')
            self.memory.set_variable("result", result)
        elif method == "max":
            result = max(lst)
            print(f'[MLang] {target}.max() = {result}')
            self.memory.set_variable("result", result)
        elif method in ("unique", "dedup"):
            seen = set(); result = []
            for x in lst:
                if x not in seen: seen.add(x); result.append(x)
            self.memory.set_list(target, result)
            print(f'[MLang] {target}.unique() = {result}')

# ─────────────────────────────────────────────────────────────────────────────
# EXECUTOR PATCH — Use steps.py (Phase 6) before stepwise.py
# ─────────────────────────────────────────────────────────────────────────────

_orig_Executor_run = Executor.run

def _patched_run(self, code: str):
    text = code.strip()
    # Try new steps.py first (better step-by-step logic)
    try:
        from language.steps import solve_steps
        r = solve_steps(text)
        if r:
            print(f"[MLang] {r}")
            self.memory.set_variable("result", r)
            return
    except Exception:
        pass
    return _orig_Executor_run(self, code)

Executor.run = _patched_run

