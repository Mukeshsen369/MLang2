# mlang/parser/parser.py — MLang v3
# Universal natural language parser. Handles all domains, programming patterns,
# lists, tables, pipelines, functions, loops, math, knowledge queries, and more.

import re
from memory.memory import Memory


class Intent:
    # Core
    SET_VARIABLE    = "SET_VARIABLE"
    GET_VARIABLE    = "GET_VARIABLE"
    DELETE_VARIABLE = "DELETE_VARIABLE"
    ARITHMETIC      = "ARITHMETIC"
    EXPR_EVALUATE   = "EXPR_EVALUATE"    # compute sin(30) + pi

    # Control flow
    CONDITION       = "CONDITION"
    NESTED_COND     = "NESTED_COND"
    WHILE_LOOP      = "WHILE_LOOP"
    FOR_LOOP        = "FOR_LOOP"         # for i from 1 to 10
    FOREACH_LOOP    = "FOREACH_LOOP"     # for each item in scores
    LOOP            = "LOOP"             # repeat N times

    # Functions
    DEFINE_FUNCTION  = "DEFINE_FUNCTION"
    CALL_FUNCTION    = "CALL_FUNCTION"
    RETURN_VALUE     = "RETURN_VALUE"    # return x * 2
    DEFINE          = "DEFINE"           # define keyword as: instruction
    RUN_DEFINITION  = "RUN_DEFINITION"

    # Lists & Tables
    CREATE_LIST     = "CREATE_LIST"      # create list scores = 10, 20, 30
    APPEND_LIST     = "APPEND_LIST"
    PREPEND_LIST    = "PREPEND_LIST"
    REMOVE_LIST     = "REMOVE_LIST"
    GET_LIST_ITEM   = "GET_LIST_ITEM"    # get item 2 from scores
    SET_LIST_ITEM   = "SET_LIST_ITEM"
    LIST_OP         = "LIST_OP"          # sort, reverse, filter, map, reduce
    CREATE_TABLE    = "CREATE_TABLE"
    ADD_ROW         = "ADD_ROW"
    QUERY_TABLE     = "QUERY_TABLE"
    SHOW_TABLE      = "SHOW_TABLE"
    SHOW_LIST       = "SHOW_LIST"

    # Pipeline
    PIPELINE        = "PIPELINE"         # take scores, filter > 50, sort, print top 3

    # Domain operations (stdlib)
    DOMAIN_CALL     = "DOMAIN_CALL"      # factorial of 5 / sin of 30

    # Knowledge & explanation
    KNOWLEDGE_QUERY = "KNOWLEDGE_QUERY"  # what is gravity? who discovered DNA?
    EXPLAIN_LAST    = "EXPLAIN_LAST"
    HELP            = "HELP"

    # Actions
    PRINT           = "PRINT"
    PRINT_EXPR      = "PRINT_EXPR"       # print the result / show scores
    SHOW_MEMORY     = "SHOW_MEMORY"
    CLEAR_MEMORY    = "CLEAR_MEMORY"

    # Multi-line programs
    PROGRAM         = "PROGRAM"          # multiple instructions separated by ; or newline

    # Rules & Events
    DEFINE_RULE     = "DEFINE_RULE"      # whenever temperature changes, if > 30, turn on fan
    DEFINE_EVENT    = "DEFINE_EVENT"     # when score exceeds 100, run celebration
    REMOVE_RULE     = "REMOVE_RULE"      # remove rule hot_alert
    REMOVE_EVENT    = "REMOVE_EVENT"
    LIST_RULES      = "LIST_RULES"       # show rules / show events
    LIST_EVENTS     = "LIST_EVENTS"

    # File I/O
    FILE_READ       = "FILE_READ"        # read grades from grades.csv
    FILE_WRITE      = "FILE_WRITE"       # save employees to report.json
    FILE_APPEND     = "FILE_APPEND"      # append result to log.txt
    FILE_LIST       = "FILE_LIST"        # show files
    FILE_DELETE     = "FILE_DELETE"      # delete grades.csv

    UNKNOWN         = "UNKNOWN"


class ParsedIntent:
    def __init__(self, intent_type: str, data: dict = None):
        self.intent_type = intent_type
        self.data = data or {}

    def __repr__(self):
        return f"ParsedIntent({self.intent_type}, {self.data})"

    def __bool__(self):
        return self.intent_type != Intent.UNKNOWN


# ─────────────────────────────────────────
# KEYWORD BANKS
# ─────────────────────────────────────────

SHOW_MEMORY_PHRASES = [
    "show all", "show memory", "show everything", "what do you know",
    "list all variables", "show variables", "show state", "show all variables",
    "what have you stored", "memory dump", "show definitions", "show functions",
    "what's in memory", "what is in memory",
]

CLEAR_MEMORY_PHRASES = [
    "forget everything", "clear memory", "reset", "start over", "wipe memory",
    "delete everything", "clear everything", "forget all", "start fresh",
    "erase everything", "wipe everything", "clear all",
]

EXPLAIN_PHRASES = [
    "why did you do that", "explain that", "explain last", "what did you just do",
    "why did that happen", "explain what happened", "what happened",
    "how did you decide", "walk me through that", "why did the", "why was",
    "how come", "explain your reasoning", "trace that", "show trace",
]

HELP_PHRASES = [
    "help", "what can you do", "what commands", "what syntax",
    "show examples", "how do i", "show me what you can do", "tutorial",
    "what operations", "what functions do you know",
]

TURN_ON_WORDS  = ["turn on", "switch on", "enable", "activate", "power on", "start"]
TURN_OFF_WORDS = ["turn off", "switch off", "disable", "deactivate", "power off", "stop"]

COMPARISON_MAP = {
    "is above": ">", "is greater than": ">", "is more than": ">",
    "is bigger than": ">", "is higher than": ">", "greater than": ">",
    "exceeds": ">", "is over": ">", "goes above": ">", "goes over": ">", "> ": ">", ">": ">",
    "is below": "<", "is less than": "<", "is smaller than": "<",
    "is lower than": "<", "less than": "<", "under": "<",
    "goes below": "<", "goes under": "<", "falls below": "<", "drops below": "<",
    "< ": "<", "<": "<",
    "hits": "==", "reaches": "==", "becomes": "==",
    "is at least": ">=", "is greater than or equal to": ">=",
    "is no less than": ">=", ">= ": ">=", ">=": ">=",
    "is at most": "<=", "is less than or equal to": "<=",
    "is no more than": "<=", "<= ": "<=", "<=": "<=",
    "is equal to": "==", "equals": "==", "is exactly": "==",
    "is the same as": "==", "== ": "==", "==": "==", " is ": "==",
    "is not equal to": "!=", "is not": "!=", "does not equal": "!=",
    "is different from": "!=", "!= ": "!=", "!=": "!=",
}

ARITHMETIC_MAP = {
    r"increase\b.+?by": "+",
    r"add\b.+?to": "+",
    r"plus": "+",
    r"decrease\b.+?by": "-",
    r"subtract\b.+?from": "-",
    r"minus": "-",
    r"multiply\b.+?by": "*",
    r"times": "*",
    r"divide\b.+?by": "/",
    r"divided by": "/",
}

LIST_SORT_WORDS    = ["sort", "order", "arrange"]
LIST_REVERSE_WORDS = ["reverse"]
LIST_FILTER_WORDS  = ["filter", "where", "keep only", "find in", "select"]
LIST_MAP_WORDS     = ["map", "transform", "apply", "for each element"]
LIST_REDUCE_WORDS  = ["reduce", "fold", "accumulate"]
LIST_SUM_WORDS     = ["sum of", "total of", "add up"]
LIST_MIN_WORDS     = ["minimum of", "min of", "smallest in", "lowest in"]
LIST_MAX_WORDS     = ["maximum of", "max of", "largest in", "biggest in", "highest in"]
LIST_AVG_WORDS     = ["average of", "mean of", "avg of"]
LIST_COUNT_WORDS   = ["count of", "length of", "size of", "how many in", "how many items in"]

PERCENT_PATTERN = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:percent|%|per cent)\s+of\s+(\d+(?:\.\d+)?)"
)

DOMAIN_TRIGGERS = [
    "factorial", "fibonacci", "fib", "sqrt", "square root", "sin", "cos", "tan",
    "log", "ln", "exp", "prime", "gcd", "lcm", "combinations", "permutations",
    "celsius to fahrenheit", "fahrenheit to celsius", "km to miles", "miles to km",
    "kg to", "lbs to", "convert", "bmi", "compound interest", "simple interest",
    "circle area", "sphere volume", "triangle area", "rectangle area", "cylinder",
    "standard deviation", "variance", "median", "mode", "percentile",
    "force", "energy", "momentum", "velocity", "acceleration", "pressure",
    "gravitational", "kinetic energy", "potential energy",
    "moles", "molarity", "ph of", "half life",
    "today", "current date", "current time", "day of week",
    "reverse", "palindrome", "uppercase", "lowercase", "word count",
    "random", "roll dice", "flip coin",
    "binary", "hex", "octal", "to base",
    "compound amount", "future value", "present value", "roi",
    "profit margin", "break even", "emi", "loan payment",
]

KNOWLEDGE_TRIGGERS = [
    "what is", "who is", "who was", "what are", "what was",
    "tell me about", "explain", "define", "describe",
    "when was", "when did", "how does", "how do", "why does",
    "where is", "where was", "what does", "which",
    "how many", "how much", "give me a fact",
]


class Parser:
    def __init__(self, memory: Memory):
        self.memory = memory

    def parse(self, text: str) -> ParsedIntent:
        if not text or not text.strip():
            return ParsedIntent(Intent.UNKNOWN, {"original": text})

        original = text.strip()
        cleaned  = original.lower().strip().rstrip("?.!")

        # Priority dispatch — order matters
        result = (
            self._try_program(original)             or   # multi-line first
            self._try_show_memory(cleaned)          or
            self._try_clear_memory(cleaned)         or
            self._try_explain(cleaned)              or
            self._try_help(cleaned)                 or
            self._try_return_value(cleaned, original) or
            self._try_define_function(cleaned, original) or
            self._try_call_function(cleaned)        or
            self._try_pipeline(cleaned)             or
            self._try_while_loop(cleaned)           or
            self._try_for_loop(cleaned)             or
            self._try_foreach_loop(cleaned)         or
            self._try_loop(cleaned)                 or
            self._try_try_catch(cleaned)            or
            self._try_delete_variable(cleaned)      or
            self._try_range(cleaned)                or
            self._try_string_operations(cleaned)    or
            self._try_list_operations(cleaned)      or
            self._try_table_operations(cleaned)     or
            self._try_create_list(cleaned, original) or   # comprehension BEFORE set_variable
            self._try_set_variable(cleaned, original) or   # after structured data
            self._try_knowledge_query(cleaned, original) or  # BEFORE domain_call for "what is X"
            self._try_file_operations(cleaned)      or
            self._try_rules_events(cleaned)         or   # BEFORE condition — "when" is event, not if
            self._try_nested_condition(cleaned)     or
            self._try_condition(cleaned)            or
            self._try_domain_call(cleaned)          or
            self._try_arithmetic(cleaned)           or
            self._try_define(cleaned, original)     or
            self._try_run_definition(cleaned)       or
            self._try_standalone_action(cleaned)    or
            self._try_get_variable(cleaned)         or
            self._try_print(cleaned)                or
            ParsedIntent(Intent.UNKNOWN, {"original": original})
        )
        return result

    # ─────────────────────────────────────────
    # SHOW / CLEAR / EXPLAIN / HELP
    # ─────────────────────────────────────────

    def _try_show_memory(self, text):
        for p in SHOW_MEMORY_PHRASES:
            if text == p or text.startswith(p):
                return ParsedIntent(Intent.SHOW_MEMORY)
        return None

    def _try_clear_memory(self, text):
        for p in CLEAR_MEMORY_PHRASES:
            if text == p or text.startswith(p):
                return ParsedIntent(Intent.CLEAR_MEMORY)
        return None

    def _try_explain(self, text):
        for p in EXPLAIN_PHRASES:
            if text.startswith(p) or p in text:
                return ParsedIntent(Intent.EXPLAIN_LAST)
        return None

    def _try_help(self, text):
        for p in HELP_PHRASES:
            if text.startswith(p) or text == p:
                return ParsedIntent(Intent.HELP)
        return None

    # ─────────────────────────────────────────
    # RETURN VALUE
    # ─────────────────────────────────────────

    def _try_return_value(self, text, original):
        if text.startswith("return "):
            expr = text[7:].strip()
            return ParsedIntent(Intent.RETURN_VALUE, {"expr": expr})
        if text.startswith("output ") or text.startswith("yield "):
            expr = text.split(" ", 1)[1].strip()
            return ParsedIntent(Intent.RETURN_VALUE, {"expr": expr})
        return None

    # ─────────────────────────────────────────
    # DEFINE FUNCTION
    # ─────────────────────────────────────────

    def _try_define_function(self, text, original):
        # "define name(param1, param2) as: body"
        m = re.match(r"define (\w+)\(([^)]*)\) as[:\-]?\s*(.+)", text)
        if m:
            name   = m.group(1)
            params = [p.strip() for p in m.group(2).split(",") if p.strip()]
            body   = m.group(3).strip()
            return ParsedIntent(Intent.DEFINE_FUNCTION, {"name": name, "params": params, "body": body})

        # "define name with param1 and param2 as: body"
        m = re.match(r"define (\w+) with (.+?) as[:\-]?\s*(.+)", text)
        if m:
            params = [p.strip() for p in re.split(r",\s*|\s+and\s+", m.group(2)) if re.match(r"^\w+$", p.strip())]
            if params:
                return ParsedIntent(Intent.DEFINE_FUNCTION, {
                    "name": m.group(1), "params": params, "body": m.group(3).strip()
                })

        # "define name taking param as: body"
        m = re.match(r"define (\w+) taking (.+?) as[:\-]?\s*(.+)", text)
        if m:
            params = [p.strip() for p in re.split(r",\s*|\s+and\s+", m.group(2)) if re.match(r"^\w+$", p.strip())]
            if params:
                return ParsedIntent(Intent.DEFINE_FUNCTION, {
                    "name": m.group(1), "params": params, "body": m.group(3).strip()
                })

        return None

    # ─────────────────────────────────────────
    # CALL FUNCTION
    # ─────────────────────────────────────────

    def _try_call_function(self, text):
        # "name(arg1, arg2)"
        m = re.match(r"(\w+)\(([^)]*)\)", text)
        if m:
            name = m.group(1)
            if self.memory.has_function(name):
                raw = m.group(2).strip()
                args = [self._to_val(a.strip()) for a in raw.split(",")] if raw else []
                return ParsedIntent(Intent.CALL_FUNCTION, {"name": name, "args": args})

        # "run/call name with ..."
        m = re.match(r"(?:run|call|execute|use|apply) (\w+)(?: with | where |$)(.*)", text)
        if m:
            name    = m.group(1)
            arg_str = m.group(2).strip()
            if self.memory.has_function(name):
                kw = re.findall(r"(\w+)\s*(?:is|=)\s*([\-]?\w+(?:\.\d+)?)", arg_str)
                if kw:
                    kwargs = {k: self._to_val(v) for k, v in kw}
                    return ParsedIntent(Intent.CALL_FUNCTION, {"name": name, "kwargs": kwargs})
                vals = re.findall(r"[\-]?\d+\.?\d*", arg_str)
                if vals:
                    return ParsedIntent(Intent.CALL_FUNCTION, {"name": name, "args": [self._to_val(v) for v in vals]})
                if not arg_str:
                    return ParsedIntent(Intent.CALL_FUNCTION, {"name": name, "args": []})

        # bare "name val" — single param shorthand
        m = re.match(r"(\w+)\s+([\-]?\d+\.?\d*)$", text)
        if m:
            name = m.group(1)
            if self.memory.has_function(name):
                return ParsedIntent(Intent.CALL_FUNCTION, {"name": name, "args": [self._to_val(m.group(2))]})

        return None

    # ─────────────────────────────────────────
    # PIPELINE
    # "take scores, sort it, filter > 50, show top 3"
    # "scores | filter > 50 | sort | top 5"
    # ─────────────────────────────────────────

    def _try_pipeline(self, text):
        # Pipe-separated
        if " | " in text or " then " in text.lower():
            sep = " | " if " | " in text else " then "
            parts = [p.strip() for p in text.split(sep)]
            if len(parts) >= 2:
                return ParsedIntent(Intent.PIPELINE, {"steps": parts})

        # "take X, ..."
        m = re.match(r"take (\w+),\s*(.+)", text)
        if m:
            source = m.group(1)
            if self.memory.has_list(source) or self.memory.has_table(source):
                rest_parts = [p.strip() for p in m.group(2).split(",")]
                steps = [f"take {source}"] + rest_parts
                return ParsedIntent(Intent.PIPELINE, {"steps": steps})

        return None

    # ─────────────────────────────────────────
    # LOOPS
    # ─────────────────────────────────────────

    def _try_while_loop(self, text):
        for trigger in ["while ", "until ", "as long as ", "keep doing "]:
            if text.startswith(trigger):
                rest = text[len(trigger):]
                # split on comma or ", do " or ", then "
                for sep in [", do ", ", then ", ", "]:
                    if sep in rest:
                        cond_text, action_text = rest.split(sep, 1)
                        cond = self._parse_condition(cond_text.strip())
                        if cond:
                            return ParsedIntent(Intent.WHILE_LOOP, {
                                "condition": cond,
                                "instruction": action_text.strip(),
                                "is_until": trigger.startswith("until"),
                                "max_iterations": 10000,
                                "trigger": trigger.strip(),
                            })
        return None

    def _try_for_loop(self, text):
        # "for i from 1 to 10, do: instruction"
        # "loop x from 0 to 100 step 5"
        m = re.match(r"(?:for|loop) (\w+) from ([\-]?\d+\.?\d*) to ([\-]?\d+\.?\d*)(?:\s+(?:step|by)\s+([\-]?\d+\.?\d*))?,?\s*(?:do\s*:?\s*)?(.+)?", text)
        if m:
            var   = m.group(1)
            start = self._to_num(m.group(2))
            end   = self._to_num(m.group(3))
            step  = self._to_num(m.group(4)) if m.group(4) else (1 if start <= end else -1)
            body  = m.group(5).strip() if m.group(5) else None
            return ParsedIntent(Intent.FOR_LOOP, {
                "var": var, "start": start, "end": end, "step": step, "body": body
            })

        # "count from 1 to 10"
        m = re.match(r"count from (\d+) to (\d+)", text)
        if m:
            return ParsedIntent(Intent.FOR_LOOP, {
                "var": "i", "start": int(m.group(1)), "end": int(m.group(2)), "step": 1, "body": "print i"
            })

        return None

    def _try_foreach_loop(self, text):
        # "for each item in scores, do: print item"
        # "for every element in mylist: square it and add to results"
        m = re.match(r"for (?:each|every) (\w+) in (\w+),?\s*(?:do\s*:?\s*)?(.+)?", text)
        if m:
            var   = m.group(1)
            lst   = m.group(2)
            body  = m.group(3).strip() if m.group(3) else None
            return ParsedIntent(Intent.FOREACH_LOOP, {"var": var, "list": lst, "body": body})

        # "repeat for each item in scores"
        m = re.match(r"(?:repeat |iterate |go through ).*?(?:each|every) (\w+) in (\w+)", text)
        if m:
            return ParsedIntent(Intent.FOREACH_LOOP, {"var": m.group(1), "list": m.group(2), "body": None})

        return None

    def _try_loop(self, text):
        # "repeat 5 times: instruction"
        # "do this 10 times: instruction"
        m = re.match(r"(?:repeat|do)(?: the following| this| it|)\s+(\d+)\s+times?(?:[:\-,]\s*(.+))?", text)
        if m:
            count = int(m.group(1))
            body  = m.group(2).strip() if m.group(2) else "__last__"
            return ParsedIntent(Intent.LOOP, {"count": count, "instruction": body})

        m = re.match(r"(\d+)\s+times?(?:[:\-,]\s*(.+))?$", text)
        if m:
            count = int(m.group(1))
            body  = m.group(2).strip() if m.group(2) else "__last__"
            return ParsedIntent(Intent.LOOP, {"count": count, "instruction": body})

        return None

    # ─────────────────────────────────────────
    # LIST OPERATIONS
    # ─────────────────────────────────────────

    def _try_string_operations(self, text):
        """Parse string-focused operations."""
        # "reverse the word/string/text X" / "reverse hello"
        m = re.match(r"reverse (?:the )?(?:word|string|text|phrase)? ?(.+)", text)
        if m:
            target = m.group(1).strip().strip('"').strip("'")
            return ParsedIntent(Intent.DOMAIN_CALL, {
                "op": "string_op", "sub": "reverse", "target": target, "raw": text})

        # "uppercase/lowercase/title case of/for X"
        for op in ["uppercase", "lowercase", "upper", "lower", "title case", "capitalize"]:
            if text.startswith(op + " ") or text.startswith(op + " of ") or f" {op} of " in text:
                target = re.sub(rf"^{op}(?: of| the)? ?", "", text).strip().strip('"').strip("'")
                return ParsedIntent(Intent.DOMAIN_CALL, {
                    "op": "string_op", "sub": op.replace(" ", "_"), "target": target, "raw": text})

        # "length of X" / "how long is X" / "count characters in X"
        m = re.match(r"(?:length of|how long is|character count of|count characters in|len of) (.+)", text)
        if m:
            target = m.group(1).strip().strip('"').strip("'")
            return ParsedIntent(Intent.DOMAIN_CALL, {
                "op": "string_op", "sub": "length", "target": target, "raw": text})

        # "word count of X" / "count words in X"
        m = re.match(r"(?:word count of|count words in|words in) (.+)", text)
        if m:
            target = m.group(1).strip().strip('"').strip("'")
            return ParsedIntent(Intent.DOMAIN_CALL, {
                "op": "string_op", "sub": "word_count", "target": target, "raw": text})

        # "split X by Y" / "split X on Y"
        m = re.match(r"split (.+?) (?:by|on|at|using) (.+)", text)
        if m:
            s = m.group(1).strip().strip('"').strip("'")
            sep = m.group(2).strip().strip('"').strip("'")
            if sep == "space": sep = " "
            if sep == "comma": sep = ","
            return ParsedIntent(Intent.DOMAIN_CALL, {
                "op": "string_op", "sub": "split", "target": s, "sep": sep, "raw": text})

        # "does X contain Y" / "X contains Y"
        m = re.match(r"(?:does )?(.+?) contains? (.+)", text)
        if m:
            s = m.group(1).strip().strip('"').strip("'")
            sub = m.group(2).strip().strip('"').strip("'")
            return ParsedIntent(Intent.DOMAIN_CALL, {
                "op": "string_op", "sub": "contains", "target": s, "sub2": sub, "raw": text})

        # "is X a palindrome" / "palindrome check X"
        m = re.match(r"is (.+?) (?:a )?palindrome", text)
        if m:
            return ParsedIntent(Intent.DOMAIN_CALL, {
                "op": "string_op", "sub": "palindrome", "target": m.group(1).strip(), "raw": text})

        # "is X prime" / "is N even/odd/divisible by Y"
        m = re.match(r"is ([-]?\d+\.?\d*) (prime|even|odd|perfect|divisible by \d+)", text)
        if m:
            n = float(m.group(1))
            check = m.group(2)
            return ParsedIntent(Intent.DOMAIN_CALL, {
                "op": "number_check", "n": n, "check": check, "raw": text})

        # "find X in Y" / "search for X in Y"
        m = re.match(r"(?:find|search for|locate) (.+?) in (.+)", text)
        if m:
            return ParsedIntent(Intent.DOMAIN_CALL, {
                "op": "string_op", "sub": "find",
                "target": m.group(2).strip().strip('"'),
                "needle": m.group(1).strip().strip('"'), "raw": text})

        # "replace X with Y in Z"
        m = re.match(r"replace (.+?) with (.+?) in (.+)", text)
        if m:
            return ParsedIntent(Intent.DOMAIN_CALL, {
                "op": "string_op", "sub": "replace",
                "needle": m.group(1).strip().strip('"'),
                "replacement": m.group(2).strip().strip('"'),
                "target": m.group(3).strip().strip('"'), "raw": text})

        # "does X start with Y" / "does X end with Y"
        m = re.match(r"(?:does )?(.+?) (?:starts?|begins?) with (.+)", text)
        if m:
            return ParsedIntent(Intent.DOMAIN_CALL, {
                "op": "string_op", "sub": "starts_with",
                "target": m.group(1).strip().strip('"'),
                "needle": m.group(2).strip().strip('"'), "raw": text})

        m = re.match(r"(?:does )?(.+?) ends? with (.+)", text)
        if m:
            return ParsedIntent(Intent.DOMAIN_CALL, {
                "op": "string_op", "sub": "ends_with",
                "target": m.group(1).strip().strip('"'),
                "needle": m.group(2).strip().strip('"'), "raw": text})

        # "is X a number/string/list/boolean"
        m = re.match(r"is (\w+) (?:a |an )?(number|integer|float|string|text|list|boolean|bool|defined|set)", text)
        if m:
            return ParsedIntent(Intent.DOMAIN_CALL, {
                "op": "type_check", "var": m.group(1), "expected": m.group(2), "raw": text})

        # "format X as currency/percent/scientific/binary/hex"
        m = re.match(r"format (.+?) as (currency|percent|percentage|scientific|binary|hex|octal)", text)
        if m:
            return ParsedIntent(Intent.DOMAIN_CALL, {
                "op": "format_number", "target": m.group(1).strip(), "fmt": m.group(2), "raw": text})

        return None

    def _try_list_operations(self, text):
        # CREATE: "create list scores = 10, 20, 30" or "scores = [10, 20, 30]"
        m = re.match(r"(?:create )?(?:list|array) (\w+)(?:\s*=\s*|\s+is\s+|\s+with\s+)(.*)", text)
        if m:
            name  = m.group(1)
            items = self._parse_list_literal(m.group(2))
            return ParsedIntent(Intent.CREATE_LIST, {"name": name, "items": items})

        # "make a list called scores with 10, 20, 30"
        m = re.match(r"(?:make|create|set up) a? ?list (?:called|named) (\w+)(?: with| containing| of)?(.*)", text)
        if m:
            name  = m.group(1)
            items = self._parse_list_literal(m.group(2))
            return ParsedIntent(Intent.CREATE_LIST, {"name": name, "items": items})

        # NAME = [items]
        m = re.match(r"(\w+)\s*=\s*\[([^\]]+)\]", text)
        if m:
            name  = m.group(1)
            items = self._parse_list_literal(m.group(2))
            return ParsedIntent(Intent.CREATE_LIST, {"name": name, "items": items})

        # APPEND: "add 50 to scores" / "append 50 to scores"
        m = re.match(r"(?:add|append|push) (.+?) (?:to|into|onto) (\w+)", text)
        if m:
            val  = self._to_val(m.group(1).strip())
            name = m.group(2)
            if self.memory.has_list(name):
                return ParsedIntent(Intent.APPEND_LIST, {"name": name, "value": val})

        # PREPEND
        m = re.match(r"(?:prepend|insert at start|add .+ at the beginning) (.+?) (?:to|into) (\w+)", text)
        if m:
            val  = self._to_val(m.group(1).strip())
            name = m.group(2)
            return ParsedIntent(Intent.PREPEND_LIST, {"name": name, "value": val})

        # REMOVE: "remove 50 from scores"
        m = re.match(r"(?:remove|delete) (.+?) from (\w+)", text)
        if m:
            val  = self._to_val(m.group(1).strip())
            name = m.group(2)
            if self.memory.has_list(name):
                return ParsedIntent(Intent.REMOVE_LIST, {"name": name, "value": val})

        # GET ITEM: "get item 2 from scores" / "scores[2]" / "second item in scores"
        m = re.match(r"(?:get )?item (\d+) (?:of|from|in) (\w+)", text)
        if m:
            return ParsedIntent(Intent.GET_LIST_ITEM, {"name": m.group(2), "index": int(m.group(1))})

        m = re.match(r"(\w+)\[(\-?\d+)\]", text)
        if m and self.memory.has_list(m.group(1)):
            return ParsedIntent(Intent.GET_LIST_ITEM, {"name": m.group(1), "index": int(m.group(2))})

        # SHOW LIST: "show scores" / "print scores" / "display scores"
        m = re.match(r"(?:show|print|display|list) (\w+)$", text)
        if m and self.memory.has_list(m.group(1)):
            return ParsedIntent(Intent.SHOW_LIST, {"name": m.group(1)})
        if m and self.memory.has_table(m.group(1)):
            return ParsedIntent(Intent.SHOW_TABLE, {"name": m.group(1)})

        # LIST OP: sort, reverse, filter, sum, average, count, min, max
        for op in ["sort", "reverse", "shuffle", "unique"]:
            if re.match(rf"(?:{op}|{op} the) (\w+)", text):
                m = re.match(rf"(?:{op}|{op} the) (\w+)", text)
                if m and self.memory.has_list(m.group(1)):
                    return ParsedIntent(Intent.LIST_OP, {"op": op, "name": m.group(1)})

        # "sort scores descending" / "sort scores by value"
        m = re.match(r"sort (\w+)(?: (?:descending|desc|reversed|reverse))?", text)
        if m and self.memory.has_list(m.group(1)):
            desc = "descending" in text or "desc" in text or "reversed" in text
            return ParsedIntent(Intent.LIST_OP, {"op": "sort", "name": m.group(1), "descending": desc})

        # "filter scores where item > 50" / "filter scores > 50"
        m = re.match(r"filter (\w+)(?: where (?:item|each|\w+))?\s*([><=!]+)\s*([\-]?\d+\.?\d*)", text)
        if m and self.memory.has_list(m.group(1)):
            return ParsedIntent(Intent.LIST_OP, {
                "op": "filter", "name": m.group(1),
                "operator": m.group(2), "value": self._to_num(m.group(3))
            })

        # "sum of scores" / "average of scores" / "max of scores" etc.
        for words, op in [(LIST_SUM_WORDS,"sum"), (LIST_MIN_WORDS,"min"),
                          (LIST_MAX_WORDS,"max"), (LIST_AVG_WORDS,"avg"),
                          (LIST_COUNT_WORDS,"count")]:
            for w in words:
                if text.startswith(w):
                    name = text[len(w):].strip()
                    if self.memory.has_list(name):
                        return ParsedIntent(Intent.LIST_OP, {"op": op, "name": name})

        # "map scores: double each item" / "map scores * 2"
        m = re.match(r"map (\w+)\s*[:\-]?\s*(.+)", text)
        if m and self.memory.has_list(m.group(1)):
            return ParsedIntent(Intent.LIST_OP, {"op": "map", "name": m.group(1), "expr": m.group(2).strip()})

        # "deduplicate X" / "unique values in X" / "remove duplicates from X"
        m = re.match(r"(?:deduplicate|dedup|unique values? in|remove (?:all )?duplicates? (?:from|in)) (\w+)", text)
        if m and self.memory.has_list(m.group(1)):
            return ParsedIntent(Intent.LIST_OP, {"op": "dedup", "name": m.group(1)})

        # "flatten X"
        m = re.match(r"flatten (\w+)", text)
        if m and self.memory.has_list(m.group(1)):
            return ParsedIntent(Intent.LIST_OP, {"op": "flatten", "name": m.group(1)})

        # "zip X with Y" / "combine X and Y"
        m = re.match(r"(?:zip|pair) (\w+) (?:with|and) (\w+)", text)
        if m:
            return ParsedIntent(Intent.LIST_OP, {"op": "zip", "name": m.group(1), "name2": m.group(2)})

        # "intersection of X and Y" / "union of X and Y" / "difference of X and Y"
        m = re.match(r"(intersection|union|difference) of (\w+) and (\w+)", text)
        if m:
            return ParsedIntent(Intent.LIST_OP, {"op": m.group(1), "name": m.group(2), "name2": m.group(3)})

        # "count items in X greater/less than N"
        m = re.match(r"count items? in (\w+) (?:greater than|above|>) \s*(-?[\d.]+)", text)
        if m and self.memory.has_list(m.group(1)):
            return ParsedIntent(Intent.LIST_OP, {"op": "count_where", "name": m.group(1), "op_sym": ">", "val": float(m.group(2))})

        m = re.match(r"count items? in (\w+) (?:less than|below|<)\s*(-?[\d.]+)", text)
        if m and self.memory.has_list(m.group(1)):
            return ParsedIntent(Intent.LIST_OP, {"op": "count_where", "name": m.group(1), "op_sym": "<", "val": float(m.group(2))})

        # "shuffle X" / "randomize X"
        m = re.match(r"(?:shuffle|randomize|scramble) (\w+)", text)
        if m and self.memory.has_list(m.group(1)):
            return ParsedIntent(Intent.LIST_OP, {"op": "shuffle", "name": m.group(1)})

        # "sample N from X" / "pick N from X"
        m = re.match(r"(?:sample|pick|choose|select) (\d+) (?:from|items? from) (\w+)", text)
        if m and self.memory.has_list(m.group(2)):
            return ParsedIntent(Intent.LIST_OP, {"op": "sample", "n": int(m.group(1)), "name": m.group(2)})

        return None

    # ─────────────────────────────────────────
    # TABLE OPERATIONS
    # ─────────────────────────────────────────

    def _try_delete_variable(self, text):
        """delete x / forget x / remove x"""
        m = re.match(r"(?:delete|remove|forget|unset|drop) (\w+)$", text)
        if m and m.group(1) not in ("everything", "all", "memory"):
            name = m.group(1)
            return ParsedIntent(Intent.DOMAIN_CALL, {"op": "delete_var", "name": name, "raw": text})
        return None

    def _try_range(self, text):
        """create range from 1 to 10 [step 2] [as name]"""
        m = re.match(r"(?:create )?(?:range|sequence|series)(?: from)?\s+([-\d.]+)\s+to\s+([-\d.]+)(?:\s+(?:step|by)\s+([-\d.]+))?(?:\s+as\s+(\w+))?", text)
        if m:
            start = float(m.group(1))
            end   = float(m.group(2))
            step  = float(m.group(3)) if m.group(3) else (1 if start <= end else -1)
            name  = m.group(4) or "range"
            return ParsedIntent(Intent.DOMAIN_CALL, {
                "op": "create_range", "start": start, "end": end, "step": step, "name": name, "raw": text})
        return None

    def _try_table_operations(self, text):
        # "create table students with columns name, grade, age"
        m = re.match(r"create table (\w+) with columns? (.+)", text)
        if m:
            name    = m.group(1)
            columns = [c.strip() for c in re.split(r",\s*|\s+and\s+", m.group(2))]
            return ParsedIntent(Intent.CREATE_TABLE, {"name": name, "columns": columns})

        # "add row to students: name=Ali, grade=90, age=20"
        m = re.match(r"add (?:row|entry|record) (?:to|in) (\w+)[:\-]\s*(.+)", text)
        if m and self.memory.has_table(m.group(1)):
            row = {}
            for pair in re.findall(r"(\w+)\s*=\s*([^,]+)", m.group(2)):
                row[pair[0]] = self._to_val(pair[1].strip())
            return ParsedIntent(Intent.ADD_ROW, {"name": m.group(1), "row": row})

        # "query students where grade > 80"
        m = re.match(r"(?:query|select from|filter) (\w+) where (\w+)\s*([><=!]+)\s*([\-]?\w+\.?\w*)", text)
        if m and self.memory.has_table(m.group(1)):
            return ParsedIntent(Intent.QUERY_TABLE, {
                "name": m.group(1), "column": m.group(2),
                "operator": m.group(3), "value": self._to_val(m.group(4))
            })

        # "show students"
        m = re.match(r"(?:show|display|print) (?:the )?(\w+) table", text)
        if m and self.memory.has_table(m.group(1)):
            return ParsedIntent(Intent.SHOW_TABLE, {"name": m.group(1)})

        # "sort students by grade" / "order students by name"
        m = re.match(r"(?:sort|order|rank) (\w+) by (\w+)(?: (?:descending|desc|asc|ascending))?", text)
        if m and self.memory.has_table(m.group(1)):
            desc = "desc" in text or "descending" in text
            return ParsedIntent(Intent.LIST_OP, {
                "op": "sort_by", "name": m.group(1), "key": m.group(2), "descending": desc})

        # "sum of grade in students" / "average of score in employees"
        for agg_op in [("sum of", "sum"), ("average of", "avg"), ("mean of", "avg"),
                       ("max of", "max"), ("min of", "min"), ("count of", "count")]:
            phrase, op_name = agg_op
            m = re.match(rf"{phrase} (\w+) in (\w+)", text)
            if m and self.memory.has_table(m.group(2)):
                return ParsedIntent(Intent.LIST_OP, {
                    "op": f"table_{op_name}", "name": m.group(2), "col": m.group(1)})

        # "total grade in students"
        m = re.match(r"total (\w+) in (\w+)", text)
        if m and self.memory.has_table(m.group(2)):
            return ParsedIntent(Intent.LIST_OP, {
                "op": "table_sum", "name": m.group(2), "col": m.group(1)})

        # "get name from first/last row of students"
        m = re.match(r"get (\w+) from (first|last|\d+(?:st|nd|rd|th)?) row of (\w+)", text)
        if m and self.memory.has_table(m.group(3)):
            idx = 0 if m.group(2) == "first" else -1 if m.group(2) == "last" else int(re.sub(r"\D","",m.group(2)))-1
            return ParsedIntent(Intent.DOMAIN_CALL, {
                "op": "table_row_get", "table": m.group(3), "col": m.group(1), "idx": idx, "raw": text})

        # "get score where name is Alice in students"
        m = re.match(r"get (\w+) where (\w+) (?:is|=|equals?) (.+?) in (\w+)", text)
        if m and self.memory.has_table(m.group(4)):
            return ParsedIntent(Intent.DOMAIN_CALL, {
                "op": "table_lookup", "col": m.group(1), "key_col": m.group(2),
                "key_val": m.group(3).strip(), "table": m.group(4), "raw": text})

        # "group students by dept" / "group by dept in students"
        m = re.match(r"group (\w+) by (\w+)", text)
        if m and self.memory.has_table(m.group(1)):
            return ParsedIntent(Intent.DOMAIN_CALL, {
                "op": "table_group_by", "table": m.group(1), "col": m.group(2), "raw": text})

        return None

    # ─────────────────────────────────────────
    # DOMAIN CALLS (stdlib)
    # ─────────────────────────────────────────

    def _try_domain_call(self, text):
        from stdlib.domains import STDLIB

        # Conditional number lists
        m = re.match(r"(even|odd) numbers? (?:from|between) (\d+) (?:to|and) (\d+)", text)
        if m:
            return ParsedIntent(Intent.DOMAIN_CALL, {
                "op": "number_list", "kind": m.group(1), "start": int(m.group(2)), "end": int(m.group(3)), "raw": text})

        m = re.match(r"multiples of (\d+) (?:up to|to|below) (\d+)", text)
        if m:
            return ParsedIntent(Intent.DOMAIN_CALL, {
                "op": "multiples", "n": int(m.group(1)), "limit": int(m.group(2)), "raw": text})

        # Prime sieve
        m = re.match(r"primes? (?:up to|to|below|less than|under) (\d+)", text)
        if m:
            return ParsedIntent(Intent.DOMAIN_CALL, {
                "op": "prime_sieve", "limit": int(m.group(1)), "raw": text})

        # Fibonacci sequence
        m = re.match(r"fibonacci (?:sequence|numbers?|series) (?:up to|to|below|under) (\d+)", text)
        if m:
            return ParsedIntent(Intent.DOMAIN_CALL, {
                "op": "fib_sequence", "limit": int(m.group(1)), "raw": text})

        # Running total / cumulative sum
        m = re.match(r"(?:running total|cumulative sum|prefix sum|running sum) of (\w+)", text)
        if m and self.memory.has_list(m.group(1)):
            return ParsedIntent(Intent.DOMAIN_CALL, {
                "op": "running_total", "name": m.group(1), "raw": text})

        # Percentage change
        m = re.match(r"percentage change from ([-\d.]+) to ([-\d.]+)", text)
        if m:
            old_v, new_v = float(m.group(1)), float(m.group(2))
            return ParsedIntent(Intent.DOMAIN_CALL, {
                "op": "pct_change", "old": old_v, "new": new_v, "raw": text})

        # String padding
        m = re.match(r"(?:left )?pad (.+?) to (\d+)(?: characters?)?(?: with (.+))?$", text)
        if m:
            return ParsedIntent(Intent.DOMAIN_CALL, {
                "op": "str_pad", "target": m.group(1).strip().strip('"'),
                "width": int(m.group(2)), "char": (m.group(3) or " ").strip().strip('"'),
                "align": "left" if text.startswith("left") else "right", "raw": text})

        m = re.match(r"right pad (.+?) to (\d+)(?: characters?)?(?: with (.+))?$", text)
        if m:
            return ParsedIntent(Intent.DOMAIN_CALL, {
                "op": "str_pad", "target": m.group(1).strip().strip('"'),
                "width": int(m.group(2)), "char": (m.group(3) or " ").strip().strip('"'),
                "align": "right", "raw": text})

        # Parse int/float from string
        m = re.match(r"parse (int|float|number) from (.+)", text)
        if m:
            return ParsedIntent(Intent.DOMAIN_CALL, {
                "op": "parse_number", "kind": m.group(1), "source": m.group(2).strip().strip('"'), "raw": text})

        # Date difference
        m = re.match(r"(?:difference|days?) between (\d{4}-\d{2}-\d{2}) and (\d{4}-\d{2}-\d{2})(?: in (days|weeks|months|years))?", text)
        if m:
            return ParsedIntent(Intent.DOMAIN_CALL, {
                "op": "date_diff", "d1": m.group(1), "d2": m.group(2),
                "unit": m.group(3) or "days", "raw": text})

        # Today
        if text in ("today", "what is today", "what day is it", "current date", "show today"):
            return ParsedIntent(Intent.DOMAIN_CALL, {"op": "today", "raw": text})

        # Add N days to date
        m = re.match(r"add (\d+) days? to (today|\d{4}-\d{2}-\d{2})", text)
        if m:
            return ParsedIntent(Intent.DOMAIN_CALL, {
                "op": "date_add", "n": int(m.group(1)), "date": m.group(2), "raw": text})

        # Create record
        m = re.match(r"create record (\w+)(?: with)?(.+)", text)
        if m:
            name = m.group(1)
            pairs = re.findall(r"(\w+)=([^\s,]+)", m.group(2))
            record = {k: self._to_val(v) for k, v in pairs}
            return ParsedIntent(Intent.DOMAIN_CALL, {
                "op": "create_record", "name": name, "data": record, "raw": text})

        # Dot method: scores.sort() / list.reverse() / list.length
        m = re.match(r"(\w+)\.(sort|reverse|shuffle|length|count|sum|average|avg|min|max|unique|dedup)\(?(?:desc(?:ending)?)?\)?", text)
        if m:
            return ParsedIntent(Intent.DOMAIN_CALL, {
                "op": "dot_method", "target": m.group(1), "method": m.group(2), "raw": text})

        # Natural arithmetic: "divide 10 by 3", "add 5 and 7", "10 to the power of 3"
        m = re.match(r"(divide|divides?|quotient of)\s+([-]?\d+\.?\d*)\s+by\s+([-]?\d+\.?\d*)", text)
        if m:
            a, b = float(m.group(2)), float(m.group(3))
            if b == 0:
                return ParsedIntent(Intent.DOMAIN_CALL, {"op": "divide_by_zero", "args": [a]})
            result = a / b
            return ParsedIntent(Intent.DOMAIN_CALL, {"op": "direct_compute",
                "args": [result], "expr": f"{m.group(2)} ÷ {m.group(3)}", "raw": text})

        m = re.match(r"(multiply|times|product of)\s+([-]?\d+\.?\d*)\s+(?:by|and|times)\s+([-]?\d+\.?\d*)", text)
        if m:
            result = float(m.group(2)) * float(m.group(3))
            return ParsedIntent(Intent.DOMAIN_CALL, {"op": "direct_compute",
                "args": [result], "expr": f"{m.group(2)} × {m.group(3)}", "raw": text})

        m = re.match(r"(add|sum of|plus)\s+([-]?\d+\.?\d*)\s+(?:and|to|plus)\s+([-]?\d+\.?\d*)", text)
        if m:
            result = float(m.group(2)) + float(m.group(3))
            return ParsedIntent(Intent.DOMAIN_CALL, {"op": "direct_compute",
                "args": [result], "expr": f"{m.group(2)} + {m.group(3)}", "raw": text})

        m = re.match(r"(subtract|minus)\s+([-]?\d+\.?\d*)\s+from\s+([-]?\d+\.?\d*)", text)
        if m:
            result = float(m.group(3)) - float(m.group(2))
            return ParsedIntent(Intent.DOMAIN_CALL, {"op": "direct_compute",
                "args": [result], "expr": f"{m.group(3)} - {m.group(2)}", "raw": text})

        # Percent: "25 percent of 200" / "30% of 500" / "25% of result"
        m = PERCENT_PATTERN.search(text)
        if m:
            pct = float(m.group(1))
            total = float(m.group(2))
            return ParsedIntent(Intent.DOMAIN_CALL, {"op": "percent_of",
                "args": [pct, total], "raw": text})

        # Percent with variable: "25 percent of result" / "10% of total"
        m = re.match(r"(\d+(?:\.\d+)?)\s*(?:percent|%|per cent)\s+of\s+(\w+)", text)
        if m:
            pct  = float(m.group(1))
            vname = m.group(2)
            return ParsedIntent(Intent.DOMAIN_CALL, {"op": "percent_of_var",
                "pct": pct, "var": vname, "raw": text})

        # "X percent more/less than Y"
        m = re.match(r"(\d+(?:\.\d+)?)\s*%\s*(?:more|increase)\s+(?:than|of)\s+(\d+(?:\.\d+)?)", text)
        if m:
            return ParsedIntent(Intent.DOMAIN_CALL, {"op": "percent_increase",
                "args": [float(m.group(1)), float(m.group(2))], "raw": text})

        # "days until YYYY-MM-DD"
        m = re.match(r"(?:how many )?days? (?:until|till|to|before|from now to) (\d{4}-\d{2}-\d{2})", text)
        if m:
            return ParsedIntent(Intent.DOMAIN_CALL, {"op": "days_until",
                "args": [m.group(1)], "raw": text})

        # "days since YYYY-MM-DD"
        m = re.match(r"(?:how many )?days? since (\d{4}-\d{2}-\d{2})", text)
        if m:
            return ParsedIntent(Intent.DOMAIN_CALL, {"op": "days_since",
                "args": [m.group(1)], "raw": text})

        # DATE/TIME queries
        if re.match(r"what (?:day|date) is (?:today|it|now)", text) or text == "today" or text == "what is today":
            return ParsedIntent(Intent.DOMAIN_CALL, {"op": "today_date", "args": [], "raw": text})
        if re.match(r"what (?:time|hour) is it|current time|what is the time", text):
            return ParsedIntent(Intent.DOMAIN_CALL, {"op": "current_time", "args": [], "raw": text})
        if re.match(r"what (?:year|month) is it|current (?:year|month)", text):
            return ParsedIntent(Intent.DOMAIN_CALL, {"op": "current_year", "args": [], "raw": text})
        if text in ("now", "current datetime", "what is now"):
            return ParsedIntent(Intent.DOMAIN_CALL, {"op": "now", "args": [], "raw": text})

        # RANDOM operations
        m = re.match(r"(?:roll|throw|toss)(?:ing)? (?:a |one |\d+ )?dice?|roll (?:\d+)?d6", text)
        if m:
            n = re.search(r"(\d+)", text)
            count = int(n.group(1)) if n and int(n.group(1)) <= 100 else 1
            return ParsedIntent(Intent.DOMAIN_CALL, {"op": "roll_dice", "args": [count], "raw": text})

        m = re.match(r"(?:flip|toss) (?:a |one )?coin", text)
        if m:
            return ParsedIntent(Intent.DOMAIN_CALL, {"op": "flip_coin", "args": [], "raw": text})

        m = re.match(r"random (?:number )?between (\d+) and (\d+)", text)
        if m:
            return ParsedIntent(Intent.DOMAIN_CALL, {"op": "random_between",
                "args": [int(m.group(1)), int(m.group(2))], "raw": text})

        m = re.match(r"(?:pick|choose|select) (?:a )?random (?:item )?from (\w+)", text)
        if m:
            return ParsedIntent(Intent.DOMAIN_CALL, {"op": "random_from",
                "args": [m.group(1)], "raw": text})

        m = re.match(r"shuffle (\w+)", text)
        if m:
            return ParsedIntent(Intent.LIST_OP, {"op": "shuffle", "name": m.group(1)})

        # TYPE check
        m = re.match(r"type of (.+)", text)
        if m:
            return ParsedIntent(Intent.DOMAIN_CALL, {"op": "type_of",
                "args": [m.group(1).strip()], "raw": text})

        # ROUND: "round result to 2 decimal places"
        m = re.match(r"round (\w+) to (\d+) decimal", text)
        if m:
            return ParsedIntent(Intent.DOMAIN_CALL, {"op": "round_to",
                "args": [m.group(1), int(m.group(2))], "raw": text})
        m = re.match(r"round (\w+)", text)
        if m:
            return ParsedIntent(Intent.DOMAIN_CALL, {"op": "round_to",
                "args": [m.group(1), 0], "raw": text})

        # STATISTICS
        for stat_op in [
            ("standard deviation of", "stdev"),
            ("std dev of", "stdev"),
            ("stdev of", "stdev"),
            ("variance of", "variance"),
            ("median of", "median"),
            ("mode of", "mode"),
            ("percentile", "percentile"),
        ]:
            phrase, op_name = stat_op
            if text.startswith(phrase + " ") or f" {phrase} " in text:
                target = re.sub(rf"^{phrase} ", "", text).strip()
                return ParsedIntent(Intent.LIST_OP, {"op": f"stat_{op_name}", "name": target})

        # Percentile: "90th percentile of scores" or "percentile 90 of scores"
        m = re.match(r"(\d+)(?:st|nd|rd|th)? percentile of (\w+)", text)
        if m:
            return ParsedIntent(Intent.LIST_OP, {
                "op": "stat_percentile", "name": m.group(2), "p": int(m.group(1))})
        m = re.match(r"percentile (\d+) of (\w+)", text)
        if m:
            return ParsedIntent(Intent.LIST_OP, {
                "op": "stat_percentile", "name": m.group(2), "p": int(m.group(1))})

        # STRING ANALYSIS
        m = re.match(r"count (vowels|consonants|digits|spaces|words|characters|letters) in (.+)", text)
        if m:
            return ParsedIntent(Intent.DOMAIN_CALL, {
                "op": "string_count", "sub": m.group(1), "target": m.group(2).strip(), "raw": text})

        m = re.match(r"count (?:how many )?(.+?) in (.+)", text)
        if m:
            return ParsedIntent(Intent.DOMAIN_CALL, {
                "op": "string_count", "sub": "substring", "substr": m.group(1).strip(),
                "target": m.group(2).strip(), "raw": text})

        # STRING CONCAT
        m = re.match(r"concat (.+?) and (.+)", text)
        if m:
            return ParsedIntent(Intent.DOMAIN_CALL, {"op": "concat",
                "args": [m.group(1).strip(), m.group(2).strip()], "raw": text})
        m = re.match(r"join (.+?) with (.+)", text)
        if m:
            return ParsedIntent(Intent.DOMAIN_CALL, {"op": "concat",
                "args": [m.group(1).strip(), m.group(2).strip()], "raw": text})

        # UNIQUE / DISTINCT
        m = re.match(r"(?:unique|distinct) (?:of |values? in )?(.+)", text)
        if m:
            return ParsedIntent(Intent.LIST_OP, {"op": "unique", "name": m.group(1).strip()})

        # MIN AND MAX together
        m = re.match(r"(?:min and max|max and min|range) of (\w+)", text)
        if m:
            return ParsedIntent(Intent.LIST_OP, {"op": "minmax", "name": m.group(1)})

        # Direct patterns: "factorial of 10", "sin of 30", "sqrt of 144"
        m = re.match(r"(\w[\w\s]*?) of ([\-]?\d+\.?\d*(?:\s+and\s+[\-]?\d+\.?\d*)*)", text)
        if m:
            op_name = m.group(1).strip().replace(" ", "_").lower()
            fn = STDLIB.lookup(op_name)
            if fn:
                nums = [self._to_num(n) for n in re.findall(r"[\-]?\d+\.?\d*", m.group(2))]
                return ParsedIntent(Intent.DOMAIN_CALL, {"op": op_name, "args": nums})

        # "compute/calculate/evaluate expression"
        m = re.match(r"(?:compute|calculate|evaluate|eval|what is|find)\s+(.+)", text)
        if m:
            expr = m.group(1).strip()
            # Try to match known ops
            for trigger in DOMAIN_TRIGGERS:
                if trigger in expr:
                    return ParsedIntent(Intent.EXPR_EVALUATE, {"expr": expr})
            # Try as pure math expression
            if re.search(r"\d", expr) or any(c in expr for c in "+-*/^()"):
                return ParsedIntent(Intent.EXPR_EVALUATE, {"expr": expr})

        # "convert 100 celsius to fahrenheit"
        m = re.match(r"convert ([\-]?\d+\.?\d*) (\w[\w\s]*?) to (\w[\w\s]*)", text)
        if m:
            val    = self._to_num(m.group(1))
            from_u = m.group(2).strip().lower().replace(" ", "_")
            to_u   = m.group(3).strip().lower().replace(" ", "_")
            op_key = f"{from_u}_to_{to_u}"
            fn = STDLIB.lookup(op_key)
            if fn:
                return ParsedIntent(Intent.DOMAIN_CALL, {"op": op_key, "args": [val]})

        # Direct trigger words anywhere in text
        for trigger in DOMAIN_TRIGGERS:
            if trigger in text:
                nums = [self._to_num(n) for n in re.findall(r"[\-]?\d+\.?\d*", text)]
                op_clean = trigger.replace(" ", "_")
                from stdlib.domains import STDLIB
                fn = STDLIB.lookup(op_clean)
                if fn and nums:
                    return ParsedIntent(Intent.DOMAIN_CALL, {"op": op_clean, "args": nums, "raw": text})

        # "what is pi" / "give me e" / "value of golden ratio"
        for constant in ["pi", "e", "euler", "golden ratio", "phi", "tau", "gravity", "speed of light",
                         "planck", "avogadro", "boltzmann", "sqrt2", "sqrt3"]:
            if constant in text and ("what is" in text or "value of" in text or "give me" in text or text == constant):
                op_clean = constant.replace(" ", "_")
                return ParsedIntent(Intent.DOMAIN_CALL, {"op": op_clean, "args": []})

        return None

    # ─────────────────────────────────────────
    # ARITHMETIC
    # ─────────────────────────────────────────

    def _try_arithmetic(self, text):
        # "increase x by 5", "decrease score by 2", "multiply price by 1.1"
        # "add 5 to x", "subtract 3 from count"
        patterns = [
            (r"increase (\w+) by ([\-]?\d+\.?\d*)", "+"),
            (r"add ([\-]?\d+\.?\d*) to (\w+)", "+", True),  # reversed
            (r"decrease (\w+) by ([\-]?\d+\.?\d*)", "-"),
            (r"subtract ([\-]?\d+\.?\d*) from (\w+)", "-", True),
            (r"multiply (\w+) by ([\-]?\d+\.?\d*)", "*"),
            (r"divide (\w+) by ([\-]?\d+\.?\d*)", "/"),
            (r"double (\w+)", "*2"),
            (r"halve (\w+)", "/2"),
            (r"square (\w+)", "**2"),
            (r"negate (\w+)", "*-1"),
        ]
        for pat_info in patterns:
            pat, op = pat_info[0], pat_info[1]
            reversed_ = len(pat_info) > 2 and pat_info[2]
            m = re.match(pat, text)
            if m:
                if op in ("*2", "/2", "**2", "*-1"):
                    name = m.group(1)
                    if op == "*2":  op_sym, amt = "*", 2
                    elif op == "/2": op_sym, amt = "/", 2
                    elif op == "**2": op_sym, amt = "**", 2
                    elif op == "*-1": op_sym, amt = "*", -1
                    else: op_sym, amt = "*", 2
                    return ParsedIntent(Intent.ARITHMETIC, {
                        "name": name, "source": name,
                        "operator": op_sym, "amount": amt
                    })
                elif reversed_:
                    amt  = self._to_num(m.group(1))
                    name = m.group(2)
                else:
                    name = m.group(1)
                    amt  = self._to_num(m.group(2))
                return ParsedIntent(Intent.ARITHMETIC, {
                    "name": name, "source": name, "operator": op, "amount": amt
                })

        # "x += 5" / "x -= 3" / "x *= 2" / "x /= 4"
        m = re.match(r"(\w+)\s*([+\-*/])=\s*([\-]?\d+\.?\d*)", text)
        if m:
            name = m.group(1)
            op   = m.group(2)
            amt  = self._to_num(m.group(3))
            if self.memory.has_variable(name):
                return ParsedIntent(Intent.ARITHMETIC, {"name": name, "source": name, "operator": op, "amount": amt})

        # "x = x + 5"
        m = re.match(r"(\w+)\s*=\s*(\w+)\s*([+\-*/])\s*([\-]?\d+\.?\d*)", text)
        if m and m.group(1) == m.group(2):
            return ParsedIntent(Intent.ARITHMETIC, {
                "name": m.group(1), "source": m.group(2),
                "operator": m.group(3), "amount": self._to_num(m.group(4))
            })

        return None

    # ─────────────────────────────────────────
    # CONDITION
    # ─────────────────────────────────────────

    def _try_condition(self, text):
        for trigger in ["if ", "when ", "whenever ", "check if ", "unless "]:
            if text.startswith(trigger):
                rest = text[len(trigger):]
                invert = trigger.startswith("unless")

                # Split on ", then " or ", do " or just ","
                action_text = else_text = None
                for sep in [", otherwise ", ", else ", ", if not ", ", then "]:
                    if sep in rest:
                        cond_action, else_text = rest.split(sep, 1)
                        # Find action part
                        for a_sep in [", do ", ", then ", ", "]:
                            if a_sep in cond_action:
                                cond_text, action_text = cond_action.rsplit(a_sep, 1)
                                break
                        else:
                            cond_text = cond_action
                        break
                else:
                    for a_sep in [", do ", ", then ", ", "]:
                        if a_sep in rest:
                            cond_text, action_text = rest.rsplit(a_sep, 1)
                            break
                    else:
                        cond_text = rest

                if not action_text:
                    cond_text = rest

                cond = self._parse_condition(cond_text.strip())
                if cond:
                    action      = self._parse_action(action_text.strip()) if action_text else None
                    else_action = self._parse_action(else_text.strip()) if else_text else None
                    if invert and cond:
                        cond = {"type": "NOT", "operand": cond}
                    return ParsedIntent(Intent.CONDITION, {
                        "condition": cond,
                        "action": action,
                        "else_action": else_action,
                        "trigger": trigger.strip()
                    })
        return None

    def _try_nested_condition(self, text):
        # "if X > 5, then if Y < 10, do Z"
        m = re.match(r"if (.+?), then if (.+?), (?:do )?(.+)", text)
        if m:
            outer = self._parse_condition(m.group(1).strip())
            inner = self._parse_condition(m.group(2).strip())
            action = self._parse_action(m.group(3).strip())
            if outer and inner:
                return ParsedIntent(Intent.NESTED_COND, {
                    "outer_condition": outer,
                    "inner_condition": inner,
                    "action": action,
                })
        return None

    # ─────────────────────────────────────────
    # DEFINE (no-param shortcut)
    # ─────────────────────────────────────────

    def _try_define(self, text, original):
        # "remember cooling as: if temperature > 30, turn on fan"
        # "save this as cooling"
        m = re.match(r"(?:remember|define|save|teach) (\w+)(?: as[:\-]?\s*)(.+)", text)
        if m:
            name = m.group(1)
            body = m.group(2).strip()
            # If it has params, skip — that's define_function
            if not re.search(r"\bwith\b|\btaking\b|\(", text):
                return ParsedIntent(Intent.DEFINE, {"name": name, "instruction": body})

        m = re.match(r"(?:save|remember) (?:this|that|it) as (\w+)", text)
        if m:
            return ParsedIntent(Intent.DEFINE, {"name": m.group(1), "instruction": "__last__"})

        return None

    def _try_run_definition(self, text):
        # "run cooling" / "execute cooling" / "do cooling"
        m = re.match(r"(?:run|execute|do|perform|trigger) (\w+)$", text)
        if m:
            name = m.group(1)
            if self.memory.has_definition(name):
                return ParsedIntent(Intent.RUN_DEFINITION, {"name": name})
        # Bare name
        name = text.strip()
        if self.memory.has_definition(name):
            return ParsedIntent(Intent.RUN_DEFINITION, {"name": name})
        return None

    # ─────────────────────────────────────────
    # CREATE LIST (standalone)
    # ─────────────────────────────────────────

    def _try_create_list(self, text, original):
        # List comprehension: "squares = n*n for n in 1 to 5"
        m = re.match(r"(\w+)\s*=\s*(.+?)\s+for\s+(\w+)\s+in\s+(\d+)\s+to\s+(\d+)(?:\s+step\s+(\d+))?", text)
        if m:
            name = m.group(1)
            expr = m.group(2).strip()
            var  = m.group(3)
            start, end = int(m.group(4)), int(m.group(5))
            step = int(m.group(6)) if m.group(6) else 1
            return ParsedIntent(Intent.CREATE_LIST, {
                "name": name, "comprehension": True,
                "expr": expr, "var": var, "start": start, "end": end, "step": step
            })

        # "scores = 10, 20, 30, 40"  (multiple comma-separated numbers without known context)
        m = re.match(r"(\w+)\s*=\s*([\-]?\d+\.?\d*(?:\s*,\s*[\-]?\d+\.?\d*)+)$", text)
        if m:
            name  = m.group(1)
            items = [self._to_num(x.strip()) for x in m.group(2).split(",")]
            return ParsedIntent(Intent.CREATE_LIST, {"name": name, "items": items})
        return None

    # ─────────────────────────────────────────
    # STANDALONE ACTION (turn on/off)
    # ─────────────────────────────────────────

    def _try_standalone_action(self, text):
        action = self._parse_action(text)
        if action and action.get("type") not in ("UNKNOWN_ACTION", "PRINT"):
            return ParsedIntent(Intent.CONDITION, {
                "condition": {"type": "LITERAL", "value": True},
                "action": action,
                "else_action": None,
                "trigger": "direct"
            })
        return None

    # ─────────────────────────────────────────
    # SET / GET VARIABLE
    # ─────────────────────────────────────────

    def _try_set_variable(self, text, original):
        # "x = 42" / "the temperature is 35" / "set x to 42"
        # "x is 42" / "let x be 42" / "x equals 42"

        # Chained assignment:  a = b = c = 10
        m = re.match(r"(\w+(?:\s*=\s*\w+)*)\s*=\s*([\-]?\d+\.?\d*)$", text)
        if m:
            chain_text = m.group(1)
            value = self._to_num(m.group(2))
            names = [n.strip() for n in re.split(r"\s*=\s*", chain_text) if n.strip()]
            if len(names) > 1:
                return ParsedIntent(Intent.SET_VARIABLE, {
                    "multi": True,
                    "variables": {n: value for n in names}
                })

        # Multi-set: "x = 5, y = 10, z = 15"
        multi = re.findall(r"(\w+)\s*=\s*([\-]?\d+\.?\d*)", text)
        if len(multi) > 1:
            vars_ = {k: self._to_num(v) for k, v in multi}
            return ParsedIntent(Intent.SET_VARIABLE, {"multi": True, "variables": vars_})

        patterns = [
            r"^(\w+)\s*=\s*([\-]?\d+\.?\d*)$",
            r"^(?:the |my )?(\w+) is ([\-]?\d+\.?\d*)$",
            r"^(?:let |set )?(\w+) (?:be|to|=)\s*([\-]?\d+\.?\d*)$",
            r"^(\w+) equals ([\-]?\d+\.?\d*)$",
            r"^set (\w+) to ([\-]?\d+\.?\d*)$",
            r"^the value of (\w+) is ([\-]?\d+\.?\d*)$",
        ]
        for pat in patterns:
            m = re.match(pat, text)
            if m:
                name  = m.group(1)
                value = self._to_num(m.group(2))
                # Avoid keywords
                if name not in ("if", "when", "while", "for", "the", "a", "an", "do",
                                "run", "call", "return", "true", "false"):
                    prev = self.memory.get_variable(name)
                    return ParsedIntent(Intent.SET_VARIABLE, {
                        "name": name, "value": value, "previous": prev
                    })

        # String assignment: x = "hello" / name = "Alice"
        m = re.match(r'^(\w+)\s*=\s*["\'](.+)["\']$', text)
        if m:
            return ParsedIntent(Intent.SET_VARIABLE, {
                "name": m.group(1), "value": m.group(2), "previous": self.memory.get_variable(m.group(1))
            })

        # "set name to Alice" (unquoted string)
        m = re.match(r"^set (\w+) to ([a-zA-Z]\w*)$", text)
        if m and m.group(2) not in ("true", "false", "on", "off"):
            return ParsedIntent(Intent.SET_VARIABLE, {
                "name": m.group(1), "value": m.group(2), "previous": self.memory.get_variable(m.group(1))
            })

        # Bare string assignment: name = Alice  /  x = result  /  greeting = hello world
        # Only triggers if RHS starts with a letter (not a number, not a keyword)
        m = re.match(r"^(\w+)\s*=\s*([a-zA-Z][^=]*)$", text)
        if m:
            lhs = m.group(1)
            # Use original-case value from the 'original' parameter
            orig_m = re.match(r"^(\w+)\s*=\s*(.+)$", original.strip())
            rhs = orig_m.group(2).strip().strip('"').strip("'") if orig_m else m.group(2).strip()
            rhs_lower = rhs.strip().lower()
            # If RHS is "result" or a known variable name, resolve it now
            if rhs_lower == "result":
                resolved = self.memory.get_last_result()
                if resolved is not None:
                    return ParsedIntent(Intent.SET_VARIABLE, {
                        "name": lhs, "value": resolved, "previous": self.memory.get_variable(lhs)
                    })
            resolved = self.memory.get_variable(rhs_lower)
            if resolved is not None and lhs not in ("if", "when", "while", "for", "define", "return",
                                                     "whenever", "always", "rule", "event", "table", "list"):
                return ParsedIntent(Intent.SET_VARIABLE, {
                    "name": lhs, "value": resolved, "previous": self.memory.get_variable(lhs)
                })
            if lhs not in ("if", "when", "while", "for", "define", "return",
                           "whenever", "always", "rule", "event", "table", "list"):
                return ParsedIntent(Intent.SET_VARIABLE, {
                    "name": lhs, "value": rhs, "previous": self.memory.get_variable(lhs)
                })

        return None

    def _try_get_variable(self, text):
        patterns = [
            r"^(?:what is|what's|show|print|display|tell me) (?:the |my )?(\w+)$",
            r"^(?:value of|get) (\w+)$",
            r"^(\w+)\??$",
        ]
        for pat in patterns:
            m = re.match(pat, text)
            if m:
                name = m.group(1)
                if name not in ("all", "everything", "memory") and self.memory.has_any(name):
                    return ParsedIntent(Intent.GET_VARIABLE, {"name": name})
        return None

    # ─────────────────────────────────────────
    # PRINT
    # ─────────────────────────────────────────

    def _try_print(self, original_text):
        text = original_text
        for prefix in ["print ", "say ", "output ", "display ", "show ", "write "]:
            if text.startswith(prefix):
                target = text[len(prefix):].strip().strip('"').strip("'")
                has_interp = "{" in target and "}" in target
                return ParsedIntent(Intent.PRINT, {"target": target, "interpolate": has_interp})
        return None

    # ─────────────────────────────────────────
    # KNOWLEDGE QUERY
    # ─────────────────────────────────────────

    def _try_knowledge_query(self, text, original):
        for trigger in KNOWLEDGE_TRIGGERS:
            if text.startswith(trigger):
                # Check if this is actually a computation, not a knowledge question
                rest = text[len(trigger):].strip()
                # If it has a number and a math operator/function word, route to domain
                import re as _re
                if _re.search(r"\d", rest):
                    # percent, sqrt, factorial, trig, etc.
                    comp_words = ["percent", "%", "sqrt", "factorial", "sin", "cos", "tan",
                                  "log", "fibonacci", "prime", "convert", "celsius", "fahrenheit",
                                  "days until", "days since", "square root", "cube root"]
                    for cw in comp_words:
                        if cw in rest:
                            # Re-parse the computation part
                            inner = self._try_domain_call(rest) or self._try_expr_eval(rest)
                            if inner:
                                return inner
                return ParsedIntent(Intent.KNOWLEDGE_QUERY, {"query": original})
        return None

    def _try_expr_eval(self, text):
        """Try to parse as expression evaluation."""
        import re as _re
        if _re.search(r"[\d+\-*/()^]", text):
            return ParsedIntent(Intent.EXPR_EVALUATE, {"expr": text})
        return None

    # ─────────────────────────────────────────
    # CONDITION PARSER
    # ─────────────────────────────────────────

    def _parse_condition(self, text: str) -> dict:
        text = text.strip()
        if not text:
            return None

        # AND / OR
        for conj, ctype in [(" and ", "AND"), (" or ", "OR"),
                             (", and ", "AND"), (", or ", "OR")]:
            if conj in text:
                parts = text.split(conj, 1)
                left  = self._parse_condition(parts[0].strip())
                right = self._parse_condition(parts[1].strip())
                if left and right:
                    return {"type": ctype, "left": left, "right": right}

        # NOT
        if text.startswith("not "):
            inner = self._parse_condition(text[4:].strip())
            if inner:
                return {"type": "NOT", "operand": inner}

        # Semantic rule lookup
        for phrase, rule in self.memory.all_semantic_rules().items():
            if phrase in text:
                return {
                    "type": "COMPARISON",
                    "variable": rule["variable"],
                    "operator": rule["operator"],
                    "value": rule["value"],
                    "resolved_from": phrase,
                }

        # COMPARISON
        for phrase, op in sorted(COMPARISON_MAP.items(), key=lambda x: -len(x[0])):
            if phrase in text:
                parts = text.split(phrase, 1)
                var   = parts[0].strip().removeprefix("the ").removeprefix("my ").strip()
                val   = parts[1].strip()
                if var and val:
                    return {
                        "type": "COMPARISON",
                        "variable": var,
                        "operator": op,
                        "value": self._to_val(val),
                        "resolved_from": None,
                    }

        # Boolean literals
        if text in ("true", "yes", "1", "on"):
            return {"type": "LITERAL", "value": True}
        if text in ("false", "no", "0", "off"):
            return {"type": "LITERAL", "value": False}

        return None

    # ─────────────────────────────────────────
    # ACTION PARSER
    # ─────────────────────────────────────────

    def _parse_action(self, text: str) -> dict:
        if not text:
            return None
        text = text.strip()
        lower = text.lower()

        for phrase in TURN_ON_WORDS:
            if lower.startswith(phrase + " ") or lower == phrase:
                target = lower[len(phrase):].strip().replace("the ", "").replace("my ", "")
                if not target:
                    target = "device"
                return {"type": "TURN_ON", "target": target}

        for phrase in TURN_OFF_WORDS:
            if lower.startswith(phrase + " ") or lower == phrase:
                target = lower[len(phrase):].strip().replace("the ", "").replace("my ", "")
                if not target:
                    target = "device"
                return {"type": "TURN_OFF", "target": target}

        # Print / say / output  (preserve original case for interpolation)
        for prefix in ["print ", "say ", "output ", "display ", "show "]:
            if lower.startswith(prefix):
                target = text[len(prefix):].strip().strip('"').strip("'")
                # Check for {var} interpolation
                has_interp = "{" in target and "}" in target
                return {"type": "PRINT", "target": target, "interpolate": has_interp}

        # Set variable action: "set x to 5" / "x = 5"
        m = re.match(r"(?:set )?(\w+) (?:to|=) ([\-]?\d+\.?\d*)", lower)
        if m:
            return {"type": "SET_VARIABLE", "name": m.group(1), "value": self._to_num(m.group(2))}

        # Arithmetic action: "increase x by 5"
        arith_check = self._try_arithmetic(lower)
        if arith_check:
            return {"type": "ARITHMETIC", "parsed": arith_check}

        return {"type": "UNKNOWN_ACTION", "target": text}

    # ─────────────────────────────────────────
    # HELPERS
    # ─────────────────────────────────────────

    def _parse_list_literal(self, text: str) -> list:
        text = text.strip().strip("[]").strip()
        if not text:
            return []
        items = []
        for item in re.split(r",\s*|\s+and\s+", text):
            item = item.strip().strip('"').strip("'")
            if item:
                items.append(self._to_val(item))
        return items

    def _to_num(self, s: str):
        try:
            val = float(str(s).strip())
            return int(val) if val == int(val) else val
        except (ValueError, TypeError):
            return s

    def _to_val(self, s: str):
        """Convert to number if possible, else string."""
        if isinstance(s, (int, float)):
            return s
        try:
            val = float(str(s).strip())
            return int(val) if val == int(val) else val
        except (ValueError, TypeError):
            low = str(s).strip().lower()
            if low in ("true", "yes"): return True
            if low in ("false", "no"): return False
            return str(s).strip()


    # ─────────────────────────────────────────
    # FILE I/O PARSING
    # ─────────────────────────────────────────

    def _try_file_operations(self, text):
        # READ: "read grades from grades.csv" / "load grades.csv as students"
        m = re.match(r"(?:read|load|import|open) (\w[\w.]*) from ([\w./\-]+)", text)
        if m:
            return ParsedIntent(Intent.FILE_READ, {"as_name": m.group(1), "filename": m.group(2)})

        m = re.match(r"(?:read|load|import|open) ([\w./\-]+\.(?:csv|json|txt))(?: as (\w+))?", text)
        if m:
            return ParsedIntent(Intent.FILE_READ, {"filename": m.group(1), "as_name": m.group(2)})

        # WRITE: "save employees to report.json" / "export grades as csv"
        m = re.match(r"(?:save|write|export|dump) (\w+) (?:to|as|into) ([\w./\-]+)", text)
        if m:
            return ParsedIntent(Intent.FILE_WRITE, {"data_name": m.group(1), "filename": m.group(2)})

        m = re.match(r"(?:save|write) [\"'](.+?)[\"'] to ([\w./\-]+)", text)
        if m:
            return ParsedIntent(Intent.FILE_WRITE, {"data_name": m.group(1), "filename": m.group(2), "literal": True})

        # APPEND: "append result to log.txt"
        m = re.match(r"append (\w+) to ([\w./\-]+)", text)
        if m:
            return ParsedIntent(Intent.FILE_APPEND, {"data_name": m.group(1), "filename": m.group(2)})

        # LIST: "show files" / "list files"
        if text in ("show files", "list files", "what files do i have", "files"):
            return ParsedIntent(Intent.FILE_LIST)

        # DELETE: "delete grades.csv"
        m = re.match(r"(?:delete|remove) file ([\w./\-]+)", text)
        if m:
            return ParsedIntent(Intent.FILE_DELETE, {"filename": m.group(1)})

        return None

    # ─────────────────────────────────────────
    # RULES & EVENTS PARSING
    # ─────────────────────────────────────────

    def _try_try_catch(self, text):
        """try: <body>, catch: <handler>"""
        m = re.match(r"try[:\s]+(.+?)[,\s]+catch[:\s]+(.+)", text)
        if m:
            return ParsedIntent(Intent.DOMAIN_CALL, {
                "op": "try_catch", "body": m.group(1).strip(), "handler": m.group(2).strip(), "raw": text})
        return None

    def _try_rules_events(self, text):
        # LIST RULES/EVENTS
        if text in ("show rules", "list rules", "what rules", "rules"):
            return ParsedIntent(Intent.LIST_RULES)
        if text in ("show events", "list events", "what events", "events"):
            return ParsedIntent(Intent.LIST_EVENTS)
        if text in ("show rules and events", "show all rules"):
            return ParsedIntent(Intent.LIST_RULES)

        # REMOVE RULE: "remove rule hot_alert" / "delete rule hot_alert"
        m = re.match(r"(?:remove|delete|disable) rule (\w+)", text)
        if m:
            return ParsedIntent(Intent.REMOVE_RULE, {"name": m.group(1)})

        m = re.match(r"(?:remove|delete|disable) event (\w+)", text)
        if m:
            return ParsedIntent(Intent.REMOVE_EVENT, {"name": m.group(1)})

        # WHENEVER / ALWAYS WHEN (rules)
        # "whenever temperature changes, if temperature > 30, turn on fan"
        # "always when x changes, print x"
        # "whenever pressure or temperature changes, check safety"
        # "rule hot_alert: whenever temp > 40, trigger alarm"
        for trigger in ["whenever ", "always when ", "any time ", "anytime ", "on change of ", "on any change to "]:
            if text.startswith(trigger):
                rest = text[len(trigger):]
                return self._parse_rule(rest, trigger.strip())

        m = re.match(r"rule (\w+)[:\s]+whenever (.+)", text)
        if m:
            return self._parse_rule(m.group(2), "whenever", name=m.group(1))

        m = re.match(r"rule (\w+)[:\s]+(.+)", text)
        if m:
            # Plain rule without trigger word — treat as "whenever anything"
            body = m.group(2)
            cond_parsed = self._parse_condition_only(body)
            return ParsedIntent(Intent.DEFINE_RULE, {
                "name": m.group(1),
                "watches": ["*"],
                "condition": cond_parsed,
                "action": body,
                "trigger_type": "always"
            })

        # WHEN (events — threshold triggers)
        # "when score exceeds 100, run celebration"
        # "when count reaches 0, trigger done"
        # "when temperature is above 50, turn on emergency_cooling"
        if text.startswith("when "):
            rest = text[5:]
            return self._parse_event(rest)

        return None

    def _parse_rule(self, text: str, trigger_word: str, name: str = None) -> ParsedIntent:
        """Parse the body of a rule definition."""
        import hashlib
        # Isolate watched variables
        # "temperature changes, if temperature > 30, turn on fan"
        # "x or y changes, print x"

        watches = []
        action_text = text
        condition = None

        # Extract watch list before "changes" / "is updated" / "is set"
        m = re.match(r"([\w\s,]+?) (?:changes?|is updated|is set|updates?|is modified)[,\s]+(.+)", text)
        if m:
            watch_text = m.group(1)
            rest       = m.group(2).strip()
            watches = [w.strip() for w in re.split(r",\s*|\s+or\s+|\s+and\s+", watch_text) if w.strip()]

            # Split condition from action
            for sep in ["if ", "when ", "and if "]:
                if rest.startswith(sep):
                    # Find the action after the condition
                    inner = rest[len(sep):]
                    for a_sep in [", do ", ", then ", ", "]:
                        if a_sep in inner:
                            cond_text, action_text = inner.rsplit(a_sep, 1)
                            condition = self._parse_condition(cond_text.strip())
                            break
                    else:
                        action_text = rest
                    break
            else:
                action_text = rest
        else:
            # No "changes" keyword — try "whenever X > 30, do Y"
            watches = ["*"]
            for sep in [", do ", ", then ", ", "]:
                if sep in text:
                    cond_text, action_text = text.rsplit(sep, 1)
                    condition = self._parse_condition(cond_text.strip())
                    break
            else:
                action_text = text

        if not name:
            # Auto-generate name from action
            slug = re.sub(r"\W+", "_", action_text[:30]).strip("_")
            name = f"rule_{slug}" if slug else f"rule_{abs(hash(text)) % 10000}"

        trigger_type = "once" if "once" in trigger_word else "whenever"

        return ParsedIntent(Intent.DEFINE_RULE, {
            "name": name,
            "watches": watches,
            "condition": condition,
            "action": action_text.strip(),
            "trigger_type": trigger_type,
        })

    def _parse_event(self, text: str) -> ParsedIntent:
        """Parse a 'when X condition, do Y' event definition."""
        import re as _re
        # "score exceeds 100, run celebration"
        # "temperature is above 50, turn on emergency_cooling"
        # "count reaches 0, trigger done"

        for sep in [", do ", ", then ", ", run ", ", trigger ", ", "]:
            if sep in text:
                cond_part, action_part = text.rsplit(sep, 1)
                action_part = (sep.strip() + " " + action_part.strip()).strip(", ")

                # Normalize "exceeds N" → "> N", "reaches N" → ">= N"
                cond_normalized = cond_part
                cond_normalized = _re.sub(r"exceeds?\s+", "> ", cond_normalized)
                cond_normalized = _re.sub(r"reaches?\s+", "is equal to ", cond_normalized)
                cond_normalized = _re.sub(r"drops? below\s+", "< ", cond_normalized)
                cond_normalized = _re.sub(r"drops? to\s+", "<= ", cond_normalized)
                cond_normalized = _re.sub(r"falls? below\s+", "< ", cond_normalized)
                cond_normalized = _re.sub(r"hits?\s+", "is equal to ", cond_normalized)
                cond_normalized = _re.sub(r"becomes?\s+", "is equal to ", cond_normalized)
                cond_normalized = _re.sub(r"goes? above\s+", "> ", cond_normalized)
                cond_normalized = _re.sub(r"goes? below\s+", "< ", cond_normalized)

                cond = self._parse_condition(cond_normalized.strip())

                if cond:
                    # Extract watched variables from condition
                    watches = self._extract_watch_vars(cond)
                    name_slug = _re.sub(r"\W+", "_", cond_part[:25]).strip("_")
                    name = f"event_{name_slug}"

                    return ParsedIntent(Intent.DEFINE_EVENT, {
                        "name": name,
                        "watches": watches,
                        "condition": cond,
                        "action": action_part.strip(),
                        "repeatable": True,
                    })
        return None

    def _extract_watch_vars(self, condition: dict) -> list:
        """Extract variable names referenced in a condition tree."""
        if not condition:
            return []
        ctype = condition.get("type")
        if ctype == "COMPARISON":
            return [condition.get("variable", "")]
        if ctype in ("AND", "OR"):
            return (self._extract_watch_vars(condition.get("left")) +
                    self._extract_watch_vars(condition.get("right")))
        if ctype == "NOT":
            return self._extract_watch_vars(condition.get("operand"))
        return []

    def _parse_condition_only(self, text: str) -> dict:
        """Try to extract just the condition from mixed text."""
        m = re.match(r"if (.+?), (.+)", text)
        if m:
            return self._parse_condition(m.group(1))
        return self._parse_condition(text)


    # ─────────────────────────────────────────
    # MULTI-LINE PROGRAM
    # ─────────────────────────────────────────

    def _try_program(self, text: str):
        """Detect multi-statement programs separated by ; or newlines."""
        stripped = text.strip()

        # Split on semicolons or real newlines
        lines = []
        if ";" in stripped:
            lines = [l.strip() for l in stripped.split(";") if l.strip()]
        elif "\n" in stripped:
            lines = [l.strip() for l in stripped.split("\n") if l.strip()]

        if len(lines) >= 2:
            return ParsedIntent(Intent.PROGRAM, {"lines": lines})

        return None

    # ─────────────────────────────────────────
    # STRING INTERPOLATION HELPER
    # ─────────────────────────────────────────

    def _interpolate(self, text: str) -> str:
        """Replace {varname} with memory values in a string."""
        import re
        def replacer(m):
            name = m.group(1)
            val = self.memory.get_variable(name)
            if val is None:
                val = self.memory.resolve(name)
            return str(val) if val is not None else m.group(0)
        return re.sub(r"\{(\w+)\}", replacer, text)
