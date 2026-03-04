# mlang/parser/router.py
# MLang v3 Router — recognizes compute/domain intents and routes to stdlib
# Deterministic: same input → same route, always.

import re
from stdlib.domains import STDLIB


COMPUTE_VERBS = [
    "compute", "calculate", "find", "what is", "what's", "give me",
    "tell me", "show me", "evaluate", "solve", "work out", "figure out",
    "how much", "how many", "convert", "turn", "transform",
    "get", "determine", "measure", "what are"
]

# Junk words that appear between op name and its arguments
JUNK_WORDS = {
    "the","a","an","of","for","from","in","at","by","with",
    "is","are","was","be","using","give","me","us","please",
    "much","many","that","this","these","those","it","its",
    "my","our","your","their","circle","square","rectangle",
    "triangle","sphere","cube","cylinder","cone","value","result",
    "answer","number","amount","quantity",
}


class Router:
    def __init__(self):
        self._op_keys = STDLIB.all_names()
        self._alias_map = {}
        for key in self._op_keys:
            # register "key" and "key with spaces"
            self._alias_map[key] = key
            self._alias_map[key.replace("_", " ")] = key

    def route(self, text: str):
        cleaned = text.lower().strip().rstrip("?.")

        # Strip leading compute verb
        body = cleaned
        for verb in sorted(COMPUTE_VERBS, key=len, reverse=True):
            if body.startswith(verb + " ") or body == verb:
                body = body[len(verb):].strip()
                break

        # Try to find op alias in body
        op_key, args = self._match_op_and_args(body)
        if op_key:
            return {"op": op_key, "args": args, "raw": text}

        # If body stripping removed too much (zero-arg ops), try original cleaned text
        if not op_key:
            op_key, args = self._match_op_and_args(cleaned)
            if op_key:
                return {"op": op_key, "args": args, "raw": text}

        # Bare math expression
        if re.search(r'[\+\-\*/\^]|sin\b|cos\b|tan\b|sqrt\b|log\b|ln\b|exp\b', cleaned):
            entry = STDLIB.lookup("evaluate")
            if entry:
                try:
                    result = entry["fn"](cleaned)
                    if result is not None and not str(result).startswith("[eval"):
                        return {"op": "__expr__", "args": [cleaned], "raw": text, "result": result}
                except Exception:
                    pass

        return None

    def _match_op_and_args(self, body: str):
        # Try longest alias first — prefer multi-word aliases
        for alias in sorted(self._alias_map.keys(), key=len, reverse=True):
            # Require word-boundary match to avoid "e" matching "the"
            pattern = r"(?<![a-z])" + re.escape(alias) + r"(?![a-z])"
            if not re.search(pattern, body):
                continue

            op_key = self._alias_map[alias]
            entry = STDLIB.lookup(op_key)
            expected = entry.get("args", "variadic") if entry else "variadic"

            # Remove the alias from body
            rest = re.sub(pattern, "", body, count=1).strip()
            # Strip leading prepositions
            rest = re.sub(r"^\s*(of|for|from|to|between|at|by|with|on|using)\s+", "", rest)
            args = self._extract_nums(rest)

            # Accept match if: op needs 0 args, or we got args
            if expected == 0 or args:
                return op_key, args

        return None, []

    def _extract_nums(self, text: str) -> list:
        """Extract numbers from text in order. Ignores junk words."""
        nums = re.findall(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", text)
        result = []
        for n in nums:
            try:
                val = float(n)
                try:
                    result.append(int(val) if val == int(val) else val)
                except (OverflowError, ValueError):
                    result.append(val)  # keep as float if too large for int
            except ValueError:
                pass
        if result:
            return result
        # No numbers — try meaningful string tokens (for string ops)
        tokens = [w for w in text.split() if w not in JUNK_WORDS and len(w) > 1]
        return tokens if tokens else []

    def describe_op(self, op_key: str) -> str:
        entry = STDLIB.lookup(op_key)
        return entry["desc"] if entry else op_key
