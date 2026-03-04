# mlang/clarifier/clarifier.py
# MLang Clarifier — detects ambiguity and asks smart questions
# Once the user answers, MLang remembers forever and never asks again.

import re
from memory.memory import Memory
from parser.parser import Intent, ParsedIntent, COMPARISON_MAP


class Clarifier:
    def __init__(self, memory: Memory):
        self.memory = memory

    # ─────────────────────────────────────────
    # MAIN ENTRY — check if clarification needed
    # ─────────────────────────────────────────

    def needs_clarification(self, parsed: ParsedIntent) -> bool:
        """
        Returns True if the intent has something we can't resolve yet.
        """
        if parsed.intent_type == Intent.UNKNOWN:
            return True

        if parsed.intent_type == Intent.CONDITION:
            return self._condition_has_ambiguity(parsed.data.get("condition"))

        if parsed.intent_type == Intent.ARITHMETIC:
            name = parsed.data.get("name")
            if not self.memory.has_variable(name):
                return True

        if parsed.intent_type == Intent.GET_VARIABLE:
            name = parsed.data.get("name")
            if not self.memory.has_variable(name):
                return True

        return False

    # ─────────────────────────────────────────
    # CLARIFY — ask questions and resolve
    # Returns updated ParsedIntent once resolved
    # ─────────────────────────────────────────

    def clarify(self, parsed: ParsedIntent) -> ParsedIntent:
        """
        Ask the user for clarification and return the resolved intent.
        """

        # Totally unknown input
        if parsed.intent_type == Intent.UNKNOWN:
            original = parsed.data.get("original", "")
            print(f"\n[MLang] I didn't quite understand that.")
            print(f"[MLang] You said: \"{original}\"")
            print(f"[MLang] Could you rephrase it? For example:")
            print(f"         - \"set temperature to 35\"")
            print(f"         - \"if temperature is above 30, turn on fan\"")
            print(f"         - \"what is temperature\"")
            return None

        # Condition has ambiguous phrases
        if parsed.intent_type == Intent.CONDITION:
            resolved = self._resolve_condition_ambiguity(parsed)
            return resolved

        # Arithmetic on unknown variable
        if parsed.intent_type == Intent.ARITHMETIC:
            name = parsed.data.get("name")
            if not self.memory.has_variable(name):
                print(f"\n[MLang] I don't know what \"{name}\" is yet.")
                value = self._ask_for_value(f"What is the current value of {name}?")
                if value is not None:
                    self.memory.set_variable(name, value)
                    print(f"[MLang] Got it. {name} = {value}")
            return parsed

        # Asked for unknown variable
        if parsed.intent_type == Intent.GET_VARIABLE:
            name = parsed.data.get("name")
            if not self.memory.has_variable(name):
                print(f"\n[MLang] I don't have a value for \"{name}\" yet.")
                print(f"[MLang] Try saying: \"the {name} is 35\" first.")
            return None

        return parsed

    # ─────────────────────────────────────────
    # CONDITION AMBIGUITY
    # ─────────────────────────────────────────

    def _condition_has_ambiguity(self, condition: dict) -> bool:
        """Recursively check if condition tree has unresolvable parts."""
        if not condition:
            return False

        ctype = condition.get("type")

        if ctype == "COMPARISON":
            variable = condition.get("variable", "")
            value    = condition.get("value")
            # Ambiguous if variable is vague (not a known variable name or common word)
            if self._is_vague_phrase(variable):
                return True
            # Ambiguous if value is a word (not a number) and not a known variable
            if isinstance(value, str) and not self.memory.has_variable(value):
                return True
            return False

        if ctype in ("AND", "OR"):
            return (
                self._condition_has_ambiguity(condition.get("left")) or
                self._condition_has_ambiguity(condition.get("right"))
            )

        if ctype == "NOT":
            return self._condition_has_ambiguity(condition.get("operand"))

        return False

    def _resolve_condition_ambiguity(self, parsed: ParsedIntent) -> ParsedIntent:
        """Walk the condition tree and resolve any ambiguities by asking the user."""
        condition = parsed.data.get("condition")
        resolved_condition = self._resolve_tree(condition)
        if resolved_condition:
            parsed.data["condition"] = resolved_condition
            return parsed
        return None

    def _resolve_tree(self, condition: dict) -> dict:
        """Recursively resolve ambiguous parts of a condition tree."""
        if not condition:
            return None

        ctype = condition.get("type")

        if ctype == "COMPARISON":
            return self._resolve_comparison(condition)

        if ctype in ("AND", "OR"):
            left  = self._resolve_tree(condition.get("left"))
            right = self._resolve_tree(condition.get("right"))
            if left and right:
                return {"type": ctype, "left": left, "right": right}
            return None

        if ctype == "NOT":
            operand = self._resolve_tree(condition.get("operand"))
            if operand:
                return {"type": "NOT", "operand": operand}
            return None

        return condition

    def _resolve_comparison(self, comparison: dict) -> dict:
        """Resolve a single comparison, asking if anything is vague."""
        variable = comparison.get("variable", "")
        operator = comparison.get("operator")
        value    = comparison.get("value")
        resolved_from = comparison.get("resolved_from")

        # Already resolved via semantic rule
        if resolved_from:
            return comparison

        # Variable is vague (like "it", "that", "the temperature level")
        if self._is_vague_phrase(variable):
            print(f"\n[MLang] I'm not sure what \"{variable}\" refers to.")
            variable = self._ask_for_variable_name(variable)
            if not variable:
                return None

        # Value is a word and we don't know what it means as a variable
        if isinstance(value, str) and not self.memory.has_variable(value):
            # The whole phrase might be a semantic shortcut like "too hot"
            phrase = f"{variable} {self._operator_to_english(operator)} {value}"
            print(f"\n[MLang] I'm not sure what you mean by \"{value}\" as a comparison value.")
            resolved_value = self._ask_for_value(
                f"What number should \"{value}\" mean for {variable}?"
            )
            if resolved_value is None:
                return None
            value = resolved_value

        # Operator might be missing (very rare but handle it)
        if not operator:
            print(f"\n[MLang] How should I compare \"{variable}\"?")
            operator = self._ask_for_operator()
            if not operator:
                return None

        # Ask for value if it's 0 or None and variable isn't in memory
        if value is None:
            print(f"\n[MLang] What value should I compare \"{variable}\" against?")
            value = self._ask_for_value(f"Enter value for {variable}:")
            if value is None:
                return None

        return {
            "type": "COMPARISON",
            "variable": variable,
            "operator": operator,
            "value": value
        }

    # ─────────────────────────────────────────
    # SEMANTIC AMBIGUITY (phrases like "too hot")
    # ─────────────────────────────────────────

    def resolve_semantic_phrase(self, phrase: str) -> dict:
        """
        Ask the user what a vague phrase means and save it.
        e.g. "too hot" → temperature > 30
        Returns the resolved comparison dict or None.
        """
        # Check if already known
        rule = self.memory.get_semantic_rule(phrase)
        if rule:
            return {
                "type": "COMPARISON",
                "variable": rule["variable"],
                "operator": rule["operator"],
                "value": rule["value"],
                "resolved_from": phrase
            }

        print(f"\n[MLang] I need to understand what \"{phrase}\" means.")

        # Ask for variable
        variable = self._ask(f"  Which variable does \"{phrase}\" refer to?")
        if not variable:
            return None
        variable = variable.strip().lower()

        # Ask for comparison
        print(f"  How should I compare \"{variable}\"?")
        print(f"  Options: greater than, less than, equal to, at least, at most")
        comparison_input = self._ask("  Your choice: ").strip().lower()
        operator = self._match_operator(comparison_input)
        if not operator:
            print(f"[MLang] I didn't recognise that comparison. Try: greater than, less than, equal to")
            return None

        # Ask for value
        value = self._ask_for_value(f"  What number? ({variable} {self._operator_to_english(operator)} ???)")
        if value is None:
            return None

        # Save it so we never ask again
        self.memory.set_semantic_rule(phrase, variable, operator, value)
        print(f"[MLang] Got it. I'll remember: \"{phrase}\" means {variable} {self._operator_to_english(operator)} {value}")

        return {
            "type": "COMPARISON",
            "variable": variable,
            "operator": operator,
            "value": value,
            "resolved_from": phrase
        }

    # ─────────────────────────────────────────
    # HELPERS — asking questions
    # ─────────────────────────────────────────

    def _ask(self, question: str) -> str:
        """Ask the user a question and return their answer."""
        try:
            return input(f"[MLang] {question} ").strip()
        except (EOFError, KeyboardInterrupt):
            return ""

    def _ask_for_value(self, question: str):
        """Ask user for a number. Returns float/int or None."""
        answer = self._ask(question)
        try:
            val = float(answer)
            return int(val) if val == int(val) else val
        except ValueError:
            print(f"[MLang] That doesn't look like a number. Let's skip this for now.")
            return None

    def _ask_for_variable_name(self, vague: str) -> str:
        """Ask user which variable a vague reference points to."""
        known = list(self.memory.all_variables().keys())
        if known:
            print(f"[MLang] Known variables: {', '.join(known)}")
        answer = self._ask(f"Which variable does \"{vague}\" refer to?")
        return answer.strip().lower() if answer else None

    def _ask_for_operator(self) -> str:
        """Ask user for a comparison operator."""
        print("[MLang] Options: greater than, less than, equal to, at least, at most, not equal to")
        answer = self._ask("How to compare?").strip().lower()
        return self._match_operator(answer)

    def _match_operator(self, text: str) -> str:
        """Match user's operator description to a symbol."""
        for phrase, symbol in COMPARISON_MAP:
            if phrase in text or text in phrase:
                return symbol
        # Direct symbol input
        if text in [">", "<", "==", "!=", ">=", "<="]:
            return text
        return None

    # ─────────────────────────────────────────
    # HELPERS — checking vagueness
    # ─────────────────────────────────────────

    def _is_vague_phrase(self, text: str) -> bool:
        """Check if a variable name is too vague to resolve."""
        vague_words = {
            "it", "that", "this", "there", "here", "thing",
            "the thing", "the value", "things", "stuff"
        }
        return text.strip().lower() in vague_words

    def _operator_to_english(self, op: str) -> str:
        """Convert operator symbol back to English."""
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
    # DETECT VAGUE CONDITION PHRASES
    # (called from executor when a phrase wasn't parsed)
    # ─────────────────────────────────────────

    def detect_vague_phrases(self, text: str) -> list:
        """
        Find phrases in the text that look like semantic shortcuts.
        e.g. "too hot", "very cold", "too humid"
        Returns list of vague phrases found.
        """
        vague_patterns = [
            r"too \w+",
            r"very \w+",
            r"quite \w+",
            r"really \w+",
            r"extremely \w+",
            r"not \w+ enough",
        ]
        found = []
        for pattern in vague_patterns:
            matches = re.findall(pattern, text.lower())
            found.extend(matches)
        return found
