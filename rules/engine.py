"""
Rule Engine
Provides a registry of lint rules, custom rule support, severity filtering,
and auto-fix suggestion generation.
"""

import ast
import re
from dataclasses import dataclass, field
from typing import List, Callable, Dict, Optional, Any
from enum import Enum


class Severity(Enum):
    INFO     = 0
    LOW      = 1
    MEDIUM   = 2
    HIGH     = 3
    CRITICAL = 4

    @classmethod
    def from_str(cls, s: str) -> 'Severity':
        return cls[s.upper()]

    def __lt__(self, other): return self.value < other.value
    def __le__(self, other): return self.value <= other.value


@dataclass
class RuleViolation:
    rule_id:    str
    message:    str
    line:       int
    col:        int
    severity:   Severity
    category:   str
    suggestion: Optional[str] = None
    auto_fix:   Optional[str] = None    # Replacement text (if safe to auto-apply)
    context:    Optional[str] = None    # Snippet from source

    def to_dict(self) -> dict:
        return {
            'rule_id':    self.rule_id,
            'message':    self.message,
            'line':       self.line,
            'col':        self.col,
            'severity':   self.severity.name,
            'category':   self.category,
            'suggestion': self.suggestion,
            'auto_fix':   self.auto_fix,
        }


RuleFunction = Callable[[ast.AST, str], List[RuleViolation]]


@dataclass
class Rule:
    id:          str
    name:        str
    description: str
    category:    str
    severity:    Severity
    fn:          RuleFunction
    enabled:     bool = True
    tags:        List[str] = field(default_factory=list)


class RuleRegistry:
    """
    Central registry for all analysis rules.
    Rules can be registered programmatically or loaded from config.
    """

    def __init__(self):
        self._rules: Dict[str, Rule] = {}
        self._register_builtin_rules()

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def register(self, rule: Rule):
        self._rules[rule.id] = rule

    def run(self, tree: ast.AST, source: str,
            min_severity: Severity = Severity.INFO) -> List[RuleViolation]:
        violations = []
        for rule in self._rules.values():
            if not rule.enabled:
                continue
            if rule.severity < min_severity:
                continue
            try:
                found = rule.fn(tree, source)
                violations.extend(found)
            except Exception:
                pass  # Rule errors must not crash the whole pipeline
        return sorted(violations, key=lambda v: (v.line, v.severity.value))

    def enable(self, *rule_ids: str):
        for rid in rule_ids:
            if rid in self._rules:
                self._rules[rid].enabled = True

    def disable(self, *rule_ids: str):
        for rid in rule_ids:
            if rid in self._rules:
                self._rules[rid].enabled = False

    def by_category(self, category: str) -> List[Rule]:
        return [r for r in self._rules.values() if r.category == category]

    # ------------------------------------------------------------------ #
    #  Built-in rules                                                      #
    # ------------------------------------------------------------------ #

    def _register_builtin_rules(self):

        # ---- Style rules -------------------------------------------- #

        self.register(Rule(
            id='STY-001', name='print_statement',
            description="print() used — use logging in production code",
            category='Style', severity=Severity.LOW,
            tags=['style', 'debug'],
            fn=lambda tree, src: [
                RuleViolation('STY-001',
                    f"print() found — consider replacing with logging.info/debug",
                    n.lineno, n.col_offset, Severity.LOW, 'Style',
                    suggestion="import logging; logging.info(...)",
                    auto_fix=f"logging.info({ast.unparse(n.args[0]) if n.args else '...'})",
                    context=src.splitlines()[n.lineno-1].strip() if n.lineno <= len(src.splitlines()) else ''
                )
                for n in ast.walk(tree)
                if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name) and n.func.id == 'print'
            ]
        ))

        self.register(Rule(
            id='STY-002', name='long_line',
            description="Line exceeds 120 characters",
            category='Style', severity=Severity.INFO,
            tags=['style', 'readability'],
            fn=lambda tree, src: [
                RuleViolation('STY-002',
                    f"Line {i+1} is {len(line)} characters (max 120)",
                    i+1, 121, Severity.INFO, 'Style',
                    suggestion="Break the line using parentheses or string concatenation"
                )
                for i, line in enumerate(src.splitlines()) if len(line) > 120
            ]
        ))

        self.register(Rule(
            id='STY-003', name='missing_docstring',
            description="Public function/class missing docstring",
            category='Documentation', severity=Severity.LOW,
            tags=['documentation'],
            fn=lambda tree, src: [
                RuleViolation('STY-003',
                    f"'{n.name}' has no docstring",
                    n.lineno, n.col_offset, Severity.LOW, 'Documentation',
                    suggestion=f'Add a docstring: """\nDescribe what {n.name} does.\n"""',
                )
                for n in ast.walk(tree)
                if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef))
                and not (n.body and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant))
                and not n.name.startswith('_')
            ]
        ))

        self.register(Rule(
            id='STY-004', name='too_many_returns',
            description="Function has more than 3 return statements",
            category='Complexity', severity=Severity.MEDIUM,
            tags=['complexity', 'readability'],
            fn=lambda tree, src: [
                RuleViolation('STY-004',
                    f"'{n.name}' has {sum(1 for s in ast.walk(n) if isinstance(s, ast.Return))} return statements",
                    n.lineno, n.col_offset, Severity.MEDIUM, 'Complexity',
                    suggestion="Refactor to reduce the number of exit points"
                )
                for n in ast.walk(tree)
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                and sum(1 for s in ast.walk(n) if isinstance(s, ast.Return)) > 3
            ]
        ))

        # ---- Bug detection rules ------------------------------------ #

        self.register(Rule(
            id='BUG-001', name='except_pass',
            description="Empty except block swallows exceptions silently",
            category='Bug Risk', severity=Severity.HIGH,
            tags=['bug', 'exceptions'],
            fn=lambda tree, src: [
                RuleViolation('BUG-001',
                    "Empty 'except: pass' silently swallows all exceptions",
                    n.lineno, n.col_offset, Severity.HIGH, 'Bug Risk',
                    suggestion="At minimum, log the exception: except Exception as e: logger.exception(e)"
                )
                for n in ast.walk(tree)
                if isinstance(n, ast.ExceptHandler)
                and all(isinstance(s, ast.Pass) for s in n.body)
            ]
        ))

        self.register(Rule(
            id='BUG-002', name='shadowing_builtin',
            description="Variable name shadows a Python builtin",
            category='Bug Risk', severity=Severity.MEDIUM,
            tags=['bug', 'naming'],
            fn=lambda tree, src: _check_builtin_shadowing(tree, src)
        ))

        self.register(Rule(
            id='BUG-003', name='comparison_to_literal_bool',
            description="Redundant comparison to True/False",
            category='Bug Risk', severity=Severity.LOW,
            tags=['style', 'readability'],
            fn=lambda tree, src: [
                RuleViolation('BUG-003',
                    f"Redundant comparison: 'if x == {ast.unparse(c)}:' — use truthiness directly",
                    n.lineno, n.col_offset, Severity.LOW, 'Bug Risk',
                    auto_fix=f"if {ast.unparse(n.left)}:"
                )
                for n in ast.walk(tree)
                if isinstance(n, ast.Compare)
                and len(n.ops) == 1 and isinstance(n.ops[0], ast.Eq)
                and len(n.comparators) == 1
                for c in [n.comparators[0]]
                if isinstance(c, ast.Constant) and isinstance(c.value, bool)
            ]
        ))

        self.register(Rule(
            id='BUG-004', name='unreachable_after_return',
            description="Code following a return statement is unreachable",
            category='Dead Code', severity=Severity.MEDIUM,
            tags=['dead-code'],
            fn=lambda tree, src: _check_code_after_return(tree, src)
        ))

        self.register(Rule(
            id='BUG-005', name='deprecated_api',
            description="Usage of deprecated Python stdlib APIs",
            category='Compatibility', severity=Severity.MEDIUM,
            tags=['compatibility'],
            fn=lambda tree, src: _check_deprecated_apis(tree, src)
        ))


# ------------------------------------------------------------------ #
#  Complex rule helpers (can't be inline lambdas)                     #
# ------------------------------------------------------------------ #

PYTHON_BUILTINS = frozenset({
    'list', 'dict', 'set', 'tuple', 'str', 'int', 'float', 'bool', 'type',
    'id', 'len', 'input', 'open', 'print', 'range', 'map', 'filter',
    'zip', 'sum', 'min', 'max', 'abs', 'all', 'any', 'hash', 'iter',
    'next', 'vars', 'dir', 'help', 'format', 'repr', 'bytes', 'object',
})

DEPRECATED_APIS = {
    'asyncio.coroutine':  'Use async def instead (removed in Python 3.11)',
    'cgi':                'cgi module deprecated in Python 3.11',
    'pipes':              'pipes module deprecated in Python 3.11',
    'aifc':               'aifc module deprecated in Python 3.11',
    'distutils':          'Use setuptools instead (removed in Python 3.12)',
    'imp':                'Use importlib instead (removed in Python 3.12)',
    'optparse':           'Use argparse instead',
}


def _check_builtin_shadowing(tree: ast.AST, src: str) -> List[RuleViolation]:
    violations = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in PYTHON_BUILTINS:
                    violations.append(RuleViolation(
                        'BUG-002',
                        f"'{target.id}' shadows the Python builtin",
                        node.lineno, node.col_offset, Severity.MEDIUM, 'Bug Risk',
                        suggestion=f"Rename to something like '{target.id}_value' or '{target.id}_data'",
                        auto_fix=None
                    ))
    return violations


def _check_code_after_return(tree: ast.AST, src: str) -> List[RuleViolation]:
    violations = []
    lines = src.splitlines()
    for func in ast.walk(tree):
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for block in [func.body] + [
            h.body for n in ast.walk(func) if isinstance(n, (ast.If, ast.For, ast.While))
            for h in ([n] if hasattr(n, 'body') else [])
        ]:
            found_return = False
            for stmt in block:
                if found_return and not isinstance(stmt, (ast.FunctionDef, ast.ClassDef)):
                    line = getattr(stmt, 'lineno', 0)
                    snippet = lines[line - 1].strip() if line and line <= len(lines) else ''
                    violations.append(RuleViolation(
                        'BUG-004',
                        f"Unreachable statement in '{func.name}'",
                        line, getattr(stmt, 'col_offset', 0),
                        Severity.MEDIUM, 'Dead Code',
                        suggestion="Remove the unreachable statement",
                        context=snippet
                    ))
                if isinstance(stmt, ast.Return):
                    found_return = True
    return violations


def _check_deprecated_apis(tree: ast.AST, src: str) -> List[RuleViolation]:
    violations = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mod = node.module if isinstance(node, ast.ImportFrom) else None
            for alias in node.names:
                name = mod or alias.name
                for dep, msg in DEPRECATED_APIS.items():
                    if name.startswith(dep):
                        violations.append(RuleViolation(
                            'BUG-005',
                            f"Deprecated module '{name}': {msg}",
                            node.lineno, node.col_offset,
                            Severity.MEDIUM, 'Compatibility',
                            suggestion=msg
                        ))
    return violations
