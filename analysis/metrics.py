"""
Code Metrics & Complexity Analysis
Computes: Cyclomatic complexity, Halstead metrics, Maintainability Index,
          Lines of Code, duplication index, and per-function scores.
"""

import ast
import math
from dataclasses import dataclass, field
from typing import List, Dict, Optional


@dataclass
class FunctionMetrics:
    name:               str
    line:               int
    loc:                int          # Lines of code (non-blank, non-comment)
    cyclomatic:         int          # McCabe cyclomatic complexity
    cognitive:          int          # Cognitive complexity (Sonarqube-style)
    n_params:           int
    n_returns:          int
    halstead_volume:    float
    halstead_difficulty: float
    maintainability:    float        # 0-100, higher is better
    max_nesting:        int
    issues:             List[str]    = field(default_factory=list)

    @property
    def grade(self) -> str:
        if self.cyclomatic <= 5:  return 'A'
        if self.cyclomatic <= 10: return 'B'
        if self.cyclomatic <= 20: return 'C'
        if self.cyclomatic <= 30: return 'D'
        return 'F'


@dataclass
class ModuleMetrics:
    total_lines:        int
    code_lines:         int
    comment_lines:      int
    blank_lines:        int
    docstring_lines:    int
    comment_ratio:      float
    avg_cyclomatic:     float
    max_cyclomatic:     int
    maintainability:    float
    n_functions:        int
    n_classes:          int
    duplication_score:  float        # 0.0–1.0 (fraction of duplicate lines)
    function_metrics:   List[FunctionMetrics] = field(default_factory=list)


# ------------------------------------------------------------------ #
#  Complexity visitor                                                  #
# ------------------------------------------------------------------ #

# Nodes that add +1 to cyclomatic complexity
CYCLOMATIC_NODES = (
    ast.If, ast.While, ast.For, ast.ExceptHandler,
    ast.With, ast.Assert, ast.comprehension,
)

# Nodes that raise cognitive complexity (with nesting multiplier)
COGNITIVE_BRANCH_NODES = (ast.If, ast.While, ast.For, ast.ExceptHandler)
COGNITIVE_FLAT_NODES   = (ast.And, ast.Or)


class ComplexityVisitor(ast.NodeVisitor):
    def __init__(self):
        self._cyclomatic  = 1   # baseline
        self._cognitive   = 0
        self._nesting     = 0
        self._max_nesting = 0
        self._n_returns   = 0
        self._n_params    = 0

    def measure(self, func_node) -> tuple:
        self._n_params = (
            len(func_node.args.args)
            + len(func_node.args.posonlyargs)
            + len(func_node.args.kwonlyargs)
        )
        self.generic_visit(func_node)
        return (
            self._cyclomatic,
            self._cognitive,
            self._n_returns,
            self._max_nesting,
        )

    def visit_If(self, node):
        self._cyclomatic += 1
        self._cognitive  += 1 + self._nesting
        self._nesting    += 1
        self._max_nesting = max(self._max_nesting, self._nesting)
        self.generic_visit(node)
        self._nesting    -= 1

    def visit_IfExp(self, node):   # Ternary
        self._cyclomatic += 1
        self._cognitive  += 1
        self.generic_visit(node)

    def visit_While(self, node):
        self._cyclomatic += 1
        self._cognitive  += 1 + self._nesting
        self._nesting    += 1
        self._max_nesting = max(self._max_nesting, self._nesting)
        self.generic_visit(node)
        self._nesting    -= 1

    def visit_For(self, node):
        self._cyclomatic += 1
        self._cognitive  += 1 + self._nesting
        self._nesting    += 1
        self._max_nesting = max(self._max_nesting, self._nesting)
        self.generic_visit(node)
        self._nesting    -= 1

    def visit_ExceptHandler(self, node):
        self._cyclomatic += 1
        self._cognitive  += 1
        self.generic_visit(node)

    def visit_With(self, node):
        self._cyclomatic += 1
        self.generic_visit(node)

    def visit_Assert(self, node):
        self._cyclomatic += 1
        self.generic_visit(node)

    def visit_BoolOp(self, node):
        self._cyclomatic += len(node.values) - 1
        self._cognitive  += 1
        self.generic_visit(node)

    def visit_Return(self, node):
        self._n_returns += 1
        self.generic_visit(node)


# ------------------------------------------------------------------ #
#  Halstead metrics                                                    #
# ------------------------------------------------------------------ #

HALSTEAD_OPERATORS = frozenset({
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
    ast.BitAnd, ast.BitOr, ast.BitXor, ast.LShift, ast.RShift,
    ast.And, ast.Or, ast.Not, ast.Invert,
    ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
    ast.Is, ast.IsNot, ast.In, ast.NotIn,
    ast.USub, ast.UAdd,
})


def halstead_metrics(func_node) -> tuple:
    operators, operands = {}, {}
    for node in ast.walk(func_node):
        t = type(node)
        if t in HALSTEAD_OPERATORS:
            operators[t.__name__] = operators.get(t.__name__, 0) + 1
        elif isinstance(node, ast.Name):
            operands[node.id] = operands.get(node.id, 0) + 1
        elif isinstance(node, ast.Constant):
            key = repr(node.value)
            operands[key] = operands.get(key, 0) + 1
        elif isinstance(node, ast.FunctionDef):
            operators[f'def_{node.name}'] = operators.get(f'def_{node.name}', 0) + 1
        elif isinstance(node, ast.Attribute):
            operands[node.attr] = operands.get(node.attr, 0) + 1

    n1 = len(operators)     # unique operators
    n2 = len(operands)      # unique operands
    N1 = sum(operators.values())   # total operators
    N2 = sum(operands.values())    # total operands

    if n1 == 0 or n2 == 0:
        return 0.0, 0.0

    vocabulary = n1 + n2
    length     = N1 + N2
    volume     = length * math.log2(vocabulary) if vocabulary > 0 else 0
    difficulty = (n1 / 2) * (N2 / n2) if n2 > 0 else 0
    return round(volume, 1), round(difficulty, 1)


# ------------------------------------------------------------------ #
#  Maintainability Index                                               #
# ------------------------------------------------------------------ #

def maintainability_index(loc: int, cyclomatic: int, halstead_volume: float) -> float:
    """
    Visual Studio variant of the Maintainability Index (0–100).
    MI = max(0, (171 - 5.2*ln(HV) - 0.23*CC - 16.2*ln(LOC)) * 100/171)
    """
    hv  = max(halstead_volume, 1)
    loc = max(loc, 1)
    raw = 171 - 5.2 * math.log(hv) - 0.23 * cyclomatic - 16.2 * math.log(loc)
    return round(max(0.0, min(100.0, raw * 100 / 171)), 1)


# ------------------------------------------------------------------ #
#  Main metrics calculator                                             #
# ------------------------------------------------------------------ #

class MetricsCalculator:

    def __init__(self, source: str):
        self.source = source
        self.lines  = source.splitlines()

    def calculate(self, tree: ast.Module) -> ModuleMetrics:
        func_metrics = [self._function_metrics(n)
                        for n in ast.walk(tree)
                        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]

        line_stats  = self._line_stats()
        duplication = self._duplication_score()
        avg_cc  = (sum(f.cyclomatic for f in func_metrics) / len(func_metrics)
                   if func_metrics else 1.0)
        max_cc  = max((f.cyclomatic for f in func_metrics), default=1)
        avg_mi  = (sum(f.maintainability for f in func_metrics) / len(func_metrics)
                   if func_metrics else 100.0)
        n_cls   = sum(1 for n in ast.walk(tree) if isinstance(n, ast.ClassDef))

        return ModuleMetrics(
            total_lines      = line_stats['total'],
            code_lines       = line_stats['code'],
            comment_lines    = line_stats['comment'],
            blank_lines      = line_stats['blank'],
            docstring_lines  = line_stats['docstring'],
            comment_ratio    = round(line_stats['comment'] / max(line_stats['total'], 1), 2),
            avg_cyclomatic   = round(avg_cc, 1),
            max_cyclomatic   = max_cc,
            maintainability  = round(avg_mi, 1),
            n_functions      = len(func_metrics),
            n_classes        = n_cls,
            duplication_score= duplication,
            function_metrics = func_metrics,
        )

    # ------------------------------------------------------------------ #
    #  Per-function metrics                                                #
    # ------------------------------------------------------------------ #

    def _function_metrics(self, node) -> FunctionMetrics:
        visitor = ComplexityVisitor()
        cc, cog, n_ret, max_nest = visitor.measure(node)
        hv, hd  = halstead_metrics(node)
        loc     = self._func_loc(node)
        mi      = maintainability_index(loc, cc, hv)
        issues  = self._flag_function(node.name, cc, cog, loc, node.lineno, visitor._n_params, max_nest)
        return FunctionMetrics(
            name              = node.name,
            line              = node.lineno,
            loc               = loc,
            cyclomatic        = cc,
            cognitive         = cog,
            n_params          = visitor._n_params,
            n_returns         = n_ret,
            halstead_volume   = hv,
            halstead_difficulty = hd,
            maintainability   = mi,
            max_nesting       = max_nest,
            issues            = issues,
        )

    def _flag_function(self, name, cc, cog, loc, line, n_params, max_nest) -> List[str]:
        issues = []
        if cc > 15:
            issues.append(f"High cyclomatic complexity ({cc}) — refactor into smaller functions")
        if cog > 15:
            issues.append(f"High cognitive complexity ({cog}) — simplify branching logic")
        if loc > 50:
            issues.append(f"Function is {loc} lines — consider splitting at the 50-line mark")
        if max_nest > 4:
            issues.append(f"Nesting depth {max_nest} — use early returns / guard clauses")
        return issues

    # ------------------------------------------------------------------ #
    #  LOC helpers                                                         #
    # ------------------------------------------------------------------ #

    def _func_loc(self, node) -> int:
        start = node.lineno - 1
        end   = getattr(node, 'end_lineno', start + len(node.body))
        count = 0
        for line in self.lines[start:end]:
            stripped = line.strip()
            if stripped and not stripped.startswith('#'):
                count += 1
        return count

    def _line_stats(self) -> dict:
        total = len(self.lines)
        blank = comment = docstring = code = 0
        in_docstring = False
        for line in self.lines:
            s = line.strip()
            if not s:
                blank += 1
            elif s.startswith('#'):
                comment += 1
            elif s.startswith(('"""', "'''")):
                docstring += 1
                in_docstring = not in_docstring
            else:
                code += 1
        return {'total': total, 'blank': blank, 'comment': comment,
                'docstring': docstring, 'code': code}

    def _duplication_score(self) -> float:
        """
        Simple n-gram duplication: count pairs of identical 5-line windows.
        Returns fraction of lines that appear in a duplicated block (0–1).
        """
        N = 5
        code_lines = [l.strip() for l in self.lines if l.strip() and not l.strip().startswith('#')]
        if len(code_lines) < N * 2:
            return 0.0
        windows = {}
        for i in range(len(code_lines) - N + 1):
            key = tuple(code_lines[i:i + N])
            windows[key] = windows.get(key, 0) + 1
        dup_lines = sum(N for k, v in windows.items() if v > 1)
        return round(min(1.0, dup_lines / max(len(code_lines), 1)), 3)
