"""
Syntax Analyzer — Phase 2
Builds an Abstract Syntax Tree using Python's built-in `ast` module,
enriches it with parent pointers, and reports all syntax errors.
"""

import ast
import textwrap
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any


@dataclass
class SyntaxIssue:
    message:  str
    line:     int
    col:      int
    severity: str = 'error'   # 'error' | 'warning'


@dataclass
class ParseResult:
    tree:       Optional[ast.Module]
    issues:     List[SyntaxIssue] = field(default_factory=list)
    ast_stats:  Dict[str, Any]    = field(default_factory=dict)
    success:    bool = False


class Parser:
    """
    Wraps Python's ast.parse with detailed error recovery and AST statistics.
    Adds parent pointers to every node for bottom-up traversal during analysis.
    """

    def __init__(self, source: str, filename: str = "<input>"):
        self.source   = source
        self.filename = filename

    def parse(self) -> ParseResult:
        result = ParseResult(tree=None)
        try:
            tree = ast.parse(self.source, filename=self.filename, type_comments=True)
            result.tree    = tree
            result.success = True
            self._add_parents(tree)
            result.ast_stats = self._collect_stats(tree)
            self._lint_structure(tree, result.issues)
        except SyntaxError as e:
            result.issues.append(SyntaxIssue(
                message  = f"SyntaxError: {e.msg}",
                line     = e.lineno or 0,
                col      = e.offset or 0,
                severity = 'error',
            ))
            # Attempt partial parse by removing the offending line
            partial = self._try_partial_parse(e.lineno)
            if partial:
                result.tree    = partial
                result.success = False     # signal partial
                self._add_parents(partial)
                result.ast_stats = self._collect_stats(partial)
        return result

    # ------------------------------------------------------------------ #
    #  Parent pointer injection                                            #
    # ------------------------------------------------------------------ #

    def _add_parents(self, tree: ast.AST):
        for node in ast.walk(tree):
            for child in ast.iter_child_nodes(node):
                child.parent = node   # type: ignore[attr-defined]
        tree.parent = None            # type: ignore[attr-defined]

    # ------------------------------------------------------------------ #
    #  Partial parse on syntax error                                       #
    # ------------------------------------------------------------------ #

    def _try_partial_parse(self, bad_line: Optional[int]) -> Optional[ast.Module]:
        if bad_line is None:
            return None
        lines = self.source.splitlines()
        if bad_line <= len(lines):
            lines[bad_line - 1] = '# [removed by analyzer]'
        try:
            return ast.parse('\n'.join(lines), filename=self.filename)
        except SyntaxError:
            return None

    # ------------------------------------------------------------------ #
    #  Structural linting (AST-level style / correctness checks)          #
    # ------------------------------------------------------------------ #

    def _lint_structure(self, tree: ast.Module, issues: List[SyntaxIssue]):
        for node in ast.walk(tree):
            # Bare 'except:' without exception type
            if isinstance(node, ast.ExceptHandler) and node.type is None:
                issues.append(SyntaxIssue(
                    message  = "Bare 'except:' clause catches all exceptions including KeyboardInterrupt/SystemExit",
                    line     = node.lineno,
                    col      = node.col_offset,
                    severity = 'warning',
                ))

            # Assert with tuple (always True)
            if isinstance(node, ast.Assert):
                if isinstance(node.test, ast.Tuple) and node.test.elts:
                    issues.append(SyntaxIssue(
                        message  = "assert with a non-empty tuple is always True — did you mean assert x, y?",
                        line     = node.lineno,
                        col      = node.col_offset,
                        severity = 'warning',
                    ))

            # Mutable default argument (list / dict / set)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for default in node.args.defaults + node.args.kw_defaults:
                    if default and isinstance(default, (ast.List, ast.Dict, ast.Set)):
                        issues.append(SyntaxIssue(
                            message  = f"Mutable default argument in '{node.name}' — use None and initialise inside the function",
                            line     = node.lineno,
                            col      = node.col_offset,
                            severity = 'warning',
                        ))

            # 'lambda' used where a def would be clearer
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(node.value, ast.Lambda):
                        name = getattr(target, 'id', '?')
                        issues.append(SyntaxIssue(
                            message  = f"Assigning lambda to '{name}' — prefer 'def' for named functions",
                            line     = node.lineno,
                            col      = node.col_offset,
                            severity = 'warning',
                        ))

    # ------------------------------------------------------------------ #
    #  Statistics                                                          #
    # ------------------------------------------------------------------ #

    def _collect_stats(self, tree: ast.Module) -> Dict[str, Any]:
        stats: Dict[str, int] = {
            'functions': 0, 'async_functions': 0, 'classes': 0,
            'imports': 0, 'assignments': 0, 'returns': 0,
            'if_stmts': 0, 'for_loops': 0, 'while_loops': 0,
            'try_blocks': 0, 'with_stmts': 0, 'comprehensions': 0,
            'decorators': 0, 'assertions': 0, 'yields': 0,
            'total_nodes': 0,
        }
        for node in ast.walk(tree):
            stats['total_nodes'] += 1
            match type(node).__name__:
                case 'FunctionDef':    stats['functions']       += 1
                case 'AsyncFunctionDef': stats['async_functions'] += 1
                case 'ClassDef':       stats['classes']         += 1
                case 'Import' | 'ImportFrom': stats['imports']  += 1
                case 'Assign' | 'AnnAssign' | 'AugAssign':
                    stats['assignments'] += 1
                case 'Return':         stats['returns']         += 1
                case 'If':             stats['if_stmts']        += 1
                case 'For' | 'AsyncFor': stats['for_loops']     += 1
                case 'While':          stats['while_loops']     += 1
                case 'Try' | 'TryStar': stats['try_blocks']     += 1
                case 'With' | 'AsyncWith': stats['with_stmts']  += 1
                case 'ListComp' | 'DictComp' | 'SetComp' | 'GeneratorExp':
                    stats['comprehensions'] += 1
                case 'Yield' | 'YieldFrom': stats['yields']     += 1
        return stats
