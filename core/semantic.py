"""
Semantic Analyzer — Phase 3
Performs scope analysis, type inference, variable lifecycle tracking,
and detects semantic errors and warnings.
"""

import ast
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Any
from enum import Enum, auto


class SymbolKind(Enum):
    VARIABLE  = auto()
    FUNCTION  = auto()
    CLASS     = auto()
    PARAMETER = auto()
    IMPORT    = auto()
    BUILTIN   = auto()


@dataclass
class Symbol:
    name:         str
    kind:         SymbolKind
    line:         int
    scope_name:   str
    inferred_type: Optional[str] = None
    is_assigned:  bool = False
    is_used:      bool = False
    is_global:    bool = False
    is_nonlocal:  bool = False
    assignments:  List[int] = field(default_factory=list)
    usages:       List[int] = field(default_factory=list)


@dataclass
class SemanticIssue:
    message:    str
    line:       int
    col:        int
    severity:   str   # 'error' | 'warning' | 'info'
    rule_id:    str
    suggestion: Optional[str] = None


class Scope:
    def __init__(self, name: str, parent: Optional['Scope'] = None, kind: str = 'module'):
        self.name     = name
        self.parent   = parent
        self.kind     = kind       # 'module' | 'function' | 'class' | 'lambda'
        self.symbols: Dict[str, Symbol] = {}
        self.children: List['Scope'] = []
        if parent:
            parent.children.append(self)

    def define(self, sym: Symbol):
        self.symbols[sym.name] = sym

    def lookup(self, name: str) -> Optional[Symbol]:
        if name in self.symbols:
            return self.symbols[name]
        if self.parent:
            return self.parent.lookup(name)
        return None

    def lookup_local(self, name: str) -> Optional[Symbol]:
        return self.symbols.get(name)


PYTHON_BUILTINS = frozenset({
    'abs', 'all', 'any', 'ascii', 'bin', 'bool', 'breakpoint', 'bytearray',
    'bytes', 'callable', 'chr', 'classmethod', 'compile', 'complex',
    'copyright', 'delattr', 'dict', 'dir', 'divmod', 'enumerate', 'eval',
    'exec', 'filter', 'float', 'format', 'frozenset', 'getattr', 'globals',
    'hasattr', 'hash', 'help', 'hex', 'id', 'input', 'int', 'isinstance',
    'issubclass', 'iter', 'len', 'list', 'locals', 'map', 'max', 'memoryview',
    'min', 'next', 'object', 'oct', 'open', 'ord', 'pow', 'print', 'property',
    'range', 'repr', 'reversed', 'round', 'set', 'setattr', 'slice', 'sorted',
    'staticmethod', 'str', 'sum', 'super', 'tuple', 'type', 'vars', 'zip',
    '__name__', '__file__', '__doc__', '__package__', '__spec__',
    '__builtins__', '__import__', 'NotImplemented', 'Ellipsis',
    'Exception', 'BaseException', 'ValueError', 'TypeError', 'KeyError',
    'IndexError', 'AttributeError', 'RuntimeError', 'StopIteration',
    'None', 'True', 'False',
})


class SemanticAnalyzer(ast.NodeVisitor):
    """
    Two-pass semantic analysis:
      Pass 1 — collect all declarations and build the scope tree
      Pass 2 — check usages, types, and semantic rules
    """

    def __init__(self, source_lines: List[str]):
        self.source_lines  = source_lines
        self.issues:  List[SemanticIssue] = []
        self.root_scope    = Scope('module', kind='module')
        self.current_scope = self.root_scope
        self._loop_depth   = 0
        self._func_depth   = 0
        self._init_builtins()

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def analyze(self, tree: ast.Module) -> List[SemanticIssue]:
        self.visit(tree)
        self._check_unused_symbols()
        return self.issues

    def all_symbols(self) -> List[Symbol]:
        return list(self._walk_symbols(self.root_scope))

    # ------------------------------------------------------------------ #
    #  Scope management helpers                                            #
    # ------------------------------------------------------------------ #

    def _push_scope(self, name: str, kind: str = 'function') -> Scope:
        scope = Scope(name, parent=self.current_scope, kind=kind)
        self.current_scope = scope
        return scope

    def _pop_scope(self):
        if self.current_scope.parent:
            self.current_scope = self.current_scope.parent

    def _init_builtins(self):
        for b in PYTHON_BUILTINS:
            self.root_scope.define(Symbol(b, SymbolKind.BUILTIN, 0, 'builtins',
                                          is_assigned=True, is_used=True))

    def _define(self, name: str, kind: SymbolKind, line: int,
                inferred_type: Optional[str] = None):
        sym = self.current_scope.lookup_local(name)
        if sym:
            sym.assignments.append(line)
        else:
            sym = Symbol(name, kind, line, self.current_scope.name,
                         inferred_type=inferred_type, is_assigned=True,
                         assignments=[line])
            self.current_scope.define(sym)

    def _use(self, name: str, line: int, col: int):
        sym = self.current_scope.lookup(name)
        if sym:
            sym.is_used = True
            sym.usages.append(line)
        else:
            self._issue(f"Undefined name '{name}'", line, col, 'error', 'SEM001',
                        f"Define '{name}' before using it")

    # ------------------------------------------------------------------ #
    #  Visitor implementations                                             #
    # ------------------------------------------------------------------ #

    def visit_FunctionDef(self, node: ast.FunctionDef):
        self._define(node.name, SymbolKind.FUNCTION, node.lineno)
        self._check_function(node)
        self._push_scope(node.name, kind='function')
        self._func_depth += 1

        # Register parameters
        for arg in node.args.args + node.args.posonlyargs + node.args.kwonlyargs:
            ann_type = self._infer_annotation(arg.annotation) if arg.annotation else None
            self._define(arg.arg, SymbolKind.PARAMETER, node.lineno, ann_type)
        if node.args.vararg:
            self._define(node.args.vararg.arg, SymbolKind.PARAMETER, node.lineno, 'tuple')
        if node.args.kwarg:
            self._define(node.args.kwarg.arg, SymbolKind.PARAMETER, node.lineno, 'dict')

        self.generic_visit(node)
        self._func_depth -= 1
        self._pop_scope()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node: ast.ClassDef):
        self._define(node.name, SymbolKind.CLASS, node.lineno)
        self._push_scope(node.name, kind='class')
        self.generic_visit(node)
        self._pop_scope()

    def visit_Assign(self, node: ast.Assign):
        inferred = self._infer_type(node.value)
        for target in node.targets:
            self._assign_target(target, node.lineno, inferred)
        self._check_assignment(node)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign):
        ann_type = self._infer_annotation(node.annotation)
        if isinstance(node.target, ast.Name):
            self._define(node.target.id, SymbolKind.VARIABLE, node.lineno, ann_type)
        if node.value:
            self._check_type_mismatch(node, ann_type)
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign):
        if isinstance(node.target, ast.Name):
            name = node.target.id
            sym = self.current_scope.lookup(name)
            if sym is None:
                self._issue(
                    f"Augmented assignment to undefined variable '{name}'",
                    node.lineno, node.col_offset, 'error', 'SEM002',
                    f"Define '{name}' before using '{name} +=' etc."
                )
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name):
        if isinstance(node.ctx, ast.Load):
            self._use(node.id, node.lineno, node.col_offset)

    def visit_Import(self, node: ast.Import):
        for alias in node.names:
            name = alias.asname or alias.name.split('.')[0]
            self._define(name, SymbolKind.IMPORT, node.lineno)

    def visit_ImportFrom(self, node: ast.ImportFrom):
        for alias in node.names:
            name = alias.asname or alias.name
            self._define(name, SymbolKind.IMPORT, node.lineno)

    def visit_Global(self, node: ast.Global):
        for name in node.names:
            sym = Symbol(name, SymbolKind.VARIABLE, node.lineno,
                         self.current_scope.name, is_global=True, is_assigned=True)
            self.current_scope.define(sym)

    def visit_Nonlocal(self, node: ast.Nonlocal):
        for name in node.names:
            sym = Symbol(name, SymbolKind.VARIABLE, node.lineno,
                         self.current_scope.name, is_nonlocal=True, is_assigned=True)
            self.current_scope.define(sym)

    def visit_For(self, node: ast.For):
        self._assign_target(node.target, node.lineno)
        self._loop_depth += 1
        self.generic_visit(node)
        self._loop_depth -= 1

    def visit_While(self, node: ast.While):
        self._check_infinite_loop(node)
        self._loop_depth += 1
        self.generic_visit(node)
        self._loop_depth -= 1

    def visit_Return(self, node: ast.Return):
        if self._func_depth == 0:
            self._issue("'return' outside function", node.lineno,
                        node.col_offset, 'error', 'SEM003')
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call):
        self._check_dangerous_calls(node)
        self.generic_visit(node)

    def visit_BinOp(self, node: ast.BinOp):
        self._check_division_by_zero(node)
        self.generic_visit(node)

    def visit_Compare(self, node: ast.Compare):
        self._check_comparison(node)
        self.generic_visit(node)

    # ------------------------------------------------------------------ #
    #  Domain-specific checks                                              #
    # ------------------------------------------------------------------ #

    def _check_function(self, node):
        # Too many parameters
        n_params = len(node.args.args) + len(node.args.posonlyargs)
        if n_params > 7:
            self._issue(
                f"Function '{node.name}' has {n_params} parameters — consider using a config object or builder",
                node.lineno, node.col_offset, 'warning', 'STY001',
                "Group related parameters into a dataclass or TypedDict"
            )
        # Missing return type annotation for non-trivial functions
        if not node.returns and len(node.body) > 3:
            self._issue(
                f"Function '{node.name}' missing return type annotation",
                node.lineno, node.col_offset, 'info', 'STY002',
                f"Add a return type hint: def {node.name}(...) -> ReturnType:"
            )

    def _check_assignment(self, node: ast.Assign):
        # Detect password/secret hardcoding
        secret_names = {'password', 'passwd', 'secret', 'api_key', 'apikey',
                        'token', 'auth_token', 'private_key', 'access_key'}
        for target in node.targets:
            if isinstance(target, ast.Name):
                name_lower = target.id.lower()
                if any(s in name_lower for s in secret_names):
                    if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                        self._issue(
                            f"Hardcoded credential in '{target.id}' — never store secrets in source code",
                            node.lineno, node.col_offset, 'error', 'SEC001',
                            "Use environment variables or a secrets manager (e.g. os.environ['SECRET'])"
                        )

    def _check_division_by_zero(self, node: ast.BinOp):
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
            right = node.right
            if isinstance(right, ast.Constant) and right.value == 0:
                self._issue(
                    "Division by zero — denominator is the literal 0",
                    node.lineno, node.col_offset, 'error', 'BUG001',
                    "Ensure the denominator is never zero before dividing"
                )

    def _check_dangerous_calls(self, node: ast.Call):
        # exec / eval
        if isinstance(node.func, ast.Name) and node.func.id in ('exec', 'eval'):
            self._issue(
                f"Use of '{node.func.id}' can execute arbitrary code — potential code injection",
                node.lineno, node.col_offset, 'error', 'SEC002',
                "Avoid exec/eval. If necessary, validate and sandbox all inputs."
            )

        # subprocess with shell=True
        if isinstance(node.func, ast.Attribute) and node.func.attr in ('run', 'call', 'Popen', 'check_output'):
            for kw in node.keywords:
                if kw.arg == 'shell' and isinstance(kw.value, ast.Constant) and kw.value.value:
                    self._issue(
                        "subprocess called with shell=True — vulnerable to shell injection",
                        node.lineno, node.col_offset, 'error', 'SEC003',
                        "Pass a list of arguments instead of a string to avoid shell injection"
                    )

        # SQL-injection patterns (string formatting into execute)
        if isinstance(node.func, ast.Attribute) and node.func.attr == 'execute':
            if node.args and isinstance(node.args[0], (ast.BinOp, ast.JoinedStr)):
                self._issue(
                    "Potential SQL injection — query built via string formatting/f-string",
                    node.lineno, node.col_offset, 'error', 'SEC004',
                    "Use parameterised queries: cursor.execute('SELECT ... WHERE id = %s', (user_id,))"
                )

        # open() without context manager check is done in CFG

    def _check_comparison(self, node: ast.Compare):
        for op, comp in zip(node.ops, node.comparators):
            # 'x == None' should be 'x is None'
            if isinstance(op, ast.Eq) and isinstance(comp, ast.Constant) and comp.value is None:
                self._issue(
                    "Use 'is None' instead of '== None'",
                    node.lineno, node.col_offset, 'warning', 'STY003',
                    "Replace '== None' with 'is None'"
                )
            # 'x == True' / 'x == False'
            if isinstance(op, ast.Eq) and isinstance(comp, ast.Constant) and isinstance(comp.value, bool):
                self._issue(
                    f"Use 'if x:' instead of 'if x == {comp.value}:'",
                    node.lineno, node.col_offset, 'warning', 'STY004',
                    f"Replace '== {comp.value}' with a direct truthiness check"
                )

    def _check_infinite_loop(self, node: ast.While):
        if isinstance(node.test, ast.Constant) and node.test.value is True:
            has_break = any(isinstance(n, ast.Break) for n in ast.walk(node))
            if not has_break:
                self._issue(
                    "Potential infinite loop — 'while True:' with no 'break' statement",
                    node.lineno, node.col_offset, 'warning', 'BUG002',
                    "Add a 'break' condition or use a bounded loop"
                )

    def _check_type_mismatch(self, node: ast.AnnAssign, ann_type: Optional[str]):
        if not ann_type or not node.value:
            return
        inferred = self._infer_type(node.value)
        if inferred and ann_type and inferred != ann_type:
            mismatches = {
                ('int', 'str'), ('str', 'int'), ('int', 'list'),
                ('str', 'list'), ('bool', 'int'),
            }
            pair = (ann_type, inferred)
            if pair in mismatches:
                self._issue(
                    f"Type mismatch: annotated as '{ann_type}' but assigned '{inferred}'",
                    node.lineno, node.col_offset, 'warning', 'SEM004',
                    f"Either change the annotation to '{inferred}' or fix the assigned value"
                )

    # ------------------------------------------------------------------ #
    #  Post-traversal checks                                               #
    # ------------------------------------------------------------------ #

    def _check_unused_symbols(self):
        for sym in self._walk_symbols(self.root_scope):
            if sym.kind in (SymbolKind.BUILTIN,):
                continue
            if sym.is_assigned and not sym.is_used:
                # Leading underscore = intentionally unused
                if not sym.name.startswith('_'):
                    self._issue(
                        f"'{sym.name}' is assigned but never used",
                        sym.line, 0, 'warning', 'DFA001',
                        f"Remove '{sym.name}' or prefix with '_' if intentionally unused"
                    )

    # ------------------------------------------------------------------ #
    #  Type inference (lightweight)                                        #
    # ------------------------------------------------------------------ #

    def _infer_type(self, node: Optional[ast.expr]) -> Optional[str]:
        if node is None:
            return None
        if isinstance(node, ast.Constant):
            return type(node.value).__name__
        if isinstance(node, ast.List):   return 'list'
        if isinstance(node, ast.Dict):   return 'dict'
        if isinstance(node, ast.Set):    return 'set'
        if isinstance(node, ast.Tuple):  return 'tuple'
        if isinstance(node, ast.JoinedStr): return 'str'
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                return node.func.id if node.func.id in ('int','str','list','dict','set','float','bool','tuple') else None
        return None

    def _infer_annotation(self, node: Optional[ast.expr]) -> Optional[str]:
        if node is None:
            return None
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            return node.attr
        if isinstance(node, ast.Subscript):
            return self._infer_annotation(node.value)
        return None

    # ------------------------------------------------------------------ #
    #  Utility                                                             #
    # ------------------------------------------------------------------ #

    def _assign_target(self, target: ast.expr, line: int, inferred: Optional[str] = None):
        if isinstance(target, ast.Name):
            self._define(target.id, SymbolKind.VARIABLE, line, inferred)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                self._assign_target(elt, line)

    def _issue(self, message: str, line: int, col: int, severity: str,
               rule_id: str, suggestion: Optional[str] = None):
        self.issues.append(SemanticIssue(message, line, col, severity, rule_id, suggestion))

    def _walk_symbols(self, scope: Scope):
        yield from scope.symbols.values()
        for child in scope.children:
            yield from self._walk_symbols(child)
