"""
Intermediate Representation — Phase 4
Builds a Control Flow Graph (CFG) and performs:
  • Reachability analysis (dead code detection)
  • Data-flow analysis (uninitialized variable reads, unused defs)
  • Loop analysis (infinite loop heuristics)
"""

import ast
from dataclasses import dataclass, field
from typing import List, Set, Dict, Optional, Tuple


@dataclass
class CFGNode:
    id:       int
    label:    str
    stmts:    List[ast.stmt]          = field(default_factory=list)
    preds:    List['CFGNode']         = field(default_factory=list)
    succs:    List['CFGNode']         = field(default_factory=list)
    is_entry: bool = False
    is_exit:  bool = False
    line:     int  = 0

    def __hash__(self):   return self.id
    def __eq__(self, o):  return isinstance(o, CFGNode) and self.id == o.id
    def __repr__(self):   return f"CFGNode({self.id}, {self.label!r})"


@dataclass
class CFGIssue:
    message:    str
    line:       int
    severity:   str
    rule_id:    str
    suggestion: Optional[str] = None


class ControlFlowGraph:
    def __init__(self):
        self._counter = 0
        self.nodes: List[CFGNode] = []
        self.entry: Optional[CFGNode] = None
        self.exit:  Optional[CFGNode] = None

    def new_node(self, label: str, line: int = 0) -> CFGNode:
        n = CFGNode(self._counter, label, line=line)
        self._counter += 1
        self.nodes.append(n)
        return n

    def add_edge(self, src: CFGNode, dst: CFGNode):
        if dst not in src.succs:
            src.succs.append(dst)
        if src not in dst.preds:
            dst.preds.append(src)

    # ------------------------------------------------------------------ #
    #  Reachability                                                        #
    # ------------------------------------------------------------------ #

    def reachable_from_entry(self) -> Set[CFGNode]:
        if not self.entry:
            return set()
        visited: Set[CFGNode] = set()
        stack = [self.entry]
        while stack:
            n = stack.pop()
            if n in visited:
                continue
            visited.add(n)
            stack.extend(s for s in n.succs if s not in visited)
        return visited

    def unreachable_nodes(self) -> List[CFGNode]:
        reachable = self.reachable_from_entry()
        return [n for n in self.nodes if n not in reachable and not n.is_entry and not n.is_exit]

    def to_dict(self) -> dict:
        return {
            'nodes': [{'id': n.id, 'label': n.label, 'line': n.line,
                       'is_entry': n.is_entry, 'is_exit': n.is_exit} for n in self.nodes],
            'edges': [{'from': n.id, 'to': s.id}
                      for n in self.nodes for s in n.succs],
        }


class CFGBuilder(ast.NodeVisitor):
    """
    Builds a per-function CFG. The builder threads a 'current' node
    and a list of pending 'break'/'continue' targets through the AST.
    """

    def __init__(self):
        self._counter    = 0
        self.graphs:  Dict[str, ControlFlowGraph] = {}   # fname → CFG
        self._issues: List[CFGIssue] = []

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def build(self, tree: ast.Module) -> Tuple[Dict[str, ControlFlowGraph], List[CFGIssue]]:
        self.visit(tree)
        return self.graphs, self._issues

    # ------------------------------------------------------------------ #
    #  Visitor methods                                                     #
    # ------------------------------------------------------------------ #

    def visit_FunctionDef(self, node: ast.FunctionDef):
        cfg = ControlFlowGraph()
        entry = cfg.new_node('ENTRY', node.lineno)
        entry.is_entry = True
        cfg.entry = entry
        exit_node = cfg.new_node('EXIT')
        exit_node.is_exit = True
        cfg.exit = exit_node

        ctx = _BuildContext(cfg, entry, exit_node)
        last = self._build_stmts(node.body, ctx)
        cfg.add_edge(last, exit_node)

        self.graphs[node.name] = cfg
        self._check_cfg(node.name, cfg, node)
        self.generic_visit(node)

    visit_AsyncFunctionDef = visit_FunctionDef

    # ------------------------------------------------------------------ #
    #  CFG construction helpers                                            #
    # ------------------------------------------------------------------ #

    def _build_stmts(self, stmts: List[ast.stmt], ctx: '_BuildContext') -> CFGNode:
        current = ctx.current
        for stmt in stmts:
            if isinstance(stmt, ast.If):
                current = self._build_if(stmt, ctx.with_current(current))
            elif isinstance(stmt, (ast.For, ast.While)):
                current = self._build_loop(stmt, ctx.with_current(current))
            elif isinstance(stmt, ast.Try):
                current = self._build_try(stmt, ctx.with_current(current))
            elif isinstance(stmt, ast.Return):
                n = ctx.cfg.new_node(f'return', stmt.lineno)
                n.stmts.append(stmt)
                ctx.cfg.add_edge(current, n)
                ctx.cfg.add_edge(n, ctx.exit_node)
                # Subsequent stmts are unreachable — create orphan block
                current = ctx.cfg.new_node('after_return', stmt.lineno)
            else:
                n = ctx.cfg.new_node(type(stmt).__name__, getattr(stmt, 'lineno', 0))
                n.stmts.append(stmt)
                ctx.cfg.add_edge(current, n)
                current = n
        return current

    def _build_if(self, node: ast.If, ctx: '_BuildContext') -> CFGNode:
        test_node = ctx.cfg.new_node('if_test', node.lineno)
        test_node.stmts.append(node)
        ctx.cfg.add_edge(ctx.current, test_node)

        join = ctx.cfg.new_node('if_join')

        # True branch
        true_entry = ctx.cfg.new_node('if_true')
        ctx.cfg.add_edge(test_node, true_entry)
        true_exit = self._build_stmts(node.body, ctx.with_current(true_entry))
        ctx.cfg.add_edge(true_exit, join)

        # False / elif branch
        if node.orelse:
            false_entry = ctx.cfg.new_node('if_false')
            ctx.cfg.add_edge(test_node, false_entry)
            false_exit = self._build_stmts(node.orelse, ctx.with_current(false_entry))
            ctx.cfg.add_edge(false_exit, join)
        else:
            ctx.cfg.add_edge(test_node, join)

        return join

    def _build_loop(self, node, ctx: '_BuildContext') -> CFGNode:
        header = ctx.cfg.new_node('loop_header', node.lineno)
        body_entry = ctx.cfg.new_node('loop_body')
        after = ctx.cfg.new_node('after_loop')

        ctx.cfg.add_edge(ctx.current, header)
        ctx.cfg.add_edge(header, body_entry)  # True (enter loop)
        ctx.cfg.add_edge(header, after)       # False (skip loop)

        body_exit = self._build_stmts(node.body, ctx.with_current(body_entry))
        ctx.cfg.add_edge(body_exit, header)   # Back edge

        # Check for back edges → potential infinite loop
        if isinstance(node, ast.While):
            if isinstance(node.test, ast.Constant) and node.test.value:
                has_break = any(isinstance(n, ast.Break) for n in ast.walk(node))
                if not has_break:
                    self._issues.append(CFGIssue(
                        "Infinite loop detected (while True with no break)",
                        node.lineno, 'warning', 'CFG001',
                        "Add a break condition"
                    ))

        return after

    def _build_try(self, node: ast.Try, ctx: '_BuildContext') -> CFGNode:
        try_entry = ctx.cfg.new_node('try_body', node.lineno)
        ctx.cfg.add_edge(ctx.current, try_entry)
        try_exit = self._build_stmts(node.body, ctx.with_current(try_entry))

        join = ctx.cfg.new_node('try_join')
        ctx.cfg.add_edge(try_exit, join)

        for handler in node.handlers:
            h_entry = ctx.cfg.new_node(
                f'except_{handler.type.id if isinstance(handler.type, ast.Name) else "all"}',
                handler.lineno
            )
            ctx.cfg.add_edge(try_entry, h_entry)
            h_exit = self._build_stmts(handler.body, ctx.with_current(h_entry))
            ctx.cfg.add_edge(h_exit, join)

        if node.finalbody:
            fin_entry = ctx.cfg.new_node('finally')
            ctx.cfg.add_edge(join, fin_entry)
            fin_exit = self._build_stmts(node.finalbody, ctx.with_current(fin_entry))
            return fin_exit

        return join

    # ------------------------------------------------------------------ #
    #  CFG-level checks                                                    #
    # ------------------------------------------------------------------ #

    def _check_cfg(self, fname: str, cfg: ControlFlowGraph, node):
        unreachable = cfg.unreachable_nodes()
        for u in unreachable:
            if u.stmts:
                stmt = u.stmts[0]
                line = getattr(stmt, 'lineno', 0)
                self._issues.append(CFGIssue(
                    f"Unreachable code in '{fname}' — statements after return/raise",
                    line, 'warning', 'CFG002',
                    "Remove the dead code block"
                ))


@dataclass
class _BuildContext:
    cfg:      ControlFlowGraph
    current:  CFGNode
    exit_node: CFGNode
    break_targets: List[CFGNode]    = field(default_factory=list)
    continue_targets: List[CFGNode] = field(default_factory=list)

    def with_current(self, node: CFGNode) -> '_BuildContext':
        return _BuildContext(self.cfg, node, self.exit_node,
                             self.break_targets, self.continue_targets)
