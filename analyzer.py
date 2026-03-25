"""
PyLens Static Analyzer — Main Pipeline
Orchestrates all compiler phases and analysis passes into a unified result.
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Dict, Any

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from core.lexer    import Lexer, LexerResult
from core.parser   import Parser, ParseResult
from core.semantic import SemanticAnalyzer, SemanticIssue
from core.cfg      import CFGBuilder
from analysis.security import SecurityAnalyzer, SecurityFinding
from analysis.metrics  import MetricsCalculator, ModuleMetrics, FunctionMetrics
from rules.engine      import RuleRegistry, RuleViolation, Severity


# ------------------------------------------------------------------ #
#  Unified issue model                                                 #
# ------------------------------------------------------------------ #

@dataclass
class Issue:
    id:         str
    message:    str
    line:       int
    col:        int
    severity:   str   # critical | high | medium | low | info
    category:   str
    phase:      str   # lexer | syntax | semantic | security | style | cfg
    suggestion: Optional[str] = None
    auto_fix:   Optional[str] = None
    cwe:        Optional[str] = None
    context:    Optional[str] = None

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}


@dataclass
class AnalysisResult:
    filename:       str
    success:        bool
    duration_ms:    float
    issues:         List[Issue]              = field(default_factory=list)
    metrics:        Optional[ModuleMetrics]  = None
    cfg_data:       Dict[str, Any]           = field(default_factory=dict)
    lexer_stats:    Dict[str, Any]           = field(default_factory=dict)
    ast_stats:      Dict[str, Any]           = field(default_factory=dict)
    error:          Optional[str]            = None

    # ---------------------------------------------------------------- #
    #  Computed properties                                               #
    # ---------------------------------------------------------------- #

    @property
    def critical_count(self): return self._count('critical')
    @property
    def high_count(self):     return self._count('high')
    @property
    def medium_count(self):   return self._count('medium')
    @property
    def low_count(self):      return self._count('low')
    @property
    def info_count(self):     return self._count('info')

    def _count(self, sev: str) -> int:
        return sum(1 for i in self.issues if i.severity == sev)

    @property
    def overall_score(self) -> int:
        """0-100 quality score (lower penalty for higher severity issues)."""
        if not self.issues:
            return 100
        penalty = (
            self.critical_count * 25 +
            self.high_count     * 10 +
            self.medium_count   *  5 +
            self.low_count      *  2 +
            self.info_count     *  1
        )
        return max(0, 100 - penalty)

    @property
    def grade(self) -> str:
        s = self.overall_score
        if s >= 90: return 'A'
        if s >= 75: return 'B'
        if s >= 60: return 'C'
        if s >= 40: return 'D'
        return 'F'

    def to_dict(self) -> dict:
        return {
            'filename':      self.filename,
            'success':       self.success,
            'duration_ms':   self.duration_ms,
            'score':         self.overall_score,
            'grade':         self.grade,
            'summary': {
                'critical': self.critical_count,
                'high':     self.high_count,
                'medium':   self.medium_count,
                'low':      self.low_count,
                'info':     self.info_count,
                'total':    len(self.issues),
            },
            'issues':   [i.to_dict() for i in self.issues],
            'metrics':  _metrics_to_dict(self.metrics) if self.metrics else {},
            'lexer':    self.lexer_stats,
            'ast':      self.ast_stats,
            'cfg':      self.cfg_data,
        }


# ------------------------------------------------------------------ #
#  Pipeline                                                            #
# ------------------------------------------------------------------ #

class PyLensAnalyzer:
    """
    Main analysis pipeline. Each phase feeds into the next:

        Source
          │
          ▼
       [Lexer] ─────────────── token stream + lexer issues
          │
          ▼
       [Parser] ────────────── AST + syntax issues
          │
          ▼
       [SemanticAnalyzer] ───── type/scope issues
          │
          ▼
       [CFGBuilder] ─────────── control flow graph + unreachable code
          │
          ▼
       [SecurityAnalyzer] ───── security findings
          │
          ▼
       [MetricsCalculator] ──── complexity + quality metrics
          │
          ▼
       [RuleEngine] ─────────── style/convention violations
          │
          ▼
        AnalysisResult
    """

    def __init__(self, min_severity: str = 'info'):
        self.min_severity = Severity.from_str(min_severity)
        self.registry     = RuleRegistry()

    def analyze(self, source: str, filename: str = '<input>') -> AnalysisResult:
        t0     = time.perf_counter()
        issues: List[Issue] = []

        # ─── Phase 1: Lexical Analysis ─────────────────────────────── #
        lexer_result: LexerResult = Lexer(source, filename).tokenize()
        for e in lexer_result.errors:
            issues.append(Issue('LEX-001', e, 0, 0, 'error', 'Lexer', 'lexer'))

        # ─── Phase 2: Syntax Analysis ──────────────────────────────── #
        parse_result: ParseResult = Parser(source, filename).parse()
        for si in parse_result.issues:
            issues.append(Issue(
                'SYN-001', si.message, si.line, si.col,
                si.severity, 'Syntax', 'syntax',
            ))

        if parse_result.tree is None:
            return AnalysisResult(
                filename    = filename,
                success     = False,
                duration_ms = (time.perf_counter() - t0) * 1000,
                issues      = issues,
                error       = "Fatal syntax error — cannot continue analysis",
            )

        tree = parse_result.tree

        # ─── Phase 3: Semantic Analysis ────────────────────────────── #
        source_lines = source.splitlines()
        sem = SemanticAnalyzer(source_lines)
        for si in sem.analyze(tree):
            issues.append(Issue(
                si.rule_id, si.message, si.line, si.col,
                si.severity, 'Semantic', 'semantic',
                suggestion=si.suggestion,
            ))

        # ─── Phase 4: CFG / Control Flow Analysis ──────────────────── #
        cfg_builder = CFGBuilder()
        graphs, cfg_issues = cfg_builder.build(tree)
        for ci in cfg_issues:
            issues.append(Issue(
                ci.rule_id, ci.message, ci.line, 0,
                ci.severity, 'Control Flow', 'cfg',
                suggestion=ci.suggestion,
            ))
        cfg_data = {fname: g.to_dict() for fname, g in graphs.items()}

        # ─── Security Analysis ─────────────────────────────────────── #
        sec = SecurityAnalyzer(source)
        for sf in sec.analyze(tree):
            issues.append(Issue(
                sf.rule_id, sf.message, sf.line, sf.col,
                sf.severity, sf.category, 'security',
                suggestion=sf.suggestion,
                cwe=sf.cwe,
            ))

        # ─── Metrics ──────────────────────────────────────────────────#
        calc    = MetricsCalculator(source)
        metrics = calc.calculate(tree)

        # ─── Rule Engine ──────────────────────────────────────────────#
        for rv in self.registry.run(tree, source, self.min_severity):
            issues.append(Issue(
                rv.rule_id, rv.message, rv.line, rv.col,
                rv.severity.name.lower(), rv.category, 'style',
                suggestion=rv.suggestion,
                auto_fix=rv.auto_fix,
                context=rv.context,
            ))

        duration = (time.perf_counter() - t0) * 1000

        return AnalysisResult(
            filename    = filename,
            success     = parse_result.success,
            duration_ms = round(duration, 2),
            issues      = issues,
            metrics     = metrics,
            cfg_data    = cfg_data,
            lexer_stats = lexer_result.stats,
            ast_stats   = parse_result.ast_stats,
        )

    def analyze_file(self, path: str) -> AnalysisResult:
        p = Path(path)
        if not p.exists():
            return AnalysisResult(filename=path, success=False, duration_ms=0,
                                  error=f"File not found: {path}")
        source = p.read_text(encoding='utf-8', errors='replace')
        return self.analyze(source, filename=str(p))


# ------------------------------------------------------------------ #
#  Output formatters                                                   #
# ------------------------------------------------------------------ #

def _metrics_to_dict(m: ModuleMetrics) -> dict:
    return {
        'lines': {
            'total':    m.total_lines,
            'code':     m.code_lines,
            'comments': m.comment_lines,
            'blank':    m.blank_lines,
        },
        'comment_ratio':    m.comment_ratio,
        'avg_cyclomatic':   m.avg_cyclomatic,
        'max_cyclomatic':   m.max_cyclomatic,
        'maintainability':  m.maintainability,
        'functions':        m.n_functions,
        'classes':          m.n_classes,
        'duplication':      m.duplication_score,
        'function_details': [
            {
                'name':            f.name,
                'line':            f.line,
                'loc':             f.loc,
                'cyclomatic':      f.cyclomatic,
                'cognitive':       f.cognitive,
                'maintainability': f.maintainability,
                'grade':           f.grade,
                'issues':          f.issues,
            }
            for f in m.function_metrics
        ],
    }


def format_text(result: AnalysisResult) -> str:
    SEV_ICONS = {
        'critical': '🔴', 'high': '🟠', 'medium': '🟡',
        'low': '🔵', 'info': '⚪', 'error': '🔴', 'warning': '🟡',
    }
    lines = [
        f"\n{'='*64}",
        f"  PyLens Analysis Report — {result.filename}",
        f"{'='*64}",
        f"  Score: {result.overall_score}/100  Grade: {result.grade}",
        f"  Issues: {len(result.issues)} "
        f"(critical={result.critical_count}, high={result.high_count}, "
        f"medium={result.medium_count}, low={result.low_count})",
        f"  Time: {result.duration_ms:.1f}ms",
        f"{'='*64}\n",
    ]
    if result.metrics:
        m = result.metrics
        lines += [
            "  METRICS",
            f"  Lines: {m.total_lines} total / {m.code_lines} code / "
            f"{m.comment_lines} comments",
            f"  Cyclomatic complexity: avg={m.avg_cyclomatic}, max={m.max_cyclomatic}",
            f"  Maintainability index: {m.maintainability}/100",
            f"  Duplication: {m.duplication_score*100:.1f}%\n",
        ]
    if result.issues:
        lines.append("  ISSUES")
        for issue in sorted(result.issues, key=lambda i: (
            {'critical':0,'high':1,'medium':2,'low':3,'info':4,'warning':3,'error':0}.get(i.severity, 5),
            i.line
        )):
            icon = SEV_ICONS.get(issue.severity, '⚪')
            lines.append(
                f"  {icon} [{issue.severity.upper():8}] {issue.id:10} "
                f"L{issue.line}: {issue.message}"
            )
            if issue.suggestion:
                lines.append(f"              → {issue.suggestion}")
    else:
        lines.append("  ✅ No issues found!")
    lines.append(f"\n{'='*64}\n")
    return '\n'.join(lines)


# ------------------------------------------------------------------ #
#  CLI entry point                                                     #
# ------------------------------------------------------------------ #

def main():
    import argparse, json

    parser = argparse.ArgumentParser(
        prog='pylens',
        description='PyLens — Production-grade static code analyzer'
    )
    parser.add_argument('target', help='Python file or directory to analyze')
    parser.add_argument('--format', choices=['text', 'json'], default='text')
    parser.add_argument('--min-severity', choices=['info','low','medium','high','critical'],
                        default='info')
    parser.add_argument('--output', '-o', help='Output file (default: stdout)')
    args = parser.parse_args()

    analyzer = PyLensAnalyzer(min_severity=args.min_severity)
    target   = Path(args.target)

    if target.is_dir():
        results = []
        for py_file in target.rglob('*.py'):
            results.append(analyzer.analyze_file(str(py_file)))
        if args.format == 'json':
            output = json.dumps([r.to_dict() for r in results], indent=2)
        else:
            output = '\n'.join(format_text(r) for r in results)
    else:
        result = analyzer.analyze_file(str(target))
        output = json.dumps(result.to_dict(), indent=2) if args.format == 'json' else format_text(result)

    if args.output:
        Path(args.output).write_text(output)
    else:
        print(output)


if __name__ == '__main__':
    main()
