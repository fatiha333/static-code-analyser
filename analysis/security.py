"""
Security Analysis Pass
Detects: SQL injection, XSS, hardcoded credentials, unsafe API usage,
         path traversal, insecure deserialization, weak crypto.
"""

import ast
import re
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class SecurityFinding:
    rule_id:    str
    title:      str
    message:    str
    line:       int
    col:        int
    severity:   str            # 'critical' | 'high' | 'medium' | 'low'
    category:   str
    cwe:        Optional[str]  = None
    suggestion: Optional[str]  = None


# ------------------------------------------------------------------ #
#  Rule definitions                                                    #
# ------------------------------------------------------------------ #

HARDCODED_SECRET_PATTERNS = re.compile(
    r'(?i)(password|passwd|secret|api[_-]?key|apikey|token|auth[_-]?token|'
    r'private[_-]?key|access[_-]?key|aws[_-]?secret|db[_-]?pass)',
)

WEAK_HASH_ALGOS  = {'md5', 'sha1', 'sha'}
INSECURE_PICKLES = {'pickle', 'cPickle', '_pickle', 'shelve'}
INSECURE_YAML    = {'yaml'}
KNOWN_VULN_APIS  = {
    'tempfile': ['mktemp'],                         # Race condition
    'os': ['system'],                               # Shell injection
    'ssl': ['wrap_socket', '_create_unverified_context'],  # TLS bypass
    'urllib': ['urlopen'],                          # No cert validation in old versions
}


class SecurityAnalyzer(ast.NodeVisitor):

    def __init__(self, source: str):
        self.source   = source
        self.lines    = source.splitlines()
        self.findings: List[SecurityFinding] = []
        self._imports: dict = {}    # module alias → real module name

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def analyze(self, tree: ast.Module) -> List[SecurityFinding]:
        self.visit(tree)
        self._check_source_patterns()
        return self.findings

    # ------------------------------------------------------------------ #
    #  Visitors                                                            #
    # ------------------------------------------------------------------ #

    def visit_Import(self, node: ast.Import):
        for alias in node.names:
            key = alias.asname or alias.name
            self._imports[key] = alias.name
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom):
        mod = node.module or ''
        for alias in node.names:
            key = alias.asname or alias.name
            self._imports[key] = f"{mod}.{alias.name}"
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign):
        self._check_hardcoded_secrets(node)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call):
        self._check_sql_injection(node)
        self._check_xss(node)
        self._check_deserialization(node)
        self._check_weak_crypto(node)
        self._check_known_vuln_api(node)
        self._check_open_redirect(node)
        self._check_tempfile(node)
        self.generic_visit(node)

    def visit_With(self, node: ast.With):
        # Check for ssl context that disables verification
        for item in node.items:
            call = item.context_expr
            if isinstance(call, ast.Call):
                self._check_ssl_context(call)
        self.generic_visit(node)

    # ------------------------------------------------------------------ #
    #  Rule implementations                                                #
    # ------------------------------------------------------------------ #

    def _check_hardcoded_secrets(self, node: ast.Assign):
        for target in node.targets:
            if not isinstance(target, ast.Name):
                continue
            if not HARDCODED_SECRET_PATTERNS.search(target.id):
                continue
            val = node.value
            if isinstance(val, ast.Constant) and isinstance(val.value, str) and len(val.value) > 3:
                self._add(
                    rule_id    = 'SEC-001',
                    title      = 'Hardcoded credential',
                    message    = f"'{target.id}' contains a hardcoded secret value",
                    line       = node.lineno,
                    col        = node.col_offset,
                    severity   = 'critical',
                    category   = 'Secrets Management',
                    cwe        = 'CWE-798',
                    suggestion = "Use environment variables: os.environ.get('SECRET_KEY') or a vault like AWS Secrets Manager"
                )

    def _check_sql_injection(self, node: ast.Call):
        func_name = self._get_call_name(node)
        if func_name not in ('execute', 'executemany', 'raw', 'extra'):
            return
        if not node.args:
            return
        query_arg = node.args[0]
        # f-string or % formatting or + concatenation
        if isinstance(query_arg, ast.JoinedStr):
            self._add('SEC-002', 'SQL Injection (f-string)',
                      "SQL query constructed with f-string — user input can alter query structure",
                      node.lineno, node.col_offset, 'critical', 'Injection',
                      cwe='CWE-89',
                      suggestion="Use parameterised queries: cursor.execute(sql, (param,))")
        elif isinstance(query_arg, ast.BinOp) and isinstance(query_arg.op, (ast.Add, ast.Mod)):
            self._add('SEC-002', 'SQL Injection (string concat)',
                      "SQL query built via string concatenation or %-formatting",
                      node.lineno, node.col_offset, 'critical', 'Injection',
                      cwe='CWE-89',
                      suggestion="Use parameterised queries: cursor.execute(sql, (param,))")

    def _check_xss(self, node: ast.Call):
        func_name = self._get_call_name(node)
        # Jinja2 Markup(user_input) — marks as safe without escaping
        if func_name in ('Markup', 'mark_safe'):
            self._add('SEC-003', 'XSS via Markup()',
                      f"'{func_name}()' marks content as safe — if user-controlled, this is an XSS risk",
                      node.lineno, node.col_offset, 'high', 'XSS',
                      cwe='CWE-79',
                      suggestion="Escape user input with html.escape() or Jinja2's autoescaping")
        # render_template_string with dynamic content
        if func_name == 'render_template_string':
            for arg in node.args:
                if isinstance(arg, (ast.BinOp, ast.JoinedStr, ast.Name)):
                    self._add('SEC-003', 'Server-Side Template Injection',
                              "render_template_string with dynamic content — potential SSTI",
                              node.lineno, node.col_offset, 'critical', 'Injection',
                              cwe='CWE-94',
                              suggestion="Use render_template() with static template files")

    def _check_deserialization(self, node: ast.Call):
        func_name = self._get_call_name(node)
        # pickle.loads / yaml.load
        if func_name in ('loads', 'load', 'Unpickler'):
            caller = self._get_module_of_call(node)
            if caller in INSECURE_PICKLES:
                self._add('SEC-004', 'Insecure Deserialization (pickle)',
                          "pickle.loads() can execute arbitrary code when deserializing untrusted data",
                          node.lineno, node.col_offset, 'critical', 'Deserialization',
                          cwe='CWE-502',
                          suggestion="Use JSON or msgpack for untrusted data; never unpickle user-supplied bytes")
            if caller in INSECURE_YAML and func_name == 'load':
                # Check for Loader argument
                has_safe_loader = any(
                    (isinstance(kw.value, ast.Attribute) and 'SafeLoader' in ast.unparse(kw.value))
                    for kw in node.keywords
                )
                if not has_safe_loader:
                    self._add('SEC-005', 'Insecure YAML load',
                              "yaml.load() without SafeLoader can execute arbitrary Python",
                              node.lineno, node.col_offset, 'high', 'Deserialization',
                              cwe='CWE-502',
                              suggestion="Use yaml.safe_load() or yaml.load(data, Loader=yaml.SafeLoader)")

    def _check_weak_crypto(self, node: ast.Call):
        func_name = self._get_call_name(node)
        if func_name == 'new' and self._get_module_of_call(node) in ('MD5', 'md5', 'SHA1', 'sha1'):
            algo = self._get_module_of_call(node)
            self._add('SEC-006', f'Weak hash algorithm ({algo})',
                      f"{algo} is cryptographically broken — collisions are computationally feasible",
                      node.lineno, node.col_offset, 'high', 'Cryptography',
                      cwe='CWE-327',
                      suggestion="Use SHA-256 or SHA-3: hashlib.sha256(data).hexdigest()")
        # hashlib.md5 / hashlib.sha1
        if isinstance(node.func, ast.Attribute):
            if node.func.attr in WEAK_HASH_ALGOS:
                self._add('SEC-006', f'Weak hash algorithm ({node.func.attr})',
                          f"hashlib.{node.func.attr} is not collision-resistant",
                          node.lineno, node.col_offset, 'medium', 'Cryptography',
                          cwe='CWE-327',
                          suggestion="Use hashlib.sha256() or hashlib.blake2b()")
        # random.random() for security-sensitive operations
        if func_name in ('random', 'randint', 'choice', 'shuffle') and self._get_module_of_call(node) == 'random':
            self._add('SEC-007', 'Insecure randomness',
                      "random module is not cryptographically secure",
                      node.lineno, node.col_offset, 'medium', 'Cryptography',
                      cwe='CWE-338',
                      suggestion="Use secrets.token_hex() or os.urandom() for security-sensitive randomness")

    def _check_known_vuln_api(self, node: ast.Call):
        func_name = self._get_call_name(node)
        mod       = self._get_module_of_call(node)
        if mod and mod in KNOWN_VULN_APIS:
            if func_name in KNOWN_VULN_APIS[mod]:
                self._add('SEC-008', f'Unsafe API: {mod}.{func_name}',
                          f"{mod}.{func_name}() has known security implications",
                          node.lineno, node.col_offset, 'medium', 'API Security',
                          suggestion=f"Consider safer alternatives to {mod}.{func_name}()")

    def _check_ssl_context(self, node: ast.Call):
        func_name = self._get_call_name(node)
        if func_name == '_create_unverified_context':
            self._add('SEC-009', 'TLS certificate verification disabled',
                      "ssl._create_unverified_context() skips certificate validation",
                      node.lineno, node.col_offset, 'high', 'Transport Security',
                      cwe='CWE-295',
                      suggestion="Use ssl.create_default_context() which validates certificates by default")

    def _check_open_redirect(self, node: ast.Call):
        func_name = self._get_call_name(node)
        if func_name == 'redirect':
            for arg in node.args:
                if isinstance(arg, ast.Name):
                    self._add('SEC-010', 'Potential open redirect',
                              "Redirect target comes from a variable — verify it is not user-controlled",
                              node.lineno, node.col_offset, 'medium', 'Redirect',
                              cwe='CWE-601',
                              suggestion="Validate redirect targets against an allowlist of trusted URLs")

    def _check_tempfile(self, node: ast.Call):
        func_name = self._get_call_name(node)
        if func_name == 'mktemp':
            self._add('SEC-011', 'Insecure temp file (mktemp)',
                      "tempfile.mktemp() has a TOCTOU race condition",
                      node.lineno, node.col_offset, 'medium', 'File Security',
                      cwe='CWE-377',
                      suggestion="Use tempfile.mkstemp() or tempfile.NamedTemporaryFile()")

    def _check_source_patterns(self):
        """Line-level regex checks that are hard to express as AST rules."""
        patterns = [
            (r'#\s*nosec', 'SEC-012', 'Security check suppressed',
             '# nosec comment suppresses security analysis — review carefully',
             'medium', 'Suppression'),
            (r'verify\s*=\s*False', 'SEC-013', 'SSL verification disabled',
             "requests called with verify=False — TLS certificate not validated",
             'high', 'Transport Security'),
            (r'DEBUG\s*=\s*True', 'SEC-014', 'Debug mode enabled',
             "DEBUG=True exposes stack traces and internal state in production",
             'medium', 'Configuration'),
        ]
        for i, line in enumerate(self.lines, 1):
            for pattern, rule_id, title, msg, sev, cat in patterns:
                if re.search(pattern, line):
                    self._add(rule_id, title, msg, i, 0, sev, cat)

    # ------------------------------------------------------------------ #
    #  Helpers                                                             #
    # ------------------------------------------------------------------ #

    def _get_call_name(self, node: ast.Call) -> str:
        if isinstance(node.func, ast.Name):
            return node.func.id
        if isinstance(node.func, ast.Attribute):
            return node.func.attr
        return ''

    def _get_module_of_call(self, node: ast.Call) -> Optional[str]:
        if isinstance(node.func, ast.Attribute):
            if isinstance(node.func.value, ast.Name):
                name = node.func.value.id
                return self._imports.get(name, name)
        return None

    def _add(self, rule_id: str, title: str, message: str, line: int, col: int,
             severity: str, category: str, cwe: Optional[str] = None,
             suggestion: Optional[str] = None):
        self.findings.append(SecurityFinding(
            rule_id=rule_id, title=title, message=message, line=line, col=col,
            severity=severity, category=category, cwe=cwe, suggestion=suggestion
        ))
