"""
Lexical Analyzer — Phase 1 of the Static Code Analyzer Pipeline
Tokenizes Python source code into a structured token stream.
"""

import re
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import List, Optional


class TokenType(Enum):
    # Literals
    NUMBER       = auto()
    STRING       = auto()
    FSTRING      = auto()
    BOOL         = auto()
    NONE         = auto()
    # Identifiers & Keywords
    KEYWORD      = auto()
    IDENTIFIER   = auto()
    # Operators
    OPERATOR     = auto()
    AUGMENTED_ASSIGN = auto()
    COMPARE      = auto()
    LOGICAL      = auto()
    BITWISE      = auto()
    ARROW        = auto()
    WALRUS       = auto()
    # Delimiters
    LPAREN       = auto()
    RPAREN       = auto()
    LBRACE       = auto()
    RBRACE       = auto()
    LBRACKET     = auto()
    RBRACKET     = auto()
    COMMA        = auto()
    DOT          = auto()
    COLON        = auto()
    SEMICOLON    = auto()
    AT           = auto()
    # Structure
    NEWLINE      = auto()
    INDENT       = auto()
    DEDENT       = auto()
    COMMENT      = auto()
    # Special
    EOF          = auto()
    ERROR        = auto()


PYTHON_KEYWORDS = frozenset({
    'False', 'None', 'True', 'and', 'as', 'assert', 'async', 'await',
    'break', 'class', 'continue', 'def', 'del', 'elif', 'else', 'except',
    'finally', 'for', 'from', 'global', 'if', 'import', 'in', 'is',
    'lambda', 'nonlocal', 'not', 'or', 'pass', 'raise', 'return',
    'try', 'while', 'with', 'yield',
})


@dataclass
class Token:
    type:    TokenType
    value:   str
    line:    int
    column:  int
    end_col: int = 0

    def __repr__(self):
        return f"Token({self.type.name}, {self.value!r}, L{self.line}:C{self.column})"


@dataclass
class LexerResult:
    tokens:   List[Token]     = field(default_factory=list)
    errors:   List[str]       = field(default_factory=list)
    warnings: List[str]       = field(default_factory=list)
    stats:    dict            = field(default_factory=dict)


# Token patterns ordered by priority (longer matches first)
TOKEN_PATTERNS = [
    (TokenType.COMMENT,          r'#[^\n]*'),
    (TokenType.FSTRING,          r'f"""[\s\S]*?"""|f\'\'\'[\s\S]*?\'\'\'|f"[^"\\]*(?:\\.[^"\\]*)*"|f\'[^\'\\]*(?:\\.[^\'\\]*)*\''),
    (TokenType.STRING,           r'"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'|"[^"\\]*(?:\\.[^"\\]*)*"|\'[^\'\\]*(?:\\.[^\'\\]*)*\''),
    (TokenType.NUMBER,           r'0[xX][0-9a-fA-F]+|0[oO][0-7]+|0[bB][01]+|\d+\.\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?|\d+(?:[eE][+-]?\d+)?'),
    (TokenType.WALRUS,           r':='),
    (TokenType.AUGMENTED_ASSIGN, r'[+\-*/%&|^]=|//=|<<=|>>=|\*\*='),
    (TokenType.COMPARE,          r'==|!=|<=|>=|<|>'),
    (TokenType.ARROW,            r'->'),
    (TokenType.LOGICAL,          r'\band\b|\bor\b|\bnot\b'),
    (TokenType.BITWISE,          r'<<|>>|[&|^~]'),
    (TokenType.OPERATOR,         r'[+\-*/%@=]|\*\*|//'),
    (TokenType.LPAREN,           r'\('),
    (TokenType.RPAREN,           r'\)'),
    (TokenType.LBRACE,           r'\{'),
    (TokenType.RBRACE,           r'\}'),
    (TokenType.LBRACKET,         r'\['),
    (TokenType.RBRACKET,         r'\]'),
    (TokenType.COMMA,            r','),
    (TokenType.DOT,              r'\.'),
    (TokenType.COLON,            r':'),
    (TokenType.SEMICOLON,        r';'),
    (TokenType.AT,               r'@'),
    (TokenType.IDENTIFIER,       r'[a-zA-Z_]\w*'),
    (TokenType.NEWLINE,          r'\n'),
]

MASTER_PATTERN = re.compile(
    '|'.join(f'(?P<T{i}>{pat})' for i, (_, pat) in enumerate(TOKEN_PATTERNS)),
    re.UNICODE
)


class Lexer:
    """
    Hand-crafted lexer with indent tracking, full token classification,
    and diagnostic collection.
    """

    def __init__(self, source: str, filename: str = "<input>"):
        self.source   = source
        self.filename = filename
        self.lines    = source.splitlines(keepends=True)

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def tokenize(self) -> LexerResult:
        result  = LexerResult()
        tokens  = result.tokens
        errors  = result.errors

        indent_stack: List[int] = [0]
        line_no    = 1
        line_start = 0
        pos        = 0
        src        = self.source
        length     = len(src)

        while pos < length:
            # --- Whitespace (non-newline) ---
            if src[pos] in (' ', '\t', '\r'):
                pos += 1
                continue

            # --- Line continuation ---
            if src[pos] == '\\' and pos + 1 < length and src[pos + 1] == '\n':
                line_no   += 1
                line_start = pos + 2
                pos       += 2
                continue

            col = pos - line_start + 1

            m = MASTER_PATTERN.match(src, pos)
            if not m:
                errors.append(
                    f"{self.filename}:{line_no}:{col}: Unexpected character '{src[pos]}'"
                )
                tokens.append(Token(TokenType.ERROR, src[pos], line_no, col))
                pos += 1
                continue

            raw     = m.group()
            tok_idx = next(i for i, g in enumerate(m.groups()) if g is not None)
            tok_type, _ = TOKEN_PATTERNS[tok_idx]

            # --- Newline → handle indentation ---
            if tok_type == TokenType.NEWLINE:
                tokens.append(Token(TokenType.NEWLINE, raw, line_no, col))
                line_no   += 1
                pos       += len(raw)
                line_start = pos

                # Measure next line indent
                indent = 0
                while pos < length and src[pos] in (' ', '\t'):
                    indent += 1 if src[pos] == ' ' else 4
                    pos    += 1

                if pos >= length or src[pos] == '\n':
                    continue  # blank line

                current_indent = indent_stack[-1]
                if indent > current_indent:
                    indent_stack.append(indent)
                    tokens.append(Token(TokenType.INDENT, '', line_no, 1))
                else:
                    while indent < indent_stack[-1]:
                        indent_stack.pop()
                        tokens.append(Token(TokenType.DEDENT, '', line_no, 1))
                    if indent != indent_stack[-1]:
                        errors.append(
                            f"{self.filename}:{line_no}: IndentationError — "
                            f"unindent does not match any outer indentation level"
                        )
                continue

            # --- Classify IDENTIFIER as KEYWORD / BOOL / NONE ---
            if tok_type == TokenType.IDENTIFIER:
                if raw in ('True', 'False'):
                    tok_type = TokenType.BOOL
                elif raw == 'None':
                    tok_type = TokenType.NONE
                elif raw in PYTHON_KEYWORDS:
                    tok_type = TokenType.KEYWORD

            tokens.append(Token(tok_type, raw, line_no, col, col + len(raw)))
            pos += len(raw)

        # Close any remaining indents
        while len(indent_stack) > 1:
            indent_stack.pop()
            tokens.append(Token(TokenType.DEDENT, '', line_no, 1))

        tokens.append(Token(TokenType.EOF, '', line_no, 1))
        result.stats = self._compute_stats(tokens)
        return result

    # ------------------------------------------------------------------ #
    #  Helpers                                                             #
    # ------------------------------------------------------------------ #

    def _compute_stats(self, tokens: List[Token]) -> dict:
        from collections import Counter
        counts = Counter(t.type for t in tokens)
        return {
            'total_tokens':   len(tokens),
            'keywords':       counts[TokenType.KEYWORD],
            'identifiers':    counts[TokenType.IDENTIFIER],
            'string_literals': counts[TokenType.STRING] + counts[TokenType.FSTRING],
            'numeric_literals': counts[TokenType.NUMBER],
            'comments':       counts[TokenType.COMMENT],
            'operators':      sum(counts[t] for t in [
                TokenType.OPERATOR, TokenType.COMPARE,
                TokenType.LOGICAL, TokenType.AUGMENTED_ASSIGN
            ]),
        }
