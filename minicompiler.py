"""
minicompiler.py
===============

A small but complete compiler for a toy language, written in pure Python.

Pipeline (the real stages of a compiler):

    source code
        -> Lexer        : text  -> tokens
        -> Parser       : tokens -> AST (abstract syntax tree)
        -> CodeGen      : AST   -> bytecode (for a stack machine)
        -> VirtualMachine: bytecode -> execution / output

Supported language features
---------------------------
    x = 3 + 4 * 2          # variables, arithmetic with precedence
    print x                # print statement
    if x > 10 { ... } else { ... }
    while x > 0 { x = x - 1 }
    ( ) for grouping, comparisons: < > <= >= == !=

Run:
    python minicompiler.py            # runs the built-in demo program
    python minicompiler.py prog.txt   # compiles and runs a source file
"""

from __future__ import annotations

import sys
from dataclasses import dataclass


# ===========================================================================
# 1. LEXER  --  turns raw source text into a list of tokens
# ===========================================================================

# Token types
TT_NUMBER = "NUMBER"
TT_IDENT = "IDENT"
TT_KEYWORD = "KEYWORD"
TT_OP = "OP"          # operators and punctuation
TT_EOF = "EOF"

KEYWORDS = {"print", "if", "else", "while"}

# Multi-character operators must be checked before single-character ones.
TWO_CHAR_OPS = {"==", "!=", "<=", ">="}
ONE_CHAR_OPS = set("+-*/()<>={}")


@dataclass
class Token:
    type: str
    value: str
    pos: int

    def __repr__(self) -> str:
        return f"Token({self.type}, {self.value!r})"


class Lexer:
    def __init__(self, text: str):
        self.text = text
        self.i = 0

    def error(self, msg: str):
        raise SyntaxError(f"Lex error at position {self.i}: {msg}")

    def tokenize(self) -> list[Token]:
        tokens: list[Token] = []
        text = self.text
        n = len(text)

        while self.i < n:
            c = text[self.i]

            # Skip whitespace.
            if c.isspace():
                self.i += 1
                continue

            # Comments: '#' to end of line.
            # (chr(10) is the newline character; written this way so the source
            #  survives copy-paste without a backslash escape being mangled.)
            if c == "#":
                while self.i < n and text[self.i] != chr(10):
                    self.i += 1
                continue

            # Numbers (integers and floats).
            if c.isdigit():
                start = self.i
                while self.i < n and (text[self.i].isdigit() or text[self.i] == "."):
                    self.i += 1
                tokens.append(Token(TT_NUMBER, text[start:self.i], start))
                continue

            # Identifiers / keywords.
            if c.isalpha() or c == "_":
                start = self.i
                while self.i < n and (text[self.i].isalnum() or text[self.i] == "_"):
                    self.i += 1
                word = text[start:self.i]
                ttype = TT_KEYWORD if word in KEYWORDS else TT_IDENT
                tokens.append(Token(ttype, word, start))
                continue

            # Two-character operators.
            two = text[self.i:self.i + 2]
            if two in TWO_CHAR_OPS:
                tokens.append(Token(TT_OP, two, self.i))
                self.i += 2
                continue

            # Single-character operators / punctuation.
            if c in ONE_CHAR_OPS:
                tokens.append(Token(TT_OP, c, self.i))
                self.i += 1
                continue

            self.error(f"unexpected character {c!r}")

        tokens.append(Token(TT_EOF, "", self.i))
        return tokens


# ===========================================================================
# 2. AST  --  node types produced by the parser
# ===========================================================================

@dataclass
class Number:
    value: float

@dataclass
class Var:
    name: str

@dataclass
class BinOp:
    op: str
    left: object
    right: object

@dataclass
class UnaryOp:
    op: str
    operand: object

@dataclass
class Assign:
    name: str
    expr: object

@dataclass
class Print:
    expr: object

@dataclass
class If:
    cond: object
    then_body: list
    else_body: list  # may be empty

@dataclass
class While:
    cond: object
    body: list


# ===========================================================================
# 3. PARSER  --  recursive-descent parser: tokens -> AST
# ===========================================================================

class Parser:
    def __init__(self, tokens: list[Token]):
        self.tokens = tokens
        self.i = 0

    # --- token helpers ---
    @property
    def cur(self) -> Token:
        return self.tokens[self.i]

    def advance(self) -> Token:
        tok = self.tokens[self.i]
        self.i += 1
        return tok

    def error(self, msg: str):
        raise SyntaxError(f"Parse error at {self.cur!r}: {msg}")

    def expect(self, value: str) -> Token:
        if self.cur.value != value:
            self.error(f"expected {value!r}")
        return self.advance()

    def match(self, *values: str) -> bool:
        return self.cur.value in values

    # --- grammar rules ---
    def parse_program(self) -> list:
        stmts = []
        while self.cur.type != TT_EOF:
            stmts.append(self.parse_statement())
        return stmts

    def parse_block(self) -> list:
        self.expect("{")
        stmts = []
        while not self.match("}") and self.cur.type != TT_EOF:
            stmts.append(self.parse_statement())
        self.expect("}")
        return stmts

    def parse_statement(self):
        tok = self.cur

        if tok.type == TT_KEYWORD and tok.value == "print":
            self.advance()
            return Print(self.parse_expr())

        if tok.type == TT_KEYWORD and tok.value == "if":
            self.advance()
            cond = self.parse_expr()
            then_body = self.parse_block()
            else_body = []
            if self.match("else"):
                self.advance()
                else_body = self.parse_block()
            return If(cond, then_body, else_body)

        if tok.type == TT_KEYWORD and tok.value == "while":
            self.advance()
            cond = self.parse_expr()
            body = self.parse_block()
            return While(cond, body)

        # Assignment:  IDENT '=' expr
        if tok.type == TT_IDENT and self.tokens[self.i + 1].value == "=":
            name = self.advance().value
            self.expect("=")
            return Assign(name, self.parse_expr())

        self.error("expected a statement")

    # expression precedence: comparison < term < factor < unary < primary
    def parse_expr(self):
        return self.parse_comparison()

    def parse_comparison(self):
        node = self.parse_term()
        while self.match("<", ">", "<=", ">=", "==", "!="):
            op = self.advance().value
            node = BinOp(op, node, self.parse_term())
        return node

    def parse_term(self):
        node = self.parse_factor()
        while self.match("+", "-"):
            op = self.advance().value
            node = BinOp(op, node, self.parse_factor())
        return node

    def parse_factor(self):
        node = self.parse_unary()
        while self.match("*", "/"):
            op = self.advance().value
            node = BinOp(op, node, self.parse_unary())
        return node

    def parse_unary(self):
        if self.match("-"):
            self.advance()
            return UnaryOp("-", self.parse_unary())
        return self.parse_primary()

    def parse_primary(self):
        tok = self.cur
        if tok.type == TT_NUMBER:
            self.advance()
            return Number(float(tok.value))
        if tok.type == TT_IDENT:
            self.advance()
            return Var(tok.value)
        if tok.value == "(":
            self.advance()
            node = self.parse_expr()
            self.expect(")")
            return node
        self.error("expected a number, variable, or '('")


# ===========================================================================
# 4. CODE GENERATOR  --  AST -> bytecode for a stack machine
# ===========================================================================
#
# Each instruction is a tuple: (opcode, arg). Jump targets are patched using
# placeholder addresses that are back-filled once the target is known.

# Opcodes
PUSH = "PUSH"            # push constant
LOAD = "LOAD"            # push variable value
STORE = "STORE"          # pop into variable
PRINT = "PRINT"          # pop and print
JMP = "JMP"              # unconditional jump
JMP_IF_FALSE = "JMP_IF_FALSE"  # pop; jump if falsy
HALT = "HALT"

BINARY_OPS = {"+", "-", "*", "/", "<", ">", "<=", ">=", "==", "!="}


class CodeGen:
    def __init__(self):
        self.code: list[list] = []

    def emit(self, op: str, arg=None) -> int:
        self.code.append([op, arg])
        return len(self.code) - 1  # index of the emitted instruction

    def compile(self, program: list) -> list:
        for stmt in program:
            self.gen_stmt(stmt)
        self.emit(HALT)
        return self.code

    # --- statements ---
    def gen_stmt(self, node):
        if isinstance(node, Assign):
            self.gen_expr(node.expr)
            self.emit(STORE, node.name)

        elif isinstance(node, Print):
            self.gen_expr(node.expr)
            self.emit(PRINT)

        elif isinstance(node, If):
            self.gen_expr(node.cond)
            jmp_false = self.emit(JMP_IF_FALSE, None)  # patched later
            for s in node.then_body:
                self.gen_stmt(s)
            if node.else_body:
                jmp_end = self.emit(JMP, None)
                self.code[jmp_false][1] = len(self.code)  # else starts here
                for s in node.else_body:
                    self.gen_stmt(s)
                self.code[jmp_end][1] = len(self.code)
            else:
                self.code[jmp_false][1] = len(self.code)

        elif isinstance(node, While):
            loop_start = len(self.code)
            self.gen_expr(node.cond)
            jmp_false = self.emit(JMP_IF_FALSE, None)
            for s in node.body:
                self.gen_stmt(s)
            self.emit(JMP, loop_start)
            self.code[jmp_false][1] = len(self.code)  # loop exit

        else:
            raise TypeError(f"cannot compile statement: {node!r}")

    # --- expressions ---
    def gen_expr(self, node):
        if isinstance(node, Number):
            self.emit(PUSH, node.value)
        elif isinstance(node, Var):
            self.emit(LOAD, node.name)
        elif isinstance(node, UnaryOp):
            # -x  ==  0 - x
            self.emit(PUSH, 0.0)
            self.gen_expr(node.operand)
            self.emit("-")
        elif isinstance(node, BinOp):
            self.gen_expr(node.left)
            self.gen_expr(node.right)
            self.emit(node.op)
        else:
            raise TypeError(f"cannot compile expression: {node!r}")


# ===========================================================================
# 5. VIRTUAL MACHINE  --  executes the bytecode on a stack
# ===========================================================================

class VirtualMachine:
    def __init__(self):
        self.stack: list[float] = []
        self.vars: dict[str, float] = {}

    def run(self, code: list) -> None:
        ip = 0  # instruction pointer
        while ip < len(code):
            op, arg = code[ip]

            if op == PUSH:
                self.stack.append(arg)
            elif op == LOAD:
                if arg not in self.vars:
                    raise NameError(f"undefined variable {arg!r}")
                self.stack.append(self.vars[arg])
            elif op == STORE:
                self.vars[arg] = self.stack.pop()
            elif op == PRINT:
                print(self._format(self.stack.pop()))
            elif op == JMP:
                ip = arg
                continue
            elif op == JMP_IF_FALSE:
                if not self.stack.pop():
                    ip = arg
                    continue
            elif op == HALT:
                return
            elif op in BINARY_OPS:
                b = self.stack.pop()
                a = self.stack.pop()
                self.stack.append(self._apply(op, a, b))
            else:
                raise RuntimeError(f"unknown opcode {op!r}")

            ip += 1

    @staticmethod
    def _apply(op: str, a: float, b: float) -> float:
        if op == "+": return a + b
        if op == "-": return a - b
        if op == "*": return a * b
        if op == "/": return a / b
        # Comparisons return 1.0 (true) / 0.0 (false).
        if op == "<":  return float(a < b)
        if op == ">":  return float(a > b)
        if op == "<=": return float(a <= b)
        if op == ">=": return float(a >= b)
        if op == "==": return float(a == b)
        if op == "!=": return float(a != b)
        raise RuntimeError(f"unknown binary op {op!r}")

    @staticmethod
    def _format(v: float) -> str:
        # Show whole numbers without a trailing ".0".
        return str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)


# ===========================================================================
# Driver: tie the stages together
# ===========================================================================

def compile_source(source: str, show_bytecode: bool = False) -> list:
    tokens = Lexer(source).tokenize()
    ast = Parser(tokens).parse_program()
    code = CodeGen().compile(ast)
    if show_bytecode:
        print("--- bytecode ---")
        for addr, (op, arg) in enumerate(code):
            print(f"{addr:3}: {op:<12} {'' if arg is None else arg}")
        print("--- output ---")
    return code


def run_source(source: str, show_bytecode: bool = False) -> None:
    code = compile_source(source, show_bytecode=show_bytecode)
    VirtualMachine().run(code)


DEMO = """
# Compute factorial of n and a few other things.
n = 5
result = 1
i = 1
while i <= n {
    result = result * i
    i = i + 1
}
print result            # 120

# Arithmetic precedence: 3 + 4 * 2 == 11
print 3 + 4 * 2

# Control flow
if result > 100 {
    print 1             # "big"  -> prints 1
} else {
    print 0
}
"""


def main() -> None:
    if len(sys.argv) > 1:
        with open(sys.argv[1], "r", encoding="utf-8") as f:
            source = f.read()
        run_source(source, show_bytecode=True)
    else:
        print("No source file given; running the built-in DEMO program.\n")
        run_source(DEMO, show_bytecode=True)


if __name__ == "__main__":
    main()
