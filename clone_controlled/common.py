"""Shared code: loading, normalisation, tokenisers."""
import csv, re, hashlib
csv.field_size_limit(10**9)
CLASSES = ["RE", "DE", "OF", "TP"]
MAXLEN, VOCAB = 512, 10000
KW = set("""contract interface library function constructor if else for while do return returns public private
internal external view pure payable constant mapping address uint uint256 uint8 int int256 bool string bytes bytes32
require assert revert throw msg sender value call callcode delegatecall send transfer balance block timestamp
blockhash now this new delete modifier event emit struct enum using is import pragma solidity memory storage
calldata var true false tx origin gas number assembly selfdestruct suicide""".split())
_C1, _C2 = re.compile(r"/\*.*?\*/", re.S), re.compile(r"//[^\n]*")
_LEX = re.compile(r"[A-Za-z_$][\w$]*|0x[0-9a-fA-F]+|\d+(?:\.\d+)?|=>|[-+*/%&|^=!<>]=|&&|\|\||\+\+|--|\*\*|<<|>>|\"[^\"\n]*\"|'[^'\n]*'|[^\w\s]")

def lex(code):                       # code-only lexer: comments removed
    return _LEX.findall(_C2.sub(" ", _C1.sub(" ", code)))
def ws(code):                        # tokeniser of the original repository
    return code.split()
def abstract(tokens):                # rename-insensitive view used only for clone detection
    return [t if (t in KW or not (t[0].isalpha() or t[0] in "_$")) else "ID" for t in tokens]
def sha(tokens):
    return hashlib.sha256(" ".join(tokens).encode()).hexdigest()
def load_labeled(path="data/SC_4label.csv"):
    rows = list(csv.DictReader(open(path, encoding="utf-8", errors="replace")))
    lab = [CLASSES.index(re.search(r"\((\w\w)\)", r["label"]).group(1)) for r in rows]
    return [r["code"] or "" for r in rows], lab
