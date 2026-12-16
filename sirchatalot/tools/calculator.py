'''
calculator tool: safe arithmetic evaluation for the agent loop.

The expression is parsed with the ast module and only whitelisted
nodes are evaluated (arithmetic operators, parentheses, simple
assignments to names, and a few math functions). Imports, calls to
anything else, attribute access and statements other than simple
assignments/expressions are rejected — this is a calculator, not a
code runner. Also used by ChatManager's deterministic routing for
pure-arithmetic messages.
'''

import ast
import math

from sirchatalot.tools import ToolContext, ToolResult, registry

SCHEMA = {
    'type': 'function',
    'function': {
        'name': 'calculator',
        'description': 'Evaluate an arithmetic expression safely and '
                       'accurately. Use for any calculation instead of '
                       'doing maths yourself. Supports + - * / // % **, '
                       'parentheses, simple assignments (x = 2 + 3) and '
                       'functions abs/min/max/round/sqrt.',
        'parameters': {
            'type': 'object',
            'properties': {
                'expression': {
                    'type': 'string',
                    'description': 'The arithmetic expression, e.g. '
                                   '"(1200 + 450) * 3 / 2"',
                },
            },
            'required': ['expression'],
        },
    },
}

_FUNCTIONS = {
    'abs': abs, 'min': min, 'max': max, 'round': round,
    'sqrt': math.sqrt, 'pow': pow,
}
_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod,
           ast.Pow)
_MAX_STATEMENTS = 20
_MAX_CODE_CHARS = 1500


class CalculatorError(ValueError):
    pass


def _eval(node, env):
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        raise CalculatorError('only numbers are allowed')
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        raise CalculatorError(f'unknown name: {node.id}')
    if isinstance(node, ast.UnaryOp) and isinstance(
            node.op, (ast.UAdd, ast.USub)):
        value = _eval(node.operand, env)
        return +value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp) and isinstance(node.op, _BINOPS):
        left = _eval(node.left, env)
        right = _eval(node.right, env)
        op = node.op
        if isinstance(op, ast.Add):
            return left + right
        if isinstance(op, ast.Sub):
            return left - right
        if isinstance(op, ast.Mult):
            return left * right
        if isinstance(op, ast.Div):
            return left / right
        if isinstance(op, ast.FloorDiv):
            return left // right
        if isinstance(op, ast.Mod):
            return left % right
        return left ** right
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
            and node.func.id in _FUNCTIONS and not node.keywords:
        return _FUNCTIONS[node.func.id](
            *[_eval(arg, env) for arg in node.args])
    raise CalculatorError(
        'only simple arithmetic is allowed '
        '(no imports, files, network or function calls)')


def evaluate(expression: str) -> str:
    '''Evaluate assignments/expressions; returns formatted output.'''
    code = str(expression or '').strip()[:_MAX_CODE_CHARS]
    if not code:
        raise CalculatorError('empty expression')
    tree = ast.parse(code, mode='exec')
    if len(tree.body) > _MAX_STATEMENTS:
        raise CalculatorError('too many steps — use a shorter expression')
    env: dict = {}
    output: list[str] = []
    for statement in tree.body:
        if isinstance(statement, ast.Assign) and len(statement.targets) == 1 \
                and isinstance(statement.targets[0], ast.Name):
            env[statement.targets[0].id] = _eval(statement.value, env)
        elif isinstance(statement, ast.Expr):
            output.append(_format(_eval(statement.value, env)))
        else:
            raise CalculatorError(
                'only simple calculations are allowed '
                '(no imports, files, network, shell or arbitrary code)')
    return '\n'.join(output) if output else 'Expression evaluated (result stored).'


def _format(value) -> str:
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    return ('%.10g' % value) if isinstance(value, float) else str(value)


_ARITHMETIC_RE = None


def is_arithmetic_expression(text: str) -> bool:
    '''True when the whole message is one arithmetic expression with
    at least one operator (used by deterministic routing).'''
    import re
    cleaned = str(text or '').strip()
    if not cleaned or len(cleaned) > 200:
        return False
    if not re.search(r'[+\-*/%]', cleaned) or not re.search(r'\d', cleaned):
        return False
    if not re.fullmatch(r'[0-9+\-*/().% ]+', cleaned):
        return False
    try:
        evaluate(cleaned)
    except Exception:
        return False
    return True


@registry.register(SCHEMA)
async def calculator(ctx: ToolContext, expression: str) -> ToolResult:
    auto = getattr(ctx, 'automation', None) or {}
    if auto.get('calculator_enabled') is False:
        return ToolResult(for_model='Calculator tool is disabled by the operator.')
    try:
        result = evaluate(str(expression or ''))
    except CalculatorError as exc:
        return ToolResult(for_model=f'Calculator blocked this expression: {exc}')
    except Exception as exc:
        return ToolResult(for_model=f'Calculator could not evaluate it: {exc}')
    return ToolResult(for_model=f'Calculator result: {result}')
