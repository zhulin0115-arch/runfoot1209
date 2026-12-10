"""Normalize only the explicit opt-in smoke additions for default-path guards.

The resulting whole-module AST is checked against pinned pre-change hashes by
test_training_smoke.py; existing native-collection guards also reuse it.
"""
import ast
import copy
from baseline_default_ast import baseline_default_tree


def default_mode_tree(tree):
    tree = baseline_default_tree(tree)
    class DefaultPath(ast.NodeTransformer):
        def visit_If(self, node):
            if ast.unparse(node.test) in ('a.smoke_two_updates', 'args.smoke_two_updates'):
                if node.orelse:
                    raise AssertionError('Opt-in smoke block must not have an else')
                return None
            return self.generic_visit(node)

        def visit_Expr(self, node):
            if ast.unparse(node) == "parser.add_argument('--smoke-two-updates', action='store_true')":
                return None
            return self.generic_visit(node)

        def visit_Assign(self, node):
            if len(node.targets) == 1 and ast.unparse(node.targets[0]) in ('worker_seconds', 'worker_deadline'):
                expected = {'worker_seconds': '900 if a.smoke_two_updates else 2400',
                            'worker_deadline': 'START + worker_seconds'}
                if ast.unparse(node.value) != expected[ast.unparse(node.targets[0])]:
                    raise AssertionError('Unreviewed runtime-limit override')
                return None
            return self.generic_visit(node)

        def visit_Name(self, node):
            if node.id == 'worker_seconds':
                return ast.copy_location(ast.Constant(value=2400), node)
            if node.id == 'worker_deadline':
                return ast.copy_location(ast.Name(id='DEADLINE', ctx=node.ctx), node)
            return node

        def visit_IfExp(self, node):
            if ast.unparse(node.test) == 'a.smoke_two_updates':
                if (ast.unparse(node.body) != "ROOT / 'logs' / 'training_smoke'"
                        or ast.unparse(node.orelse) != 'OUTPUT_ROOT'):
                    raise AssertionError('Unreviewed smoke output override')
                return node.orelse
            return self.generic_visit(node)

    return ast.fix_missing_locations(DefaultPath().visit(copy.deepcopy(tree)))