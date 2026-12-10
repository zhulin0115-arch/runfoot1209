import ast
import copy


def baseline_default_tree(tree):
    class Default(ast.NodeTransformer):
        def visit_If(self, node):
            if ast.unparse(node.test) in ('args.baseline_eval', 'a.baseline_eval',
                'args.baseline_eval and args.smoke_two_updates', 'a.baseline_eval and a.smoke_two_updates'):
                if node.orelse:
                    raise AssertionError('Baseline opt-in must not replace default behavior')
                return None
            return self.generic_visit(node)

        def visit_Expr(self, node):
            if ast.unparse(node) == "parser.add_argument('--baseline-eval', action='store_true')":
                return None
            return self.generic_visit(node)

        def visit_Assign(self, node):
            if len(node.targets) == 1 and ast.unparse(node.targets[0]) == 'worker_seconds':
                expected='900 if a.smoke_two_updates or a.baseline_eval else 2400'
                if ast.unparse(node.value) != expected:
                    raise AssertionError('Unreviewed evaluation time limit')
                node.value=ast.parse('900 if a.smoke_two_updates else 2400',mode='eval').body
            return self.generic_visit(node)

    return ast.fix_missing_locations(Default().visit(copy.deepcopy(tree)))