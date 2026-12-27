"""Guard ordinary Python socket use in the reviewed offline probes."""
import sys
import json
import __future__
import ast
from pathlib import Path
from types import SimpleNamespace


def offline(event, args):
    if event in {'socket.connect', 'socket.bind', 'socket.sendto', 'socket.sendmsg',
                 'socket.getaddrinfo', 'socket.gethostbyname', 'socket.gethostbyaddr'}:
        raise PermissionError('offline source probe')


sys.addaudithook(offline)
mutant = sys.argv[1] == 'mutant'


def extract(path, names, **env):
    tree = ast.parse(Path(path).read_text())
    tree.body = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                 and n.name in names.split()]
    exec(compile(tree, path, 'exec', __future__.annotations.compiler_flag), env)
    return SimpleNamespace(**env)


def gym(mutant):
    import torch
    from dataclasses import dataclass
    lib = extract('gym/harness.py', 'CheckResult _as_tensors check', torch=torch,
                  dataclass=dataclass, _dev=lambda: torch.device('cpu'))
    challenge = SimpleNamespace(id='identity', tol={torch.float32: (0., 0.)},
                                make_inputs=lambda *_: dict(x=torch.ones(3)),
                                reference=lambda x: x)

    def passes(fn):
        challenge.solution = fn
        return lib.check(challenge, 'tiny', torch.float32).passed

    return dict(rejects_wrong_values=not passes(lambda x: x if mutant else x + 1),
                rejects_wrong_dtype=not passes(lambda x: x.half()))


result = gym(mutant)
print(json.dumps(result, allow_nan=False))
