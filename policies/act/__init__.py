"""ACT policy (workstream 6). eval/ imports `policies.act.ACTPolicy(checkpoint=...)`.

Imports are lazy so `import policies.act` stays cheap and `python -m policies.act.policy` runs cleanly.
"""

__all__ = ["ACTPolicy", "ACTPolicyWrapper", "resolve_checkpoint_dir"]


def __getattr__(name):
    if name in __all__:
        from policies.act import policy

        return policy.ACTPolicyWrapper if name == "ACTPolicy" else getattr(policy, name)
    raise AttributeError(name)
