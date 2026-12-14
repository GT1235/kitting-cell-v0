"""Diffusion Policy (workstream 6b). eval/ imports `policies.diffusion.DiffusionPolicy(checkpoint=...)`.

Imports are lazy so `import policies.diffusion` stays cheap.
"""

__all__ = ["DiffusionPolicy", "DiffusionPolicyWrapper", "resolve_checkpoint_dir"]


def __getattr__(name):
    if name in __all__:
        from policies.diffusion import policy

        return policy.DiffusionPolicyWrapper if name == "DiffusionPolicy" else getattr(policy, name)
    raise AttributeError(name)
