"""SmolVLA policy. eval/ imports `policies.smolvla.SmolVLAPolicy(checkpoint=...)`.

Imports are lazy so `import policies.smolvla` stays cheap (no torch / lerobot until used).
"""

__all__ = ["SmolVLAPolicy", "SmolVLAPolicyWrapper", "resolve_checkpoint_dir"]


def __getattr__(name):
    if name in __all__:
        from policies.smolvla import policy

        return policy.SmolVLAPolicyWrapper if name == "SmolVLAPolicy" else getattr(policy, name)
    raise AttributeError(name)
