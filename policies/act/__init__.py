"""ACT policy (workstream 6). eval/ imports `policies.act.ACTPolicy(checkpoint=...)`."""

from policies.act.policy import ACTPolicyWrapper, resolve_checkpoint_dir

ACTPolicy = ACTPolicyWrapper

__all__ = ["ACTPolicy", "ACTPolicyWrapper", "resolve_checkpoint_dir"]
