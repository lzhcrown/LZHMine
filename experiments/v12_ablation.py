"""Keep the v12 critic controls on the same training schedule with distinct run identities."""

from experiments.g12_v12.config import RUNNER as V12_RUNNER
from experiments.registry import G12_W1W2_REVISIONS


def ablation_runner(key, notes):
    revision = G12_W1W2_REVISIONS[key][-1]
    return {
        **V12_RUNNER,
        "experiment_key": key,
        "experiment_revision": revision,
        "experiment_name": "nezha_moe_cts/" + key,
        "run_name": key,
        "wandb_group": key,
        "wandb_tags": ["nezha", "cts", key, "dog27", "stairs", revision],
        "wandb_notes": "G12 v12 critic ablation. " + notes,
    }
