from medium_rl.config import (
    AMPConfig,
    BaseTransformerConfig,
    Config,
    TGMConfig,
)
from medium_rl.run import run

if __name__ == "__main__":
    alg_cfg = TGMConfig(alpha=1, omega=4, q=0.5)

    cfg = Config(
        env=AMPConfig(),
        alg=alg_cfg,
        network=BaseTransformerConfig(),
        reward_exp=64,
        lr=1e-4,
    )
    run(cfg)
