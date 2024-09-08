import os
import hydra
from run_tsbm import run


@hydra.main(config_path="conf", config_name="config")
def main(cfg):
    return run(cfg)


if __name__ == '__main__':
    main()
