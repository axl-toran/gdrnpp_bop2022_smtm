from omegaconf import OmegaConf
from mmcv import Config

_NONE = object()


def _select(cfg, key):
    """cfg["A"]["B"] for key "A.B" on nested dicts (mmcv ConfigDict, detectron2 CfgNode, dict), or _NONE."""
    cur = cfg
    for part in key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return _NONE
        cur = cur[part]
    return cur


def try_get_key(cfg, *keys, default=None):
    """# modified from detectron2 to also support mmcv Config.

    Try select keys from cfg until the first key that exists. Otherwise
    return default.

    NOTE: dict-like configs are read directly; converting the whole config to OmegaConf on every call
    (as before) cost ~20 ms per call and made the data loader workers the training bottleneck.
    """
    if isinstance(cfg, Config):  # mmcv Config
        cfg = cfg._cfg_dict
    if isinstance(cfg, dict):  # also detectron2 CfgNode and mmcv ConfigDict
        for k in keys:
            p = _select(cfg, k)
            if p is not _NONE:
                return p
        return default

    for k in keys:  # e.g. OmegaConf DictConfig
        none = object()
        p = OmegaConf.select(cfg, k, default=none)
        if p is not none:
            return p
    return default
