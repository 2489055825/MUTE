"""MUTE环境schema3：共享冻结联合表和一致的缺失/遮罩规则。"""
import copy
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np
import torch

ENV_SCHEMA_VERSION = 3
CONDITION_ID_SCHEMES = ('concentration_time',)
PATTERN_NAMES = ('none', 'time', 'concentration', 'concentration_time',
                 'cell', 'cell_time', 'cell_concentration', 'all')


def missing_environment_config(config, project_root=None):
    """验收新配置并载入唯一共享表；不迁移旧schema或猜测缺失字段。"""
    config = copy.deepcopy(config)
    if config.get('environment_schema_version') != ENV_SCHEMA_VERSION:
        raise ValueError('仅支持MUTE environment schema3；旧配置须保留归档')
    if config['env_ids_schema_version'] != ENV_SCHEMA_VERSION or config['missing_id'] != 0:
        raise ValueError('环境CSV版本或missing ID与schema3不符')
    if config['condition_id_scheme'] != 'concentration_time':
        raise ValueError('当前正式流程只支持浓度×检测时间联合表')
    for key, count in [('celltype_vocab', 'num_cell_type'), ('concentration_vocab', 'num_concentration')]:
        values = config[key]
        if sorted(values.values()) != list(range(1, len(values) + 1)) or config[count] != len(values) + 1:
            raise ValueError('环境词表须从1连续编号，0保留合法缺失: ' + key)
    for mean_key, std_key in [('log_concentration_mean', 'log_concentration_std'), ('time_hour_mean', 'time_hour_std')]:
        if not math.isfinite(float(config[mean_key])) or not math.isfinite(float(config[std_key])) or float(config[std_key]) <= 0:
            raise ValueError('环境标准化统计无效: ' + std_key)
    if config['num_time'] != 4 or config['condition_id_map_schema_version'] != 1:
        raise ValueError('时间维度或共享联合表版本不符')
    if project_root is None:
        from project_root import resolve_project_root
        project_root = resolve_project_root(None)
    path = Path(config['condition_id_map'])
    if path.is_absolute() or '..' in path.parts:
        raise ValueError('共享联合表必须使用项目内相对路径')
    raw = (Path(project_root) / path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != config['condition_id_map_sha256']:
        raise ValueError('共享联合表SHA256不符')
    table = json.loads(raw)
    if table.get('schema_version') != 1 or table.get('project') != 'MUTE':
        raise ValueError('不支持的MUTE共享联合表')
    entries = table['entries']
    if [e['id'] for e in entries] != list(range(1, len(entries) + 1)) or config['num_condition'] != len(entries) + 1:
        raise ValueError('联合ID须从1连续编号，0保留关闭联合项')
    lookup = np.zeros((config['num_concentration'], 4), dtype=np.int64)
    pairs = set()
    for entry in entries:
        concentration, time = entry['concentration'], entry['time']
        if concentration not in config['concentration_vocab'] or time not in ('24h', '48h', '72h'):
            raise ValueError('共享表出现词表外字段')
        pair = (concentration, time)
        if pair in pairs:
            raise ValueError('共享联合表组合重复')
        pairs.add(pair)
        lookup[config['concentration_vocab'][concentration], int(time[:-1]) // 24] = entry['id']
    config['_condition_id_lookup'] = lookup.tolist()
    return config


def serializable_environment_config(config):
    return {key: value for key, value in config.items() if not key.startswith('_')}


def encode_environment(cell, concentration, time, config):
    """原始合法缺失与未知非空值分别处理，返回既有六项标量。"""
    cell, concentration, time = ('' if value is None else str(value).strip() for value in (cell, concentration, time))
    if config.get('environment_schema_version') != ENV_SCHEMA_VERSION or '_condition_id_lookup' not in config:
        raise ValueError('须先验收schema3环境配置及共享联合表')
    ids = []
    for field, value, key in [('cell_type', cell, 'celltype_vocab'), ('concentration', concentration, 'concentration_vocab')]:
        if value and value not in config[key]:
            raise ValueError('unknown {}: {!r}'.format(field, value))
        ids.append(config[key][value] if value else 0)
    log_z = 0.0
    if concentration:
        match = re.fullmatch(r'([0-9]+(?:\.[0-9]+)?)nM', concentration)
        if not match or float(match[1]) <= 0:
            raise ValueError('invalid concentration: {!r}'.format(concentration))
        log_z = (math.log10(float(match[1])) - config['log_concentration_mean']) / config['log_concentration_std']
    time_id, time_z = 0, 0.0
    if time:
        if time not in ('24h', '48h', '72h'):
            raise ValueError('unknown time_of_administration: {!r}'.format(time))
        hour = int(time[:-1])
        time_id = hour // 24
        time_z = (hour - config['time_hour_mean']) / config['time_hour_std']
    condition_id = config['_condition_id_lookup'][ids[1]][time_id]
    return (*ids, log_z, int(condition_id), time_id, time_z)


def condition_status(values):
    """仅记录联合项关闭原因，不改变真实字段presence。"""
    concentration_id, condition_id, time_id = values[1], values[3], values[4]
    if concentration_id == 0 and time_id == 0:
        return 'missing_concentration_and_time'
    if concentration_id == 0:
        return 'missing_concentration'
    if time_id == 0:
        return 'missing_time'
    return 'observed_combination' if condition_id else 'training_unseen_combination'


def environment_presence(inputs):
    if len(inputs) not in (4, 6):
        raise ValueError('环境输入须含既有4项或6项标量')
    cell, concentration = inputs[:2]
    time = inputs[4] if len(inputs) == 6 else torch.zeros_like(cell)
    return torch.stack((cell.ne(0), concentration.ne(0), time.ne(0)), dim=-1)


def _compute_condition_id(concentration_id, time_id, *, condition_id_lookup):
    if condition_id_lookup is None:
        raise ValueError('漏传共享联合表不是样本缺失')
    lookup = torch.as_tensor(condition_id_lookup, dtype=torch.long, device=concentration_id.device)
    if lookup.ndim != 2 or lookup.shape[1] != 4 or torch.any(lookup[0] != 0) or torch.any(lookup[:, 0] != 0):
        raise ValueError('共享联合查找表须为浓度×时间矩阵且缺失行列为零')
    if torch.any((concentration_id < 0) | (concentration_id >= lookup.shape[0])) or torch.any((time_id < 0) | (time_id >= 4)):
        raise ValueError('环境类别ID超出配置范围')
    return lookup[concentration_id.long(), time_id.long()]


def mask_environment(inputs, keep, *, condition_id_lookup):
    if condition_id_lookup is None:
        raise ValueError('必需的共享联合配置不能为None')
    presence = environment_presence(inputs)
    keep = presence & torch.as_tensor(keep, device=presence.device, dtype=torch.bool)
    cell, concentration, log_z = inputs[:3]
    masked_cell = cell * keep[:, 0]
    masked_concentration = concentration * keep[:, 1]
    masked_log_z = log_z * keep[:, 1]
    time_id = inputs[4] if len(inputs) == 6 else torch.zeros_like(cell)
    masked_time = time_id * keep[:, 2]
    condition = _compute_condition_id(masked_concentration, masked_time, condition_id_lookup=condition_id_lookup)
    result = (masked_cell, masked_concentration, masked_log_z, condition)
    if len(inputs) == 6:
        result += (masked_time, inputs[5] * keep[:, 2])
    return result


def dropout_environment(inputs, probability, *, condition_id_lookup):
    if not 0 <= probability <= 1:
        raise ValueError('environment field dropout must be between 0 and 1')
    presence = environment_presence(inputs)
    return mask_environment(inputs, torch.rand(presence.shape, device=presence.device) >= probability,
                            condition_id_lookup=condition_id_lookup)


def pattern_counts(inputs):
    presence = environment_presence(inputs).long()
    ids = (presence * presence.new_tensor([4, 2, 1])).sum(dim=-1)
    return torch.bincount(ids, minlength=8).cpu().numpy()
