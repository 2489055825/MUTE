"""MUTE新LM缓存与正式checkpoint侧车契约。"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from project_root import project_relative, resolve_path

RNA_LM_SCHEMA_VERSION=2
DEFAULT_RNA_LM_ROOT='data/RNA_LM'
RNA_LM_ARCHITECTURE='ERNIE_RNA_mean_pool_128x2'
OVERHANG_ARCHITECTURE='shared_site_ordered_linear_v1'
MODEL_ARCHITECTURE='MUTE_attention_joint_v2'
SIDECAR_SCHEMA_VERSION=2
MODEL_PARAMETER_NAMES=('lstm_dim','n_head','n_layers','lm1','lm2','env_emb_dim','env_hidden_dim','env_dropout','time_emb_dim')


def sha256_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def write_json(path,payload):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(payload,ensure_ascii=False,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def validate_manifest(manifest,component='ernie'):
    if manifest.get('schema_version')!=RNA_LM_SCHEMA_VERSION or manifest.get('component')!=component:
        raise ValueError('不支持的RNA-LM manifest版本或组件')
    required=('source_manifest_sha256','datasets','dataset_files','maps','files','sirna_shape','mrna_shape','dtype','checkpoint_sha256')
    missing=[key for key in required if key not in manifest]
    if missing:raise ValueError('新LM包缺少必需来源字段: '+', '.join(missing))
    if any(key in manifest for key in ('sense_shape','sense_count')) or any(name.startswith('sense') for name in manifest['files']):
        raise ValueError('新正式LM包只包含AS/mRNA内容')


def validate_array(path,expected_shape,dtype=np.float32):
    array=np.load(path,mmap_mode='r')
    if tuple(array.shape)!=tuple(expected_shape) or array.dtype!=np.dtype(dtype):
        raise ValueError('RNA-LM数组形状或dtype不符: '+str(path))
    for offset in range(0,len(array),128):
        if not np.isfinite(array[offset:offset+128]).all():raise ValueError('RNA-LM数组有非有限值: '+str(path))
    return array


def checkpoint_sidecar_path(checkpoint_path):
    return Path(checkpoint_path).with_suffix('.json')


def rna_lm_manifest_signature(root):
    path=Path(root)/'ernie/manifest.json'
    # 沿用现有签名构造；manifest内容版本已显式升级。
    h=hashlib.sha256();h.update(path.name.encode());h.update(sha256_file(path).encode('ascii'))
    return h.hexdigest()


def _formal_sidecar_config(args,manifest_sha256=None,stage=None):
    from environment_inputs import serializable_environment_config
    from loader import load_env_config
    from feature_contract import load_feature_reference
    root=Path(args.project_root).resolve()
    stage=stage if stage is not None else args.stage
    if stage not in ('seq_only','env_only','joint_finetune'):raise ValueError('侧车必须记录实际训练阶段')
    use_env=stage!='seq_only'
    environment=load_env_config(args.env_config,project_root=root)
    reference=load_feature_reference(root)
    if manifest_sha256 is None:raise ValueError('LM manifest签名必填')
    config={'schema_version':SIDECAR_SCHEMA_VERSION,'architecture':MODEL_ARCHITECTURE,'stage':stage,
            'rna_lm_architecture':RNA_LM_ARCHITECTURE,'rna_lm_root':project_relative(args.rna_lm_root,root),
            'manifest_sha256':manifest_sha256,'sequence_encoding':args.sequence_encoding,
            'use_td':not args.no_td,'fp_type':args.fp_type,'fp_dim':int(args.fp_dim),
            'use_sense_encoder':bool(args.use_sense_encoder),'use_sense_fp':bool(args.use_sense_fp),
            'use_spot':bool(args.use_spot),'spot_dim':int(args.spot_dim),'zero_x_spot':bool(args.zero_x_spot),
            'use_as_overhang':bool(args.use_as_overhang),'overhang_dim':int(args.overhang_dim),
            'overhang_architecture':OVERHANG_ARCHITECTURE,'use_env':use_env,
            'use_env_time':use_env and bool(args.use_env_time),'time_emb_dim':int(args.time_emb_dim),
            'env_mode':args.env_mode,'env_missing_inputs':bool(args.env_missing_inputs),
            'env_field_dropout':float(args.env_field_dropout),
            'env_config':project_relative(args.env_config,root),'env_config_sha256':sha256_file(args.env_config),
            'environment_config':serializable_environment_config(environment),
            'feature_reference':project_relative(reference['path'],root),'feature_reference_sha256':reference['sha256'],
            'model_parameters':{key:getattr(args,key) for key in MODEL_PARAMETER_NAMES}}
    for enabled,path_key,hash_key,value in [
        (args.use_as_overhang,'overhang_feature_bank','overhang_feature_bank_sha256',args.overhang_feature_bank),
        (args.fp_type!='none','fp_bank','fp_bank_sha256',args.fp_npz)]:
        config[path_key]=project_relative(value,root) if enabled else None
        config[hash_key]=sha256_file(value) if enabled else None
    return config


def write_checkpoint_sidecar(checkpoint_path,args,manifest_sha256=None,stage=None):
    config=_formal_sidecar_config(args,manifest_sha256,stage)
    config['checkpoint_sha256']=sha256_file(checkpoint_path)
    write_json(checkpoint_sidecar_path(checkpoint_path),config)


def load_checkpoint_sidecar(checkpoint_path):
    config=read_json(checkpoint_sidecar_path(checkpoint_path))
    if config.get('schema_version')!=SIDECAR_SCHEMA_VERSION or config.get('architecture')!=MODEL_ARCHITECTURE:
        raise ValueError('只支持MUTE_attention_joint_v2及schema2侧车；旧权重不迁移')
    required=('checkpoint_sha256','stage','use_env','rna_lm_root','manifest_sha256','model_parameters','environment_config',
              'env_config','env_config_sha256','feature_reference','feature_reference_sha256',
              'sequence_encoding','use_td','fp_type','fp_dim','use_sense_encoder','use_sense_fp',
              'use_spot','spot_dim','zero_x_spot','use_as_overhang','overhang_dim','overhang_architecture',
              'env_mode','env_missing_inputs','use_env_time','time_emb_dim','env_field_dropout')
    missing=[key for key in required if key not in config]
    if missing:raise ValueError('checkpoint侧车缺少必需字段: '+', '.join(missing))
    if set(config['model_parameters'])!=set(MODEL_PARAMETER_NAMES):
        raise ValueError('侧车有效结构参数缺失或包含旧参数')
    if config['stage'] not in ('seq_only','env_only','joint_finetune') or config['use_env']!=(config['stage']!='seq_only'):
        raise ValueError('侧车训练阶段与环境能力不符')
    if config['use_as_overhang'] and (not config.get('overhang_feature_bank') or not config.get('overhang_feature_bank_sha256')):
        raise ValueError('启用overhang却缺少必需来源签名')
    if config['fp_type']!='none' and (not config.get('fp_bank') or not config.get('fp_bank_sha256')):
        raise ValueError('启用指纹却缺少必需来源签名')
    return config


def validate_checkpoint_assets(config,root):
    from loader import load_env_config
    from environment_inputs import serializable_environment_config
    from feature_contract import load_feature_reference
    lm=resolve_path(config['rna_lm_root'],root)
    if rna_lm_manifest_signature(lm)!=config['manifest_sha256']:raise ValueError('RNA-LM manifest签名与权重不符')
    validate_manifest(read_json(lm/'ernie/manifest.json'))
    env_path=resolve_path(config['env_config'],root)
    if sha256_file(env_path)!=config['env_config_sha256']:raise ValueError('环境配置文件签名与权重不符')
    environment=load_env_config(env_path,project_root=root)
    if serializable_environment_config(environment)!=config['environment_config']:raise ValueError('环境配置内容与权重侧车不符')
    load_feature_reference(root,config['feature_reference'],config['feature_reference_sha256'])
    for enabled,key,sha in [(config['use_as_overhang'],'overhang_feature_bank','overhang_feature_bank_sha256'),(config['fp_type']!='none','fp_bank','fp_bank_sha256')]:
        if enabled and sha256_file(resolve_path(config[key],root))!=config[sha]:raise ValueError('权重绑定的必需特征文件签名不符: '+key)
    return environment


def apply_checkpoint_lm_config(args,checkpoint_path):
    config=load_checkpoint_sidecar(checkpoint_path)
    if sha256_file(checkpoint_path)!=config['checkpoint_sha256']:
        raise ValueError('阶段交接权重内容与侧车绑定不符')
    root=Path(args.project_root).resolve();validate_checkpoint_assets(config,root)
    requested={'sequence_encoding':args.sequence_encoding,'use_td':not args.no_td,
               'fp_type':args.fp_type,'use_sense_encoder':args.use_sense_encoder,
               'use_sense_fp':args.use_sense_fp,'use_spot':args.use_spot,
               'zero_x_spot':args.zero_x_spot,'use_as_overhang':args.use_as_overhang}
    for key,value in requested.items():
        if config[key]!=value:raise ValueError('阶段交接的有效输入能力不一致: '+key)
    if sha256_file(args.env_config)!=config['env_config_sha256']:
        raise ValueError('阶段交接不得混用不同环境配置')
    environment_only_parameters={'env_emb_dim','env_hidden_dim','env_dropout','time_emb_dim'}
    for key in MODEL_PARAMETER_NAMES:
        # seq_only没有环境支路，只有这份明确列表可在新增支路时设置。
        if not config['use_env'] and key in environment_only_parameters:continue
        if config['model_parameters'][key]!=getattr(args,key):
            raise ValueError('阶段交接结构参数不一致: '+key)
    for enabled,key in [(args.fp_type!='none','fp_dim'),(args.use_spot,'spot_dim'),
                        (args.use_as_overhang,'overhang_dim')]:
        if enabled and config[key]!=getattr(args,key):raise ValueError('阶段交接结构参数不一致: '+key)
    if config['use_env']:
        for key in ('use_env_time','env_missing_inputs'):
            if config[key]!=getattr(args,key):raise ValueError('阶段交接环境结构不一致: '+key)
    if args.fp_type!='none' and sha256_file(args.fp_npz)!=config['fp_bank_sha256']:
        raise ValueError('阶段交接不得混用不同指纹包')
    args.rna_lm_root=resolve_path(config['rna_lm_root'],root)
    if config['use_as_overhang']:args.overhang_feature_bank=resolve_path(config['overhang_feature_bank'],root)
    return config


def load_formal_state_dict(model,state,allow_missing_env=False):
    """只有明确seq_only→env_only交接允许新增整条环境支路。"""
    expected=set(model.state_dict());provided=set(state)
    missing=sorted(expected-provided);unexpected=sorted(provided-expected)
    env_prefixes=tuple(model.env_conditioning_prefixes())
    source_has_env=any(key.startswith('environment_logit_branch.') for key in provided)
    allowed=allow_missing_env and not source_has_env and env_prefixes and all(key.startswith(env_prefixes) for key in missing)
    if unexpected or (missing and not allowed):
        raise RuntimeError('正式权重/模型不匹配: missing={}, unexpected={}'.format(missing[:4],unexpected[:4]))
    current=model.state_dict()
    for key,value in state.items():
        if key.endswith('condition_id_lookup') and not torch.equal(value.cpu(),current[key].cpu()):
            raise RuntimeError('权重中的联合查找表与当前共享表不符')
    result=model.load_state_dict(state,strict=not bool(missing))
    return list(result.missing_keys),list(result.unexpected_keys)
