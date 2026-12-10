"""MUTE新特征包的来源、文件、行映射及化学表契约。"""
import csv
import hashlib
import json
from pathlib import Path
import sys
import os
import subprocess

import numpy as np

from rna_lm_common import read_json, sha256_file, write_json

PREPARED_SCHEMA_VERSION = 2
PREPARED_FORMAT = 'MUTE_prepared_features_v2'
FEATURE_SPEC_ID = 'MUTE_multimodal_features_v2'
REFERENCE_RELATIVE = 'data/reference/overhang_shared_site_20260802/features/modification_feature_reference.json'
ARRAY_SHAPES = {'td': (24,), 'antisense_fp': (21,2048), 'sense_fp': (21,2048),
                'spot': (63,8), 'overhang_base_ids': (2,), 'overhang_modification_ids': (2,),
                'sirna_lm': (21,768), 'mrna_lm': (63,768)}


def row_identity(row):
    keys = ('row_idx','input_row','siRNA','sense','mRNA','antisense_modifications',
            'sense_modifications','AS_overhang','AS_overhang_modifications','fragment','offset')
    payload = {key: str(row[key]) for key in keys}
    return hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def load_feature_reference(root, path=None, expected_sha256=None):
    path = Path(path) if path is not None else Path(root)/REFERENCE_RELATIVE
    if not path.is_absolute(): path = Path(root)/path
    actual_hash = sha256_file(path)
    if expected_sha256 is not None and actual_hash != expected_sha256:
        raise ValueError('模型绑定的特征规范签名不符')
    metadata = read_json(path)
    if metadata.get('schema_version') != 1 or metadata.get('feature_spec_id') != FEATURE_SPEC_ID:
        raise ValueError('不支持的MUTE特征规范')
    npz = path.with_suffix('.npz')
    if sha256_file(npz) != metadata['arrays_sha256']:
        raise ValueError('权威化学参考数组签名不符')
    with np.load(npz,allow_pickle=False) as data:
        tokens = data['tokens'].tolist(); ecfp = data['ecfp'].copy(); maccs = data['maccs'].copy()
    if len(set(tokens)) != len(tokens) or tokens[0] != '<PAD>' or ecfp.shape != (len(tokens),2048) or maccs.shape != (len(tokens),166):
        raise ValueError('权威修饰参考结构不符')
    if np.any(ecfp[0]) or np.any(maccs[0]) or not np.isfinite(ecfp).all() or not np.isfinite(maccs).all():
        raise ValueError('权威化学参考的PAD或数值无效')
    return {'tokens':tokens,'ecfp':ecfp,'maccs':maccs,
            'inference_supported':set(metadata['inference_supported']),
            'metadata':metadata,'sha256':actual_hash,'path':path}


def validate_chemical_table(vocab, table, ids, reference):
    vocab=list(vocab);table=np.asarray(table);ids=np.asarray(ids)
    if not vocab or vocab[0]!='<PAD>' or len(set(vocab)) != len(vocab):
        raise ValueError('化学vocab须唯一且PAD=0')
    if table.shape != (len(vocab),2048) or not np.isfinite(table).all() or np.any(table[0]):
        raise ValueError('化学表维度、PAD或有限性错误')
    if not np.issubdtype(ids.dtype,np.integer) or np.any(ids<0) or np.any(ids>=len(vocab)):
        raise ValueError('修饰ID必须按声明vocab索引')
    lookup={name:i for i,name in enumerate(reference['tokens'])}
    for index,token in enumerate(vocab):
        if token not in lookup or not np.array_equal(table[index],reference['ecfp'][lookup[token]]):
            raise ValueError('修饰token/指纹与权威规范不符: '+str(token))
        if token!='<PAD>' and token not in reference['inference_supported'] and np.any(ids==index):
            raise ValueError('用户推理不支持缺少SMILES的token: '+token)


def validate_prepared_schema(manifest):
    if manifest.get('schema_version') != PREPARED_SCHEMA_VERSION or manifest.get('format') != PREPARED_FORMAT:
        raise ValueError('新正式模型只接受MUTE_prepared_features_v2；旧包须先逐项验收')
    required=('feature_spec_id','feature_reference_sha256','input_sha256','input_rows','ready_rows','error_rows',
              'feature_file_sha256','model_inputs_sha256','rows_sha256','generation_sources','generation_runtimes','enabled_features','arrays','row_identity_sha256')
    missing=[key for key in required if key not in manifest]
    if missing:raise ValueError('特征包缺少必需来源/映射字段: '+', '.join(missing))
    if manifest['feature_spec_id'] != FEATURE_SPEC_ID:
        raise ValueError('特征规范ID不符')
    if manifest['ready_rows']+manifest['error_rows'] != manifest['input_rows']:
        raise ValueError('特征成功/错误行计数不符')


def _current_generation_sources(root, reference):
    sources = dict(reference['metadata']['generation_sources'])
    for relative in ('scripts/feature_contract.py', 'scripts/feature_preparation.py'):
        if relative in sources:
            sources[relative] = sha256_file(Path(root) / relative)
    return sources


def verify_generation_sources(root, reference):
    """新生成时核对真实代码和模型，不能把当前hash冒充历史hash。"""
    sources = _current_generation_sources(root, reference)
    for relative, expected in sources.items():
        if sha256_file(Path(root)/relative) != expected:
            raise ValueError('特征生成来源与当前源码或特征规范不符: '+relative)
    return dict(sources)


def read_prepared_package(prepared, reference, *, project_root):
    if project_root is None:raise ValueError('特征身份验收必须显式传入项目根')
    prepared=Path(prepared);manifest=read_json(prepared/'manifest.json')
    validate_prepared_schema(manifest)
    if manifest['feature_reference_sha256'] != reference['sha256']:
        raise ValueError('特征包与模型所绑定的特征规范不一致')
    runtimes=manifest['generation_runtimes']
    expected=reference['metadata']['worker_runtimes']
    if manifest['enabled_features'] != sorted(ARRAY_SHAPES) or not isinstance(runtimes,dict) or 'chemistry' not in runtimes:
        raise ValueError('特征能力或实际运行版本证据不完整')
    if any(kind not in expected or runtime!=expected[kind] for kind,runtime in runtimes.items()):
        raise ValueError('实际生成运行版本与规范不符')
    if manifest['ready_rows'] and set(runtimes)!=set(expected):
        raise ValueError('成功行缺少实际SPOT/ERNIE运行版本证据')
    if manifest['generation_sources'] != _current_generation_sources(project_root, reference):
        raise ValueError('生成代码/模型证据与当前源码或特征规范不符，请从原始 CSV 重新生成特征包')
    for name,key in [('features.npz','feature_file_sha256'),('rows.csv','rows_sha256'),('model_inputs.csv','model_inputs_sha256'),('input.csv','input_sha256')]:
        if sha256_file(prepared/name) != manifest[key]:
            raise ValueError('特征包文件校验失败: '+name)
    def rows(name):
        with (prepared/name).open(encoding='utf-8-sig',newline='') as f:
            reader=csv.DictReader(f);return list(reader),list(reader.fieldnames)
    output_rows,fields=rows('rows.csv');model_rows,_=rows('model_inputs.csv');input_rows,_=rows('input.csv')
    with np.load(prepared/'features.npz',allow_pickle=False) as archive:
        data={key:archive[key] for key in archive.files}
    indices=data['input_indices']
    if not np.issubdtype(indices.dtype,np.integer) or indices.ndim!=1 or len(set(indices.tolist()))!=len(indices):
        raise ValueError('input_indices必须是不重复的原始行号')
    if len(output_rows)!=manifest['input_rows'] or len(input_rows)!=len(output_rows) or len(model_rows)!=len(indices) or len(indices)!=manifest['ready_rows']:
        raise ValueError('输入与模型行映射计数不符')
    if np.any(indices<0) or np.any(indices>=len(output_rows)):
        raise ValueError('输入行号越界')
    if len(manifest['row_identity_sha256'])!=len(indices):raise ValueError('逐行身份签名数量不符')
    ready_set=set(indices.tolist())
    for i,(source,row) in enumerate(zip(input_rows,output_rows)):
        if str(row['input_row'])!=str(i+1) or any(row.get(key)!=value for key,value in source.items() if key!='sample_id' or value):
            raise ValueError('原始输入身份或行顺序改变')
        if (i in ready_set)!=(row['prediction_status']=='ready'):
            raise ValueError('逐行成功/错误状态与input_indices不符')
    for i,row in enumerate(model_rows):
        if int(row['row_idx'])!=i or int(row['input_row'])!=int(indices[i])+1 or row_identity(row)!=manifest['row_identity_sha256'][i]:
            raise ValueError('模型行到原始输入的身份绑定不符')
        from feature_preparation import prepare_sequence_identity
        identity=prepare_sequence_identity(dict(input_rows[int(indices[i])]),Path(project_root),reference['inference_supported'])
        expected={'siRNA':identity['siRNA'],'sense':identity['sense'],'mRNA':identity['mRNA'],
                  'antisense_modifications':' '.join(identity['antisense_mods']),
                  'sense_modifications':' '.join(identity['sense_mods']),
                  'AS_overhang':identity['overhang_bases'],'AS_overhang_modifications':' '.join(identity['overhang_mods']),
                  'fragment':identity['fragment'],'offset':str(identity['offset'])}
        for key,value in expected.items():
            if row[key]!=value:
                raise ValueError('模型序列/窗口与对应原始输入不符: input_row={}/{}'.format(int(indices[i])+1,key))
    for name,shape in ARRAY_SHAPES.items():
        if len(indices)==0 and name not in data:continue
        arr=data[name];declared=manifest['arrays'][name]
        if arr.shape!=(len(indices),)+shape or list(arr.shape)!=declared['shape'] or str(arr.dtype)!=declared['dtype'] or not np.isfinite(arr).all():
            raise ValueError('特征数组形状、dtype、有限性不符: '+name)
    validate_chemical_table(data['modification_vocab'].tolist(),data['modification_ecfp_table'],data['overhang_modification_ids'] if len(indices) else np.empty((0,2),dtype=np.int64),reference)
    token_idx={name:i for i,name in enumerate(reference['tokens'])}
    for i,row in enumerate(model_rows):
        for strand,name in [('antisense','antisense_fp'),('sense','sense_fp')]:
            tokens=row[strand+'_modifications'].split()
            if len(tokens)>21 or any(t not in reference['inference_supported'] for t in tokens):
                raise ValueError('核心修饰token不符合输入契约')
            expected=np.zeros((21,2048),dtype=np.uint8)
            if tokens:expected[:len(tokens)]=reference['ecfp'][[token_idx[t] for t in tokens]]
            if not np.array_equal(data[name][i],expected):
                raise ValueError('核心指纹与逐位修饰身份不符')
        modifications=row['AS_overhang_modifications'].split()
        bases=row['AS_overhang']
        if len(modifications)!=len(bases) or len(bases)>2:
            raise ValueError('overhang碱基与修饰位置数不一致')
        supplied_vocab={name:j for j,name in enumerate(data['modification_vocab'].tolist())}
        expected_mod=[supplied_vocab[t] for t in modifications]+[0]*(2-len(modifications))
        expected_base=['XACGU'.index(t) for t in bases]+[0]*(2-len(bases))
        if not np.array_equal(data['overhang_modification_ids'][i],expected_mod) or not np.array_equal(data['overhang_base_ids'][i],expected_base):
            raise ValueError('overhang ID与逐位输入身份不符')
    return manifest,output_rows,fields,model_rows,data


def write_prepared_manifest(prepared, root, reference, input_rows, ready_rows, source_hashes, generation_runtimes):
    prepared=Path(prepared)
    with (prepared/'model_inputs.csv').open(newline='',encoding='utf-8') as f:model_rows=list(csv.DictReader(f))
    with np.load(prepared/'features.npz',allow_pickle=False) as data:
        arrays={key:{'shape':list(data[key].shape),'dtype':str(data[key].dtype)} for key in data.files}
    payload={'schema_version':PREPARED_SCHEMA_VERSION,'format':PREPARED_FORMAT,'feature_spec_id':FEATURE_SPEC_ID,
             'feature_reference_sha256':reference['sha256'],'input_sha256':sha256_file(prepared/'input.csv'),
             'input_rows':input_rows,'ready_rows':ready_rows,'error_rows':input_rows-ready_rows,
             'feature_file_sha256':sha256_file(prepared/'features.npz'),
             'model_inputs_sha256':sha256_file(prepared/'model_inputs.csv'),'rows_sha256':sha256_file(prepared/'rows.csv'),
             'generation_sources':source_hashes,'generation_runtimes':generation_runtimes,'enabled_features':sorted(ARRAY_SHAPES),'arrays':arrays,'row_identity_sha256':[row_identity(row) for row in model_rows],
             'overhang_base_ids':{'X':0,'A':1,'C':2,'G':3,'U':4},'overhang_presence':'modification_id != 0'}
    write_json(prepared/'manifest.json',payload)
    return payload


def create_feature_reference(root, output_prefix):
    """用现有算法建立小型权威参考，后续仍须与旧训练有效数组逐bit核对。"""
    root=Path(root);prefix=Path(output_prefix)
    if prefix.with_suffix('.npz').exists() or prefix.with_suffix('.json').exists():
        raise FileExistsError('不得覆盖已存在的修饰参考')
    sys.path.insert(0,str(root/'data/process_demo/scripts/fingerprint/code'))
    from smiles_db import load_smiles_db, DEFAULT_XLSX_PATH
    from ecfp_encoder import CmSiRNAECFPEncoder
    from maccs_encoder import CmSiRNAMACCSEncoder
    from rdkit import rdBase
    database=load_smiles_db()
    ecfp=CmSiRNAECFPEncoder(smiles_db=database);maccs=CmSiRNAMACCSEncoder(smiles_db=database)
    tokens=['<PAD>']+sorted(database)
    ecfp_array=np.concatenate([np.zeros((1,2048),dtype=np.uint8),np.stack([ecfp.encode(t) for t in tokens[1:]]).astype(np.uint8)])
    maccs_array=np.concatenate([np.zeros((1,166),dtype=np.uint8),np.stack([maccs.encode(t) for t in tokens[1:]]).astype(np.uint8)])
    prefix.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(prefix.with_suffix('.npz'),tokens=np.asarray(tokens),ecfp=ecfp_array,maccs=maccs_array)
    relative_sources=['scripts/feature_contract.py','scripts/feature_preparation.py','scripts/feature_workers.py','scripts/sequence_encoding.py',
                      'data/process_demo/scripts/process.py','data/process_demo/scripts/SPOT_RNA_features.py',
                      'data/process_demo/scripts/utils/sense_filter.py','data/process_demo/scripts/remove_3prime_overhang.py',
                      'data/process_demo/scripts/fingerprint/code/ecfp_encoder.py','data/process_demo/scripts/fingerprint/code/maccs_encoder.py',
                      'data/process_demo/scripts/fingerprint/code/smiles_db.py',str(DEFAULT_XLSX_PATH.relative_to(root))]
    ernie='third_party/ERNIE-RNA/pilot_run_20260711/ernie_rna/checkpoint/ERNIE-RNA_pretrain.pt'
    relative_sources.append(ernie)
    spot_files=sorted((root/'third_party/SPOT-RNA/SPOT-RNA-models').glob('model*'))
    if len(spot_files)!=15:raise ValueError('SPOT-RNA五模型的meta/index/data来源不齐全')
    relative_sources.extend(str(p.relative_to(root)) for p in spot_files if p.is_file())
    ernie_repo=root/'third_party/ERNIE-RNA/repository'
    ernie_rules=sorted(ernie_repo.rglob('*.py')) + sorted((ernie_repo/'src/dict').glob('*'))
    spot_rules=sorted((root/'third_party/SPOT-RNA/utils').rglob('*.py'))
    relative_sources.extend(str(p.relative_to(root)) for p in ernie_rules+spot_rules if p.is_file())
    source_hashes={rel:sha256_file(root/rel) for rel in relative_sources}
    from feature_preparation import worker_python
    worker_runtimes={}
    for kind,name in [('chemistry','current'),('ernie','ernie-rna-pilot'),('spot','spot-rna')]:
        command=[str(worker_python(None,name)),str(root/'scripts/feature_workers.py'),
                 '--project_root',str(root),'--kind',kind,'--probe_runtime']
        result=subprocess.run(command,env=dict(os.environ,CUDA_VISIBLE_DEVICES='-1',PYTHONDONTWRITEBYTECODE='1'),
                              check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,universal_newlines=True)
        worker_runtimes[kind]=json.loads(result.stdout)

    write_json(prefix.with_suffix('.json'),{'schema_version':1,'project':'MUTE','feature_spec_id':FEATURE_SPEC_ID,
              'arrays_sha256':sha256_file(prefix.with_suffix('.npz')),'generation_sources':source_hashes,
              'inference_supported':sorted(t for t in database if database[t] is not None),
              'known_no_smiles_training_zero':sorted(t for t in database if database[t] is None),
              'chemistry':{'ecfp_radius':2,'ecfp_dim':2048,'use_counts':False,'countSimulation':False,'maccs_dim':166,'maccs_bits':'1..166'},
              'rules':{'TD':'24项，当前顺序与热力学规则','SPOT':'63x8，原八通道和截断残差','ERNIE':'AS21x768/mRNA63x768，layer11，既有X规则','overhang_positions':2},
              'runtime':{'python':sys.version.split()[0],'numpy':np.__version__,'rdkit':rdBase.rdkitVersion},
              'worker_runtimes':worker_runtimes,
              'source_hash_meaning':'本次规范建立时实际文件hash；旧数组来源须由已有证据及逐bit核对单独验收，不冒充历史生成hash'})
    return load_feature_reference(root,prefix.with_suffix('.json'))
