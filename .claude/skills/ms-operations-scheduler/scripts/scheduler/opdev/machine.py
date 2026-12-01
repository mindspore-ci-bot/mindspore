"""Editable machine inputs -> pinned runtime config; no user-specific paths in code."""
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

import yaml

from opdev.util import digest, git

PATTERN=re.compile(r'\$\{([^}]+)\}')
SECRET=re.compile(r'(api[_-]?key|access[_-]?token|password|secret)',re.I)


def expand_profile(data, directory):
    def lookup(name, stack):
        if name=='HOME':return str(Path.home())
        if name.startswith('env:'):
            key=name[4:]
            if SECRET.search(key):raise ValueError('Secrets must use from_env references, not interpolation')
            if key not in os.environ:raise ValueError('Missing environment variable: '+key)
            return os.environ[key]
        if name in stack:raise ValueError('Cyclic machine reference: '+name)
        value=data
        for key in name.split('.'):
            if not isinstance(value,dict) or key not in value:raise ValueError('Unknown machine reference: '+name)
            value=value[key]
        if not isinstance(value,(str,int)):raise ValueError('Machine reference must be a scalar: '+name)
        resolved=resolve(str(value),stack+(name,))
        if name.startswith('paths.'):
            p=Path(resolved);resolved=os.path.abspath(directory/p if not p.is_absolute() else p)
        return resolved
    def resolve(value,stack=()):
        if isinstance(value,str):
            return os.path.expanduser(PATTERN.sub(lambda m:lookup(m[1],stack),value))
        if isinstance(value,list):return [resolve(v,stack) for v in value]
        if isinstance(value,dict):return {k:resolve(v,stack) for k,v in value.items()}
        return value
    expanded=resolve(copy.deepcopy(data))
    def absolute(value):
        path=Path(value)
        return os.path.abspath(directory/path if not path.is_absolute() else path)
    for key,value in expanded.get('paths',{}).items():
        if value is not None:expanded['paths'][key]=absolute(value)
    # Resolve again with absolute path roots, so nested references do not depend on cwd.
    expanded=resolve(expanded)
    return expanded


def validate_agent(agent):
    if agent.get('kind','codex') not in ('codex','opencode'):raise ValueError('agent.kind must be codex or opencode')
    if not isinstance(agent.get('extra_args',[]),list):raise ValueError('agent.extra_args must be an argv list')
    for key,value in agent.get('environment',{}).items():
        if SECRET.search(key) and not (isinstance(value,dict) and set(value)=={'from_env'}):
            raise ValueError('agent secret '+key+' must use from_env')
        if not isinstance(value,str) and not (isinstance(value,dict) and set(value)=={'from_env'} and isinstance(value['from_env'],str)):
            raise ValueError('agent.environment values must be strings or from_env references')


def agent_environment(settings):
    env=dict(os.environ)
    for key,value in settings.get('environment',{}).items():
        if isinstance(value,dict):
            ref=value['from_env']
            if ref not in os.environ:raise ValueError('Missing agent credential environment variable: '+ref)
            value=os.environ[ref]
        env[key]=value
    return env


def compile_profile(path):
    path=Path(path).resolve();raw=yaml.safe_load(path.read_text())
    if not isinstance(raw,dict) or raw.get('version')!=2:raise ValueError('Machine configuration version must be 2')
    allowed={'version','paths','agent','target','resources','sources','testing','runtime','build','delivery','timeouts','poll_seconds','max_repairs','review'}
    if set(raw)-allowed:raise ValueError('Unknown machine fields: '+','.join(sorted(set(raw)-allowed)))
    profile=expand_profile(raw,path.parent);paths=profile.get('paths',{})
    for key in ('repo','python','skill','state','worktrees','locks'):
        if not paths.get(key):raise ValueError('Missing paths.'+key)
    resources=profile.get('resources',{});agents=resources.get('agents',8);slots=resources.get('build_slots',8)
    tests=resources.get('tests',len(resources.get('devices',[])) or 1)
    if any(type(n) is not int or not 1<=n<=8 for n in (agents,slots,tests)):raise ValueError('agents/build_slots/tests must be 1..8')
    chip=resources.get('chip')
    if not chip:raise ValueError('resources.chip is required')
    review=profile.get('review',{})
    if not isinstance(review,dict) or set(review)-{'primary_scope'}:
        raise ValueError('Unknown review fields')
    primary_scope=review.get('primary_scope','pr_issue_format')
    if primary_scope not in ('pr_issue_format','implementation_and_delivery'):
        raise ValueError('invalid review.primary_scope')
    agent=profile.get('agent',{'kind':'codex'});validate_agent(agent)
    if set(agent)-{'kind','executable','model','profile','agent','extra_args','environment'}:raise ValueError('Unknown agent fields')
    sources=profile.get('sources',{})
    for name,source in sources.items():
        if not source.get('repo') or not re.fullmatch('[0-9a-f]{40}',str(source.get('commit',''))):
            raise ValueError('sources.'+name+' requires repo and fixed full commit')
        if not Path(source['repo']).is_absolute():source['repo']=str((path.parent/source['repo']).resolve())
    testing=profile.get('testing',{});parity=testing.get('parity',{})
    if not parity.get('repo') or not parity.get('branch'):raise ValueError('testing.parity repo and branch are required')
    if not Path(parity['repo']).is_absolute():parity['repo']=str((path.parent/parity['repo']).resolve())
    build=profile.get('build',{});jobs=build.get('jobs',16)
    if type(jobs) is not int or not 1<=jobs<=512:raise ValueError('build.jobs must be 1..512')
    if not isinstance(build.get('args'),list) or not all(isinstance(v,str) for v in build['args']):raise ValueError('build.args must be official build.sh argv')
    if any(v=='-j' or re.fullmatch(r'-j\d+',v) for v in build['args']):raise ValueError('Set build.jobs instead of -j in build.args')
    for name in ('toolchain','recipe_reference','dependency_reference','dependency_pristine'):
        if build.get(name):build[name]=str((path.parent/Path(build[name])).resolve())
    for name in ('config_file','directory'):
        if build.get('ccache',{}).get(name):build['ccache'][name]=str((path.parent/Path(build['ccache'][name])).resolve())
    build['setup_scripts']=[str((path.parent/Path(v)).resolve()) for v in build.get('setup_scripts',[])]
    runtime=profile.get('runtime',{})
    for field in ('setup_scripts','prepend_path','prepend_library_path','pythonpath'):
        runtime[field]=[str((path.parent/Path(v)).resolve()) if not Path(v).is_absolute() else v for v in runtime.get(field,[])]
    variables=runtime.get('variables',{})
    if any(SECRET.search(k) for k in variables):raise ValueError('Keep credentials outside runtime.variables')
    timeout={**{'analyze':2400,'admit':2400,'develop':7200,'test_assets':600,'check':900,'build':7200,'test':7200,'review':2400,'deliver':1800,'triage':1800,'probe':900},**profile.get('timeouts',{})}
    stages={}
    for name,module in {'analyze':'skill_stage','admit':'admission','develop':'skill_stage','test_assets':'test_assets','check':'skill_stage','build':'project_stage','test':'project_stage','review':'skill_stage','deliver':'skill_stage','triage':'skill_stage','probe':'probe'}.items():
        stages[name]={'argv':[paths['python'],'-m','opdev.'+module],'timeout':timeout[name],'requires_device':name in ('admit','test','probe')}
    limits={name:agents for name in stages};limits.update(build=slots,test=tests,admit=tests,probe=tests,test_assets=1,deliver=1)
    data={'version':1,'state':paths['state'],'repo':paths['repo'],'build_repo':paths['repo'],
          'worktrees':paths['worktrees'],'locks':paths['locks'],'python':paths['python'],'skill':paths['skill'],
          'runtime':'mindspore','runtime_pythonpath':runtime['pythonpath'],'scheduling':'owned_sessions','workflow_v2':True,'workflow_schema':2,'primary_review_scope':primary_scope,
          'build_mode':'slots','build_slots':[str(Path(paths.get('build_slot_root', str(Path(paths['state'])/'build-slots')))/('slot-'+str(i))) for i in range(slots)],
          'agent_slots':agents,'limits':limits,'max_active_tasks':agents+slots,'build_backlog':slots,'max_repairs':profile.get('max_repairs',2),
          'devices':[{'id':v,'chip':chip} for v in resources.get('devices',[])],
          'default_chip':chip,'default_base':profile.get('target',{}).get('base','upstream/next_gen'),
          'device_policy':resources.get('device_policy',{'dynamic':True,'min_free_mb':9216,'cache_seconds':10}),
          'sources':sources,'test_assets':{'repo':parity['repo'],'branch':parity['branch'],'allowed_prefixes':parity.get('allowed_prefixes',['tests/st/pta_parity/'])},
          'agent':agent,'environment':variables,'stages':stages,'poll_seconds':profile.get('poll_seconds',1),
          'inputs':runtime['setup_scripts']+build.get('setup_scripts',[]),
          'artifact':{'kind':'wheel','source':str(Path(paths['repo'])/'.opdev/package/mindspore.whl')},
          'build_command':[paths['python'],'-m','opdev.portable_build','{build_repo}'],
          'build_cache_options':build.get('cache_options',{'ENABLE_TESTCASES':'OFF'}),
          'machine_build':build,'machine_runtime':runtime,'machine_acceptance':testing.get('atk',{'enabled':False}),
          'machine_profile':{'path':str(path),'sha256':digest(path)},'machine_target':profile.get('target',{})}
    delivery=profile.get('delivery',{}).get('gitcode',{})
    if delivery.get('token_env'):data['environment']['OPDEV_GITCODE_TOKEN_ENV']=delivery['token_env']
    if delivery.get('config_file'):data['environment']['OPDEV_GITCODE_CONFIG']=str((path.parent/Path(delivery['config_file'])).resolve())
    if testing.get('atk',{}).get('enabled') and 'atk' not in sources:raise ValueError('ATK enabled but sources.atk is missing')
    baseline=testing.get('baseline') or {}
    if baseline.get('commit') and baseline.get('artifact'):
        data['environment'].update(OPDEV_BASELINE_COMMIT=baseline['commit'],OPDEV_BASE_ARTIFACT=baseline['artifact'],OPDEV_BEFORE_ARTIFACT=baseline['artifact'])
    return data


def activate(config):
    """Read environment in memory; never serialize the full shell environment or keys."""
    runtime=config.get('machine_runtime',{})
    scripts=runtime.get('setup_scripts',[])
    for script in scripts:
        if not Path(script).is_file():raise ValueError('Environment script missing: '+script)
    env=dict(os.environ)
    if scripts:
        shell='set -e; for script in "$@"; do source "$script" >/dev/null; done; env -0'
        result=subprocess.run(['bash','-c',shell,'opdev-env',*scripts],capture_output=True,env=env,check=False)
        if result.returncode:raise ValueError('Environment setup failed; inspect the configured scripts (exit '+str(result.returncode)+')')
        env={os.fsdecode(k):os.fsdecode(v) for item in result.stdout.split(b'\0') if b'=' in item for k,v in [item.split(b'=',1)]}
    prepend=[str(Path(config['python']).parent),*runtime.get('prepend_path',[])]
    env['PATH']=os.pathsep.join(dict.fromkeys(prepend+env.get('PATH','').split(os.pathsep)))
    if runtime.get('prepend_library_path'):
        env['LD_LIBRARY_PATH']=os.pathsep.join(runtime['prepend_library_path']+[env.get('LD_LIBRARY_PATH','')]).rstrip(os.pathsep)
    env.update({k:str(v) for k,v in runtime.get('variables',{}).items()})
    env['PYTHONPATH']=str(Path(__file__).resolve().parents[1])+os.pathsep+env.get('PYTHONPATH','')
    return env


def check(path, runtime=False):
    from opdev.config import validate
    data=validate(compile_profile(path));errors=[]
    for name in ('pta','op_plugin','parity'):
        if name not in data['sources']:errors.append('Missing pinned source: sources.'+name)
    for key,value in data['agent'].get('environment',{}).items():
        if isinstance(value,dict) and value['from_env'] not in os.environ:errors.append('Missing agent environment reference: '+value['from_env'])
    for key in ('repo','skill'):
        if not Path(data[key]).is_dir():errors.append('Missing directory: '+key+' = '+data[key])
    if not Path(data['python']).is_file():errors.append('Missing Python executable: '+data['python'])
    for file in data['inputs']:
        if not Path(file).is_file():errors.append('Missing environment script: '+file)
    for name,source in data['sources'].items():
        try:git(source['repo'],'rev-parse',source['commit']+'^{commit}')
        except (OSError,subprocess.CalledProcessError):errors.append('Missing repository/commit: sources.'+name)
    try:git(data['test_assets']['repo'],'rev-parse',data['test_assets']['branch']+'^{commit}')
    except (OSError,subprocess.CalledProcessError):errors.append('Missing test branch')
    build=data['machine_build'];ccache=build.get('ccache',{})
    if build.get('toolchain'):
        for name in ('gcc','g++'):
            if not (Path(build['toolchain'])/'bin'/name).is_file():errors.append('Missing toolchain executable: '+name)
    if ccache.get('config_file') and not Path(ccache['config_file']).is_file():errors.append('Missing ccache config_file')
    if runtime and not errors:
        env=activate(data)
        for binary in (data['agent'].get('executable') or data['agent'].get('kind','codex'),ccache.get('executable') if ccache.get('enabled') else None):
            if binary and not shutil.which(binary,path=env['PATH']):errors.append('Executable unavailable: '+binary)
        result=subprocess.run([data['python'],'-c','import json, torch, torch_npu; print(json.dumps({"torch":torch.__version__,"torch_npu":torch_npu.__version__}))'],env=env,capture_output=True,text=True,check=False)
        if result.returncode:errors.append('PTA import check failed; verify Python, CANN and runtime paths')
        else:
            for line in reversed(result.stdout.splitlines()):
                try:versions=json.loads(line)
                except ValueError:continue
                if isinstance(versions,dict) and 'torch' in versions and 'torch_npu' in versions:
                    data['runtime_versions']=versions;break
            if not data.get('runtime_versions'):errors.append('PTA version output could not be parsed')
    warnings=[]
    if not data['agent'].get('model'):warnings.append('agent.model is not pinned; CLI default will be used')
    return {'passed':not errors,'errors':errors,'warnings':warnings,'state':data['state'],'agent':{k:v for k,v in data['agent'].items() if k in ('kind','executable','model','profile','agent')},
            'chip':data['default_chip'],'devices':[v['id'] for v in data['devices']],
            'agents':data['agent_slots'],'build_slots':len(data['build_slots']),'jobs_per_build':build.get('jobs',16),
            'runtime_checked':runtime,'runtime_versions':data.get('runtime_versions'),'credentials':'external environment/config; not exported'}


def pin_inputs(config):
    paths=list(Path(__file__).parent.glob('*.py'))+[Path(v) for v in config.get('inputs',[])]
    paths += [p for p in Path(config['skill']).rglob('*') if p.is_file() and p.suffix in ('.py','.md') and '__pycache__' not in p.parts]
    return {str(p.resolve()):digest(p) for p in paths}


def runtime_defaults(config):
    for name,key in (('pta','PTA_PARITY_PTA_ROOT'),('op_plugin','PTA_PARITY_OP_PLUGIN_ROOT')):
        snapshot=config.get('source_snapshots',{}).get(name)
        if snapshot:config['environment'].setdefault(key,snapshot)
    if config.get('sources',{}).get('pta'):
        config['environment'].setdefault('PTA_PARITY_EXPECT_TORCH_NPU_COMMIT',config['sources']['pta']['commit'])
        config['environment'].setdefault('OPDEV_PTA_SOURCE',config['source_snapshots']['pta'])
    cann=os.environ.get('ASCEND_HOME_PATH')
    if cann:
        for relative in ('python/site-packages','opp/built-in/op_impl/ai_core/tbe'):
            path=Path(cann)/relative
            if path.is_dir() and str(path) not in config['runtime_pythonpath']:config['runtime_pythonpath'].append(str(path))
    config['host_environment']={k:os.environ.get(k,'') for k in ('LD_LIBRARY_PATH','ASCEND_HOME_PATH','ASCEND_OPP_PATH','CONDA_PREFIX')}


def export_profile(config):
    """Export editable inputs only. Runtime receipts, secrets and captured PATH are excluded."""
    paths={k:config[k] for k in ('repo','python','skill','state','worktrees','locks')}
    slots = config.get('build_slots', [])
    if slots and all(Path(p).name == 'slot-' + str(i) and Path(p).parent == Path(slots[0]).parent
                     for i, p in enumerate(slots)):
        paths['build_slot_root'] = str(Path(slots[0]).parent)
    variables={k:v for k,v in config.get('environment',{}).items() if k not in
               ('PATH','PTA_PARITY_PTA_ROOT','PTA_PARITY_OP_PLUGIN_ROOT','PTA_PARITY_EXPECT_TORCH_NPU_COMMIT',
                'OPDEV_PTA_SOURCE','OPDEV_BASELINE_COMMIT','OPDEV_BASE_ARTIFACT','OPDEV_BEFORE_ARTIFACT') and not SECRET.search(k)}
    scripts=config.get('machine_runtime',{}).get('setup_scripts') or [p for p in config.get('inputs',[]) if p.endswith('.sh') and 'build' not in Path(p).name]
    build=config.get('machine_build') or {'args':['-e','ascend','-V','910'],'jobs':16,'ccache':{'enabled':False},'wheel_pattern':'output/mindspore-*.whl'}
    devices=config.get('devices',[])
    agent=copy.deepcopy(config.get('agent',{'kind':'codex'}));validate_agent(agent)
    return {'version':2,'paths':paths,'agent':agent,
        'review':{'primary_scope':config.get('primary_review_scope','implementation_and_delivery')},
        'target':{'base':config.get('default_base','upstream/next_gen'),'repository':'mindspore/mindspore','branch':'next_gen'},
        'resources':{'chip':devices[0]['chip'] if devices else config.get('default_chip','A5'),
            'devices':[v['id'] for v in devices],'agents':config.get('agent_slots',8),
            'build_slots':len(config.get('build_slots',[])) or 8,'tests':config.get('limits',{}).get('test',8),'device_policy':config.get('device_policy',{})},
        'sources':copy.deepcopy(config.get('sources',{})),
        'testing':{'parity':copy.deepcopy(config['test_assets']),'atk':{'enabled':bool(config.get('machine_acceptance',{}).get('enabled',False))},
            'baseline':{'commit':config.get('environment',{}).get('OPDEV_BASELINE_COMMIT'),'artifact':config.get('environment',{}).get('OPDEV_BASE_ARTIFACT')}},
        'runtime':{'setup_scripts':scripts,'prepend_path':[],'pythonpath':config.get('runtime_pythonpath',[]),'variables':variables},
        'build':copy.deepcopy(build),'timeouts':{k:v.get('timeout',1800) for k,v in config['stages'].items()},
        'delivery':{'gitcode':{'token_env':'GITCODE_ACCESS_TOKEN','config_file':'~/.config/gitcode-skills/config.json'}}}
