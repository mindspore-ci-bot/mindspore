"""Official MindSpore build with machine-configured tools, cache and wheel selection."""
import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import time

from opdev import dependency_cache
from opdev.machine import activate, compile_profile
from opdev.util import digest, git, save


def recipe(repo):
    files=git(repo,'ls-tree','-r','HEAD','--','cmake','scripts/build','third_party/patch','metadef','dvm').splitlines()
    files=[v for v in files if v.split()[-1] not in ('cmake/package.cmake','cmake/package_mac.cmake','cmake/package_win.cmake')]
    from opdev.lifecycle import fingerprint
    return fingerprint(files)


def build(config, checkout):
    checkout=Path(checkout).resolve();settings=config['machine_build']
    if not (checkout/'build.sh').is_file():raise ValueError('No official build.sh in checkout')
    env=activate(config)
    if settings.get('setup_scripts'):
        env_config={'python':config['python'],'machine_runtime':{'setup_scripts':settings['setup_scripts']}}
        previous=dict(os.environ)
        try:os.environ.update(env);env=activate(env_config)
        finally:os.environ.clear();os.environ.update(previous)
    for key in settings.get('unset_environment',[]):env.pop(key,None)
    env.update({k:str(v) for k,v in settings.get('environment',{}).items()})
    for key,values in settings.get('prepend_environment',{}).items():
        env[key]=os.pathsep.join([*values,env.get(key,'')]).rstrip(os.pathsep)
    toolchain=settings.get('toolchain')
    if toolchain:
        env['PATH']=str(Path(toolchain)/'bin')+os.pathsep+env['PATH']
        env['CC']=str(Path(toolchain)/'bin/gcc')
        env['CXX']=str(Path(toolchain)/'bin/g++')
    ccache=settings.get('ccache',{})
    if ccache.get('enabled'):
        executable=shutil.which(ccache.get('executable','ccache'),path=env['PATH'])
        if not executable:raise ValueError('Configured ccache executable unavailable')
        env.update(CMAKE_C_COMPILER_LAUNCHER=executable,CMAKE_CXX_COMPILER_LAUNCHER=executable,CCACHE_BASEDIR=str(checkout))
        for key,name in (('config_file','CCACHE_CONFIGPATH'),('directory','CCACHE_DIR')):
            if ccache.get(key):env[name]=ccache[key]
    local_deps=checkout/'build/mindspore/_deps';reference=settings.get('dependency_reference')
    if settings.get('recipe_reference') and recipe(settings['recipe_reference'])!=recipe(checkout):
        raise ValueError('Dependency recipes differ from configured warm build; reconcile dependency inputs explicitly')
    if reference:
        reference=Path(reference).resolve()
        if recipe(reference)!=recipe(checkout):raise ValueError('Dependency recipes differ; no reuse from configured reference')
        marker=checkout/'.opdev/dependency-seed.json';identity={'recipe':recipe(checkout),'reference':str(reference)}
        previous=json.loads(marker.read_text()) if marker.is_file() else None
        if previous!=identity:
            if local_deps.exists() and any(local_deps.iterdir()):
                raise ValueError('Existing dependency cache lacks matching profile; use a fresh slot or explicitly reconcile cache')
            pristine=settings.get('dependency_pristine') or str(Path(config['state'])/'dependency-pristine')
            dependency_cache.seed(reference/'build/mindspore/_deps',local_deps,pristine)
            save(marker,identity)
    cmake=shutil.which('cmake',path=env['PATH'])
    if not cmake:raise ValueError('cmake unavailable in configured build environment')
    tools=checkout/'.opdev/tools';tools.mkdir(parents=True,exist_ok=True)
    options=[]
    import re
    for key,value in config.get('build_cache_options',{}).items():
        if not re.fullmatch('[A-Z][A-Z0-9_]*',key) or value not in ('ON','OFF'):raise ValueError('Invalid CMake BOOL policy')
        options.append('-D'+key+'='+value)
    wrapper='''#!/usr/bin/env bash
set -euo pipefail
if [[ "${*: -1}" != "$OPDEV_BUILD_CHECKOUT" ]]; then
  exec "$OPDEV_REAL_CMAKE" "$@"
fi
source_args=()
shopt -s nullglob
for source_dir in "$OPDEV_BUILD_DEPS_DIR"/*-src; do
  name=${source_dir##*/}; name=${name%-src}
  name=$(printf '%s' "$name" | tr '[:lower:]' '[:upper:]')
  source_args+=("-DFETCHCONTENT_SOURCE_DIR_${name}:PATH=$source_dir")
done
exec "$OPDEV_REAL_CMAKE" '''+' '.join(shlex.quote(v) for v in options)+''' "${source_args[@]}" "$@"
'''
    (tools/'cmake').write_text(wrapper);(tools/'cmake').chmod(0o700)
    env.update(OPDEV_REAL_CMAKE=cmake,OPDEV_BUILD_CHECKOUT=str(checkout),OPDEV_BUILD_DEPS_DIR=str(local_deps))
    env['PATH']=str(tools)+os.pathsep+env['PATH']
    pattern=settings.get('wheel_pattern','output/mindspore-*.whl')
    before={str(p):(p.stat().st_mtime_ns,p.stat().st_size,digest(p)) for p in checkout.glob(pattern) if p.is_file()}
    started=time.time_ns()
    command=['bash','build.sh',*settings['args'],'-j',str(settings.get('jobs',16))]
    subprocess.run(command,cwd=checkout,env=env,check=True)
    candidates=[p for p in checkout.glob(pattern)
                if p.is_file() and not p.is_symlink() and before.get(str(p))!=(p.stat().st_mtime_ns,p.stat().st_size,digest(p))]
    if len(candidates)!=1:raise ValueError('Expected exactly one fresh wheel; refine build.wheel_pattern')
    target=checkout/'.opdev/package/mindspore.whl';target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(candidates[0],target)
    now=time.time_ns();os.utime(target,ns=(now,now))
    save(checkout/'.opdev/package/build.json',{'official_command':command,'wheel':str(candidates[0]),'sha256':digest(target),
        'commit':git(checkout,'rev-parse','HEAD'),'machine_profile':config.get('machine_profile')})
    return target


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('checkout');parser.add_argument('--config')
    args=parser.parse_args()
    if args.config:config=compile_profile(args.config)
    elif os.environ.get('OPDEV_REQUEST'):
        config=json.loads(Path(os.environ['OPDEV_REQUEST']).read_text())['config']
    else:raise ValueError('Use --config or the scheduler request')
    print('Frozen build input wheel: '+str(build(config,args.checkout)))


if __name__=='__main__':main()
