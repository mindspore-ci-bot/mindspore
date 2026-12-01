"""Machine profile operations; activation is explicit, with no operator work launched."""
import json
import os
from pathlib import Path
import sqlite3
import time
import yaml

from opdev import machine
from opdev.ownership import event
from opdev.store import connect
from opdev.util import lock, save


def arguments(commands):
    p=commands.add_parser('machine-check');p.add_argument('config');p.add_argument('--runtime',action='store_true')
    p=commands.add_parser('machine-export');p.add_argument('--output',type=Path,required=True)
    p=commands.add_parser('machine-apply');p.add_argument('config');p.add_argument('--reason',required=True)


def apply(config, profile, reason):
    from opdev.config import load
    updated=load(profile)
    for key in ('state','repo','build_repo','worktrees','locks','skill'):
        if updated[key]!=config[key]:raise ValueError('Cannot relocate live '+key+'; initialize a new state on the destination machine')
    if updated['sources']!=config.get('sources',{}):raise ValueError('Source pins changed; upgrade sources explicitly or initialize a new state')
    old_chips={v['chip'] for v in config.get('devices',[])}
    if old_chips and old_chips!={updated['default_chip']}:raise ValueError('Changing chip requires a new state and device baseline')
    fd=lock(Path(config['state'])/'scheduler.lock')
    if fd is None:raise ValueError('Stop scheduler before applying machine settings')
    db=connect(config['state'])
    try:
        if db.execute("SELECT 1 FROM attempts WHERE state='running'").fetchone():raise ValueError('Wait for all workers before applying machine settings')
        previous_slots={r[0] for r in db.execute('SELECT lease_slot FROM task_owners WHERE lease_slot IS NOT NULL')}
        if not previous_slots<=set(updated['build_slots']):raise ValueError('Cannot remove occupied build slots')
        if db.execute('SELECT 1 FROM task_owners WHERE lane>=?',(updated['agent_slots'],)).fetchone():raise ValueError('Cannot renumber existing task owners')
        backup=Path(config['state'])/'upgrades'/('machine-'+str(time.time_ns()));backup.mkdir(parents=True)
        save(backup/'config.json',config)
        with sqlite3.connect(backup/'state.sqlite') as target:db.backup(target)
        updated['source_snapshots']=config.get('source_snapshots',{})
        updated['quarantined_devices']=config.get('quarantined_devices',[])
        machine.runtime_defaults(updated);updated['input_hashes']=machine.pin_inputs(updated)
        save(Path(config['state'])/'config.json',updated)
        with db:event(db,'_scheduler','machine_applied',{'profile':updated['machine_profile'],'reason':reason,'backup':str(backup),'tasks_resumed':False})
        return {'state':config['state'],'backup':str(backup),'agent':{k:v for k,v in updated['agent'].items() if k!='environment'},'tasks_resumed':False}
    finally:db.close();os.close(fd)


def export(config, output):
    output=Path(output).resolve()
    if output.exists():raise ValueError('Output already exists; choose a new path instead of overwriting machine settings')
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(yaml.safe_dump(machine.export_profile(config),allow_unicode=True,sort_keys=False))
    return {'path':str(output),'credentials_exported':False,'note':'Check build toolchain settings before switching from a legacy custom wrapper'}
