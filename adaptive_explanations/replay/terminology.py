"""Lossless terminology migration for earlier structured trace fields.

Never rewrite utterances, external evidence, raw language, reasons or provenance.
The original archive remains unchanged. Replay compares the migrated formal
record with newly generated states, and separately checks source fingerprints.
"""
from copy import deepcopy

KINDS = {'correct': 'positive', 'incorrect': 'negative'}
DEPENDENCIES = {'CU': 'PU', 'IU': 'NU', 'CEI': 'PEN', 'IEC': 'NEP'}
PROFILES = {'cei': 'pen', 'iec': 'nep', 'cei_iec': 'pen_nep'}
SCRIPT_PROFILES = {'correct': 'positive', 'incorrect': 'negative',
                   'first_wrong': 'first_negative', 'wrong_then_correct': 'negative_then_positive',
                   'persistent_wrong': 'persistent_negative'}


def migrate_trace(record, *, reverse=False):
    """Translate a schema-2 (or pre-schema) formal trace to schema 3.

    Reverse is used solely for comparison against archived regression digests.
    Typed field mappings are bijective, including sorted argument/edge lists.
    Reject mixed terminology in mapped fields rather than silently accepting it.
    """
    r = deepcopy(record)
    def mapping(table):
        return {v:k for k,v in table.items()} if reverse else table
    kinds, deps, profiles, scripts = map(mapping, (KINDS, DEPENDENCIES, PROFILES, SCRIPT_PROFILES))
    def rename(x, table):
        if x in table.values():
            raise ValueError('Mixed trace terminology')
        return table.get(x,x)
    def arg(x):
        if x.startswith('obs:'):
            prefix, kind, tail = x.split(':',2)
            return ':'.join((prefix,rename(kind,kinds),tail))
        return x
    def ordered(seq, key=None):
        if seq != sorted(seq,key=key):
            raise ValueError('Unsorted archived formal field')
    def edge_list(edges):
        ordered(edges)
        return sorted([[arg(a),arg(b)] for a,b in edges])
    def arg_map(d):
        return {arg(k):v for k,v in d.items()}
    def obs_list(items, *, sorted_items=True):
        key = lambda o: (o['kind'],o['topic'],o.get('time',0))
        if sorted_items: ordered(items,key)
        for o in items:
            o['kind'] = rename(o['kind'],kinds)
            if 'argument' in o: o['argument']=arg(o['argument'])
        return sorted(items,key=key) if sorted_items else items
    def graph(s, name):
        ordered(s[name])
        s[name]=sorted(arg(x) for x in s[name])
        for rel in ('attacks','supports'): s[rel]=edge_list(s[rel])
        for col in ('base','strengths'):
            if col in s: s[col]=arg_map(s[col])
    graph(r['global'],'arguments')
    r['global']['obs']=obs_list(r['global']['obs'])
    graph(r['initial'],'active')
    for s in r['turns']:
        graph(s,'active')
        s['observations']=obs_list(s['observations'])
    if 'observation_model' in r: r['observation_model']=rename(r['observation_model'],profiles)
    if 'dependency_validation' in r:
        v=r['dependency_validation']
        v['profile']=rename(v['profile'],profiles)
        v['required_dependencies']=[rename(d,deps) for d in v['required_dependencies']]
        for col in ('missing_profile_dependencies','missing_normative_counts','unexpected_temporal_counts'):
            v[col]={rename(d,deps):edge_list(val) if col=='missing_profile_dependencies' else val
                    for d,val in v[col].items()}
    for item in r.get('grounding_records',[]):
        if 'input' in item and 'rubric_allowed_observations' in item['input']:
            item['input']['rubric_allowed_observations']=obs_list(item['input']['rubric_allowed_observations'])
        if 'output' in item and 'observations' in item['output']:
            item['output']['observations']=obs_list(item['output']['observations'],sorted_items=False)
    if 'scripted_profile' in r: r['scripted_profile']=rename(r['scripted_profile'],scripts)
    for a in r.get('assessment_history',[]):
        if 'grade' in a: a['grade']=rename(a['grade'],kinds)
    # Feedback is historical display text, not a formal input. Only its
    # structured relation metadata is translated; the original text is retained.
    for f in r.get('interface_feedback',[]):
        for effect in f.get('temporal_effects',[]):
            effect['dependency']=rename(effect['dependency'],deps)
            effect['old_kind']=rename(effect['old_kind'],kinds)
            effect['old_argument']=arg(effect['old_argument'])
    if 'trace_schema_version' in r:
        expected=3 if reverse else 2
        if type(r['trace_schema_version']) is not int or r['trace_schema_version']!=expected:
            raise ValueError('Unexpected terminology schema version')
        r['trace_schema_version']=2 if reverse else 3
    return r
