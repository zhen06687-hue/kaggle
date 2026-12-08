#!/usr/bin/env python3
"""Expand small explicit producer/source descriptors for an EXISTING dev roster.

No remote access, model loading, training or publication. This prepares an
accountable review; only the independent gate can emit a compliance receipt.
Unknown scientific origins block. This does not invent producer input hashes.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import re


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def escape(part):
    return str(part).replace('~', '~0').replace('/', '~1')


def matches(document, expression):
    """Expand explicit RFC6901 pointer patterns; '*' selects one dict/list level."""
    require(expression == '' or expression.startswith('/'), 'Explicit output/input JSON pointer required')
    states = [('', document)]
    for encoded in expression.split('/')[1:] if expression else []:
        key = encoded.replace('~1', '/').replace('~0', '~')
        following = []
        for prefix, value in states:
            if key == '*':
                values = enumerate(value) if isinstance(value, list) else value.items() if isinstance(value, dict) else []
                following.extend((prefix + '/' + escape(k), v) for k, v in values)
            else:
                v = value[int(key)] if isinstance(value, list) else value[key]
                following.append((prefix + '/' + encoded, v))
        states = following
    return states


def absolute_artifacts(value, base):
    """Keep evidence references valid when review JSON lives in a new directory."""
    if isinstance(value, list):
        return [absolute_artifacts(item, base) for item in value]
    if not isinstance(value, dict):
        return value
    result = {key: absolute_artifacts(item, base) for key, item in value.items()}
    if {'path', 'sha256'} <= set(result) and 'role' not in result:
        path = Path(result['path'])
        result['path'] = str(path if path.is_absolute() else (base / path).resolve())
    return result


class ReviewBuilder:
    def __init__(self, gate, context, base, rows):
        self.gate, self.context, self.base, self.rows = gate, context, Path(base), rows
        self.registry = dict(context.get('source_registry', {}))
        self.candidates = {}
        self.nodes = {}
        self.active = set()
        self.unknown = []
        self.documents = {}

    def artifact(self, spec):
        path = self.gate.artifact(spec, self.base)
        key = spec['sha256']
        if key not in self.documents:
            self.documents[key] = read(path)
        return self.documents[key]

    def add(self, digest, spec, priority):
        require(self.gate.SHA.fullmatch(digest or '') is not None, 'A source/producer descriptor selected a non-SHA value')
        self.candidates.setdefault(digest, []).append((priority, spec))

    def sources(self):
        self.gate.validate_registry(self.registry, self.base)
        for source_id, entry in self.registry.items():
            self.add(entry['sha256'], {'kind': 'reviewed_primary', 'source_id': source_id}, 20)

    def inventories(self):
        """Inputs are actual pinned inventories, never a guessed working tree."""
        for descriptor in self.context.get('inventories', []):
            document = self.artifact(descriptor['artifact'])
            members = matches(document, descriptor['member_sha_pattern'])
            require(bool(members), 'Authored inventory member pattern matched no actual files')
            for sha_pointer, digest in members:
                suffix = '/' + descriptor.get('sha_field', 'sha256')
                direct_mapping = descriptor.get('mapping_values_are_digests') is True
                require(direct_mapping or sha_pointer.endswith(suffix), 'Inventory SHA pattern must end in its explicit digest field')
                prefix = sha_pointer if direct_mapping else sha_pointer[:-len(suffix)]
                if descriptor.get('path_from_mapping_key'):
                    path = prefix.rsplit('/', 1)[-1].replace('~1', '/').replace('~0', '~')
                    # Normalize into an evidence inventory once. The selected
                    # source inventory remains an explicit parent of this join.
                    record = {'member_path': path, 'sha256': digest,
                              'original_inventory_sha256': descriptor['artifact']['sha256'],
                              'original_member_sha_pointer': sha_pointer}
                    node = {'kind': 'authored_inventory_member', 'author': descriptor['author'],
                            '_normalized_record': record, '_inventory_descriptor': descriptor}
                else:
                    path_pointer = prefix + '/' + descriptor.get('path_field', 'path')
                    path = self.gate.pointer(document, path_pointer)
                    node = {'kind': 'authored_inventory_member', 'author': descriptor['author'],
                            'inventory': descriptor['artifact'], 'member_sha_pointer': sha_pointer,
                            'member_path': path, 'member_path_pointer': path_pointer}
                if descriptor.get('member_path_regex') and re.fullmatch(descriptor['member_path_regex'], path) is None:
                    continue
                if descriptor['author'] == 'coleygroup_pinned_author':
                    node.update(author_commit=self.gate.AUTHOR_COMMIT,
                                archive_sha_pointer=descriptor['archive_sha_pointer'])
                self.add(digest, node, 30 if descriptor['author'] == 'project_authored' else 10)

    def packages(self):
        for descriptor in self.context.get('packages', []):
            document = self.artifact(descriptor['receipt'])
            digest = self.gate.pointer(document, descriptor['output_sha_pointer'])
            self.add(digest, {'kind': 'package_release', **descriptor}, 5)

    def official_weights(self):
        for descriptor in self.context.get('official_forward_weights', []):
            document = self.artifact(descriptor['receipt'])
            digest = self.gate.pointer(document, descriptor['output_sha_pointer'])
            require(digest in self.gate.WEIGHTS, 'Official weight descriptor is outside the exact allowlist')
            self.add(digest, {'kind': 'official_forward_weight', 'author_commit': self.gate.AUTHOR_COMMIT,
                'model_component': self.gate.WEIGHTS[digest], **descriptor}, 0)

    def historical_models(self):
        descriptor = self.context.get('historical_own_training')
        if descriptor is None:
            return
        require(descriptor['review']['sha256'] == self.gate.HISTORICAL_TEN_REVIEW,
                'Historical model review is outside the ten exact original own checkpoints')
        document = self.artifact(descriptor['review'])
        reproduction = self.artifact(descriptor['reproduction_inventory'])
        code_digests = [member['sha256'] for member in reproduction['members']]
        for name, record in document['checkpoints'].items():
            digest = record['checkpoint_sha256']
            require(self.gate.HISTORICAL_TEN.get(digest) == name, 'Unknown historical own weight')
            wrapper_spec = descriptor['wrapper_reports'][name]
            wrapper = self.artifact(wrapper_spec)
            parents = [{'_digest': record['raw_train_sha256'], 'category': 'data',
                        'input_sha_pointer': '/training/training_provenance/raw_train_sha256'}]
            if record['kind'] == 'formula':
                parent_pointer = '/training/training_provenance/spectrum_initialization/checkpoint_sha256'
                require(self.gate.pointer(wrapper, parent_pointer) == record['spectrum_initialization_checkpoint_sha256'],
                        'Historical formula initialization differs from its actual wrapper')
                parents.append({'_digest': record['spectrum_initialization_checkpoint_sha256'], 'category': 'model',
                                'input_sha_pointer': parent_pointer})
            self.add(digest, {'kind': 'historical_own_stage3_training', 'historical_review': descriptor['review'],
                'receipt': wrapper_spec, 'archive_evidence': descriptor['archive_evidence'],
                'reproduction_inventory': descriptor['reproduction_inventory'],
                'code_evidence_scope': self.gate.HISTORICAL_CODE_SCOPE,
                'original_per_checkpoint_execution_code_digest_available': False,
                '_parents': parents, '_reproduction_code_sha256': code_digests}, 0)

    def historical_properties(self):
        for descriptor in self.context.get('historical_catalogue_properties', []):
            require(descriptor['receipt']['sha256'] == self.gate.HISTORICAL_PROPERTIES,
                    'Unknown historical property overlay')
            node = {key: value for key, value in descriptor.items() if key != 'preserved_reproduction_code_sha256'}
            node.update(kind='historical_catalogue_physical_properties', original_execution_code_sha_recorded=False,
                _parents=[{'_digest':self.gate.LEGACY_CATALOGUE,'category':'data','input_sha_pointer':'/base_catalog_manifest_sha256'}],
                _reproduction_code_sha256=descriptor['preserved_reproduction_code_sha256'])
            self.add(self.gate.HISTORICAL_PROPERTIES,node,20)

    def producers(self):
        for descriptor in self.context.get('producers', []):
            document = self.artifact(descriptor['receipt'])
            kind = descriptor.get('kind', 'self_produced')
            require(kind in self.gate.PRODUCED_KINDS, 'Unknown producer kind')
            parents = []
            for input_ in descriptor.get('inputs', []):
                input_document = document
                if input_.get('input_receipt_sha256') is not None:
                    links = [link for link in descriptor.get('receipt_links', [])
                             if link['artifact']['sha256'] == input_['input_receipt_sha256']]
                    require(len(links) == 1, 'Input selects no unique original linked producer receipt')
                    input_document = self.artifact(links[0]['artifact'])
                selected = matches(input_document, input_['sha_pattern'])
                require(selected or input_.get('optional') is True, 'Required producer input pattern matched no actual SHA fields')
                for pointer, digest in selected:
                    require(self.gate.SHA.fullmatch(digest or '') is not None, 'Producer input field is not an actual SHA')
                    item = {'_digest': digest, 'category': input_['category'], 'input_sha_pointer': pointer}
                    if input_.get('input_receipt_sha256') is not None:
                        item['input_receipt_sha256'] = input_['input_receipt_sha256']
                    parents.append(item)
            require(bool(parents), 'Producer descriptor has no actual source/code input bindings')
            common = {'kind': kind, 'receipt': descriptor['receipt'], '_parents': parents,
                      'receipt_links': descriptor.get('receipt_links', [])}
            if descriptor.get('source_evidence_scope'):
                common['source_evidence_scope'] = descriptor['source_evidence_scope']
            if kind == 'legacy_catalogue_derivation':
                require(descriptor['receipt']['sha256'] == self.gate.LEGACY_CATALOGUE,
                        'Legacy kind is restricted to the original approved catalogue')
                common.update(original_execution_code_sha_recorded=False,
                              legacy_scope=descriptor.get('legacy_scope', 'catalogue_files'),
                              _reproduction_code_sha256=descriptor['preserved_reproduction_code_sha256'])
            outputs = []
            for pattern in descriptor.get('output_sha_patterns', []):
                outputs.extend(matches(document, pattern))
            if descriptor.get('output_is_receipt_bytes') is True:
                require(kind in {'legacy_catalogue_derivation', 'producer_metadata'}, 'Direct-byte adapter requires an actual JSON producer-metadata type')
                self.add(descriptor['receipt']['sha256'], {**common, 'output_is_receipt_bytes': True},
                         descriptor.get('priority', 25 if kind == 'producer_metadata' else 40))
            require(outputs or descriptor.get('output_is_receipt_bytes') is True,
                    'Producer output patterns matched no actual files')
            for pointer, digest in outputs:
                self.add(digest, {**common, 'output_sha_pointer': pointer}, descriptor.get('priority', 40))

    def resolve(self, digest):
        if digest in self.nodes:
            return self.nodes[digest]['id']
        require(digest not in self.active, 'Actual producer/source graph contains a cycle')
        options = sorted(self.candidates.get(digest, []), key=lambda pair: pair[0])
        require(bool(options), 'Unresolved source/producer SHA: ' + digest)
        # Explicit descriptor priority determines duplicate receipts. Different
        # same-priority claims are rejected rather than guessing their origin.
        best = [spec for priority, spec in options if priority == options[0][0]]
        fingerprints = {self.gate.canonical_hash(spec) for spec in best}
        if len(fingerprints) != 1:
            producer_aliases = all(n['kind'] in self.gate.PRODUCED_KINDS for n in best)
            producer_bases = {self.gate.canonical_hash({k:v for k,v in n.items() if k != 'output_sha_pointer'}) for n in best}
            if producer_aliases and len(producer_bases) == 1:
                aliases = sorted({n['output_sha_pointer'] for n in best})
                best = [{**min(best,key=lambda n:n['output_sha_pointer']), 'byte_identical_same_producer_output_aliases': aliases}]
            else:
                require(all(n['kind'] == 'authored_inventory_member' for n in best)
                        and len({n['author'] for n in best}) == 1,
                        'Ambiguous same-priority source provenance: ' + digest)
            # For example, multiple empty __init__.py files from one reviewed
            # author have genuinely identical bytes. Pick a recorded member,
            # preserving the actual aliases rather than claiming a SHA collision.
                aliases = sorted({n['member_path'] for n in best})
                best = [min(best, key=lambda n: n['member_path'])]
                best[0] = {**best[0], 'byte_identical_reviewed_member_aliases': aliases}
        node = dict(best[0])
        node.update(id='sha256:' + digest, sha256=digest)
        self.active.add(digest)
        if '_parents' in node:
            grouped = {}
            for parent in node.pop('_parents'):
                d = parent['_digest']
                selected = {k: value for k, value in parent.items() if k != '_digest'}
                selected['id'] = self.resolve(d)
                prior = grouped.get(d)
                require(prior is None or prior['category'] == selected['category'], 'A producer input cannot be both data and code')
                if prior is None:
                    grouped[d] = selected
            node['parents'] = list(grouped.values())
        if '_reproduction_code_sha256' in node:
            node['preserved_reproduction_code'] = [self.resolve(d) for d in node.pop('_reproduction_code_sha256')]
        self.active.remove(digest)
        self.nodes[digest] = node
        return node['id']

    def normalize_inventories(self, output):
        """Materialize truthful current evidence joins; no historical run claim."""
        groups = {}
        for options in self.candidates.values():
            for _, node in options:
                if '_normalized_record' in node:
                    descriptor = node['_inventory_descriptor']
                    key = descriptor['artifact']['sha256'] + ':' + descriptor['author']
                    group = groups.setdefault(key, {'descriptor': descriptor, 'records': {}})
                    record = node['_normalized_record']
                    group['records'][(record['member_path'], record['sha256'])] = record
        normalized = {}
        for key, group in groups.items():
            descriptor = group['descriptor']
            ordered = sorted(group['records'])
            doc = {'status': 'ACTUAL_PINNED_INVENTORY_MEMBERS_REEXPRESSED',
                   'historical_execution_claimed': False, 'original_inventory': descriptor['artifact'],
                   'members': [group['records'][pair] for pair in ordered]}
            if descriptor['author'] == 'coleygroup_pinned_author':
                doc['author_archive_sha256'] = self.gate.pointer(self.artifact(descriptor['artifact']), descriptor['archive_sha_pointer'])
            target = output / ('inventory-' + descriptor['artifact']['sha256'] + '.json')
            immutable(target, doc)
            normalized[key] = ({'path': str(target), 'sha256': sha(target)}, {pair: i for i, pair in enumerate(ordered)})
        for digest, options in list(self.candidates.items()):
            rewritten = []
            for priority, candidate in options:
                node = dict(candidate)
                if '_normalized_record' in node:
                    record = node.pop('_normalized_record')
                    descriptor = node.pop('_inventory_descriptor')
                    key = descriptor['artifact']['sha256'] + ':' + descriptor['author']
                    actual, indexes = normalized[key]
                    index = indexes[(record['member_path'], record['sha256'])]
                    node.update(inventory=actual, member_sha_pointer=f'/members/{index}/sha256',
                                member_path=record['member_path'], member_path_pointer=f'/members/{index}/member_path')
                    if descriptor['author'] == 'coleygroup_pinned_author':
                        node['archive_sha_pointer'] = '/author_archive_sha256'
                rewritten.append((priority, node))
            self.candidates[digest] = rewritten


def immutable(path, document):
    with Path(path).open('x') as stream:
        os.fchmod(stream.fileno(), 0o600)
        json.dump(document, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def prepare(args):
    gate_path = Path(args.gate_script)
    require(sha(gate_path) == args.gate_script_sha256, 'Independent gate source SHA differs')
    spec = importlib.util.spec_from_file_location('actual_stage5_gate_for_review', gate_path)
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    context_path = gate.actual_file(args.context, args.context_sha256)
    context = absolute_artifacts(read(context_path), context_path.parent)
    require(context.get('format') == 'stage5-actual-asset-review-context-v1'
            and context.get('reviewer') and context.get('reviewed_at_utc'), 'Actual dated origin review context required')
    root = Path(args.bundle).resolve()
    manifest_path = gate.actual_file(root / 'stage5_bundle_manifest.json', args.manifest_sha256)
    manifest = read(manifest_path)
    require(manifest.get('format') == gate.FORMAT and manifest.get('release_stage') == 'development_rehearsal',
            'Actual existing dev bundle is required before preparing its review')
    rows = {}
    for row in [*manifest['files'], *context.get('supplemental_assets', [])]:
        item = {key: row[key] for key in ('path', 'role', 'size_bytes', 'sha256')}
        name = gate.relative(item['path'])
        require(name not in rows, 'Actual roster contains duplicate paths')
        source = Path(row['source_path']) if 'source_path' in row else root / name
        require(source.is_file() and not source.is_symlink() and source.stat().st_size == item['size_bytes'],
                'Actual roster asset absent or size differs')
        rows[name] = item
    require(rows, 'Actual bundle has no assets')
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    builder = ReviewBuilder(gate, context, context_path.parent, rows)
    builder.sources()
    builder.inventories()
    builder.packages()
    builder.official_weights()
    builder.historical_models()
    builder.historical_properties()
    builder.producers()
    builder.normalize_inventories(out)
    asset_reviews = []
    unresolved = []
    for name, row in sorted(rows.items()):
        try:
            identifier = builder.resolve(row['sha256'])
        except (ValueError, KeyError) as exc:
            unresolved.append({'path': name, 'role': row['role'], 'sha256': row['sha256'], 'reason': str(exc)})
            builder.active.clear()
            continue
        asset_reviews.append({**row, 'node': identifier})
    if unresolved:
        failure = {'status': 'BLOCKED_UNRESOLVED_ACTUAL_ASSET_LINEAGE', 'subject_dev_manifest_sha256': args.manifest_sha256,
                   'context_sha256': args.context_sha256, 'actual_assets': len(rows), 'resolved_assets': len(asset_reviews),
                   'unresolved_assets': unresolved, 'compliance_success_claimed': False}
        immutable(out / 'blocked.json', failure)
        return failure, 78
    review = {'format': gate.REVIEW_FORMAT, 'reviewer': context['reviewer'], 'reviewed_at_utc': context['reviewed_at_utc'],
        'source_registry': builder.registry, 'nodes': sorted(builder.nodes.values(), key=lambda n: n['id']),
        'assets': asset_reviews, 'supplemental_assets': context.get('supplemental_assets', []),
        'author_source_root': context['author_source_root'], 'audit_document': context['audit_document'],
        'massbank': context['massbank'], 'scientific_disclosures': context['scientific_disclosures']}
    # This validates evidence/origins/roles, not placeholder booleans. The final
    # independent audit still hashes all large actual asset bytes itself.
    gate.validate_lineage(review, rows, {name: root / name for name in rows}, out)
    target = out / 'asset_review_actual.json'
    immutable(target, review)
    result = {'status': 'ACTUAL_ASSET_REVIEW_PREPARED_REQUIRES_INDEPENDENT_GATE',
        'subject_dev_manifest_sha256': args.manifest_sha256, 'context_sha256': args.context_sha256,
        'review': {'path': str(target), 'sha256': sha(target)}, 'actual_assets': len(rows),
        'provenance_nodes': len(builder.nodes), 'bulk_actual_bytes_full_hash_by_preparer': False,
        'compliance_success_claimed': False, 'preparer_sha256': sha(__file__)}
    immutable(out / 'preparation_receipt.json', result)
    return result, 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('bundle', 'context', 'gate-script', 'output'):
        parser.add_argument('--' + flag, type=Path, required=True)
    for flag in ('manifest-sha256', 'context-sha256', 'gate-script-sha256'):
        parser.add_argument('--' + flag, required=True)
    args = parser.parse_args()
    try:
        result, code = prepare(args)
    except (ValueError, KeyError, OSError, TypeError, json.JSONDecodeError) as exc:
        result, code = {'status': 'BLOCKED_ACTUAL_REVIEW_PREPARATION', 'reason': str(exc), 'compliance_success_claimed': False}, 78
    print(json.dumps(result, sort_keys=True))
    return code


if __name__ == '__main__':
    raise SystemExit(main())
