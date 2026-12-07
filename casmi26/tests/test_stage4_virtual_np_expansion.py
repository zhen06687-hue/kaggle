"""Real chemistry witnesses, source membership and masked-parent safeguards."""
import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from src.analog.transformations import transformation_specs
from src.chemistry.official_identity import canonicalize_smiles_to_ik14
from src.denovo import virtual_np_expansion as V
from src.retrieval.candidate_db import SOURCE_FLAGS


def mass(smiles):
    return rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(smiles))


class CatalogFixture:
    def __init__(self, rows):
        rows = sorted(rows, key=lambda row: (mass(row[0]), row[0]))
        self._smiles = [row[0] for row in rows]
        self.masses = np.array([mass(row[0]) for row in rows])
        self.source_flags = np.array([row[1] for row in rows], dtype=np.uint32)
        self.keys = np.array([canonicalize_smiles_to_ik14(row[0]) for row in rows], dtype='S14')
        self.np_likeness = np.zeros(len(rows), dtype=np.float16)
        self.manifest = {'source_flags': dict(SOURCE_FLAGS), 'rows': len(rows), 'fixture': self._smiles}
        self.accessed_rows = []

    def __len__(self):
        return len(self._smiles)

    def smiles(self, row):
        self.accessed_rows.append(row)
        return self._smiles[row]


def test_seed_sources_are_membership_bits_not_np_score_or_massspecgym_label():
    db = CatalogFixture([('CCO', SOURCE_FLAGS['massspecgym']), ('CCN', SOURCE_FLAGS['train']),
        ('CCOC', SOURCE_FLAGS['massspecgym'] | SOURCE_FLAGS['coconut']), ('CCCC', SOURCE_FLAGS['lotus']),
        ('CCCN', SOURCE_FLAGS['npatlas'])])
    db.np_likeness[:] = 5
    index = V.NaturalProductSeedIndex.from_catalog(db, chunk_rows=2)
    assert len(index.row_ids) == 3
    assert set(map(int, index.row_ids)) == set(np.flatnonzero(db.source_flags & 14))
    assert np.all(np.diff(index.masses) >= 0)
    assert index.audit()['array_bytes'] == 3 * 16
    assert index.audit()['virtual_coverage_claim'] is None
    assert not db.accessed_rows


def test_index_roundtrip_binds_actual_catalog_and_exact_seed_rows(tmp_path):
    db = CatalogFixture([('CCO', 2), ('CCCC', 64), ('CCOC', 4)])
    index = V.NaturalProductSeedIndex.from_catalog(db)
    manifest = index.save(tmp_path / 'seeds')
    restored = V.NaturalProductSeedIndex.load(tmp_path / 'seeds', db)
    assert np.array_equal(restored.row_ids, index.row_ids)
    assert set(manifest['files']) == {'row_ids.npy', 'masses.npy'}
    assert manifest['virtual_structures_persisted'] == 0
    assert not any('smiles' in p.name for p in (tmp_path / 'seeds').iterdir())
    with pytest.raises(ValueError, match='empty'):
        index.save(tmp_path / 'seeds')
    db.manifest['changed'] = True
    with pytest.raises(ValueError, match='different'):
        V.NaturalProductSeedIndex.load(tmp_path / 'seeds', db)


def test_index_checksum_and_source_bit_collisions_fail_closed(tmp_path):
    db = CatalogFixture([('CCO', 2)])
    V.NaturalProductSeedIndex.from_catalog(db).save(tmp_path / 'seeds')
    f = tmp_path / 'seeds/row_ids.npy'
    b = bytearray(f.read_bytes()); b[-1] ^= 1; f.write_bytes(b)
    with pytest.raises(ValueError, match='checksum'):
        V.NaturalProductSeedIndex.load(tmp_path / 'seeds', db)
    db.manifest['source_flags']['massspecgym'] = 2
    with pytest.raises(ValueError, match='distinct'):
        V.NaturalProductSeedIndex.from_catalog(db)


def test_empty_real_np_selection_is_reported_not_manufactured():
    db = CatalogFixture([('CCO', 64)])
    index = V.NaturalProductSeedIndex.from_catalog(db)
    result = V.VirtualNPExpander(index, db).expand(mass('CCOC'))
    assert result['candidates'] == []
    assert result['audit']['actual_seed_rows'] == 0


def test_masked_seed_aliases_are_not_read_or_reacted(monkeypatch):
    db = CatalogFixture([('CCO', 2), ('OCC', 4)])
    key = canonicalize_smiles_to_ik14('CCO')
    expander = V.VirtualNPExpander(V.NaturalProductSeedIndex.from_catalog(db), db, transforms=['o_methyl_add'])
    def forbidden(*a, **kw):
        raise AssertionError('A masked parent must never enter RDKit')
    monkeypatch.setattr(V, 'enumerate_analog_candidates', forbidden)
    result = expander.expand(mass('CCOC'), excluded_seed_keys=[key.encode()])
    assert not result['candidates'] and not db.accessed_rows
    assert result['audit']['excluded_seed_hits'] == 2


def test_other_parent_can_reconstruct_masked_truth_without_catalog_lookup():
    db = CatalogFixture([('CCO', 2), ('CCOC', 2)])
    truth = canonicalize_smiles_to_ik14('CCO')
    result = V.VirtualNPExpander(V.NaturalProductSeedIndex.from_catalog(db), db,
        transforms=['o_methyl_remove']).expand(mass('CCO'), excluded_seed_keys={truth}, denied_catalog_keys={truth})
    item = next(row for row in result['candidates'] if row['key'] == truth)
    assert item['parent_key'] != truth
    assert item['parent_key'] == canonicalize_smiles_to_ik14('CCOC')
    assert item['catalog_row_id'] is None and item['catalog_lookup_permitted'] is False
    assert item['transform_steps'] == ['o_methyl_remove']
    assert item['candidate_source'] == 'virtual_np'
    assert item['origin'] == 'virtual_np' and item['product_catalog_key_denied'] is True
    assert 'source_flags' not in item and item['parent_source_flags'] == 2


def test_final_product_mass_limit_is_ten_ppm_not_parent_window_twelve():
    # Use a loss so both product errors enter the independent 12-ppm parent
    # window. A positive mass addition can narrow the effective query window.
    db = CatalogFixture([('CCOC', 2)])
    expander = V.VirtualNPExpander(V.NaturalProductSeedIndex.from_catalog(db), db, transforms=['o_methyl_remove'])
    target = mass('CCO')
    assert expander.expand(target / (1 + 9.9e-6))['candidates']
    assert not expander.expand(target / (1 + 10.1e-6))['candidates']
    with pytest.raises(ValueError, match='12/10'):
        expander.expand(target, product_ppm=12)


def test_candidates_are_bounded_and_budget_is_explicitly_cooperative():
    db = CatalogFixture([('Oc1ccccc1CO', 2)])
    specs = {spec.id: spec for spec in transformation_specs()}
    expander = V.VirtualNPExpander(V.NaturalProductSeedIndex.from_catalog(db), db, transforms=['o_methyl_add'])
    target = mass(db._smiles[0]) + specs['o_methyl_add'].delta_mass
    result = expander.expand(target, max_candidates=1, max_seconds=60)
    assert len(result['candidates']) == 1 and result['audit']['candidate_cap_reached']
    ticks = iter([0., 10., 11.])
    result = expander.expand(target, clock=lambda: next(ticks), max_seconds=1)
    assert not result['candidates'] and result['audit']['deadline_reached']
    assert result['audit']['budget_type'] == 'cooperative_between_bounded_calls'


def test_rule_inventory_honestly_distinguishes_elementary_and_composed():
    assert len(V.resolve_transformations()) == 44
    assert len(V.resolve_transformations(include_composed=True)) == 68
    with pytest.raises(ValueError, match='Two-step'):
        V.resolve_transformations(['o_dimethyl'])


@pytest.mark.parametrize('spec', transformation_specs(), ids=lambda spec: spec.id)
def test_every_existing_rule_has_real_mass_correct_dynamic_product(spec):
    db = CatalogFixture([(spec.example_parent, 2)])
    expander = V.VirtualNPExpander(V.NaturalProductSeedIndex.from_catalog(db), db,
        transforms=[spec.id], include_composed=True)
    target = mass(spec.example_parent) + spec.delta_mass
    result = expander.expand(target, max_seconds=60)
    assert result['candidates'], spec.id
    for item in result['candidates']:
        assert abs(item['exact_neutral_mass'] - target) < 1e-6
        assert item['key'] == canonicalize_smiles_to_ik14(item['smiles'])
        assert item['reaction_step_count'] == (2 if spec.steps else 1)
        assert item['catalog_row_id'] is None
        assert item['catalog_lookup_permitted'] is False
