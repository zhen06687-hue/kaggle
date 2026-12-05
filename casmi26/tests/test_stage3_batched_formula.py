"""Small actual FP32 model tests for ragged batched formula inference."""
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
import torch

from src.models.formula_net import FormulaCandidate, FormulaNet, exact_formula_mass, formula_counts, rdbe
from src.models.jestr_mist_retriever import HierarchicalSpectrumEncoder
from src.pipeline import stage3_batched_formula as batched
from src.pipeline import stage3_formula as original


@pytest.fixture(autouse=True, scope='module')
def bounded_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def observations(index, *, empty=False):
    spectra = 1 if index == 0 else 1 + index % 4
    rows = []
    for spectrum in range(spectra):
        peaks = 2 if index == 0 else 3 + (index * 7 + spectrum * 11) % 29
        if index == 31:
            peaks = (2, 17, 61, 91)[spectrum]
        rows.append({'spectrum_id': str(index), 'precursor_mz': 300. + index,
                     'ms2_mzs': [] if empty else np.linspace(10., 150., peaks).tolist(),
                     'ms2_normalized_intensities': [] if empty else np.linspace(1., .1, peaks).tolist(),
                     'adduct': '[M+H]+', 'ionization_mode': 'positive',
                     'collision_energy_ev': [10., 30.], 'instrument_type': 'timsTOF'})
    return rows


def config():
    return original.FormulaTrainingConfig(d_model=32, spectrum_layers=2, aggregation_layers=1,
        embedding_dim=16, heads=4, top_peaks=96, fragment_explanation=False,
        max_isotope_offset=0, max_counts={'C': 8, 'H': 20, 'O': 8}, max_states=200000)


class RecordingFormulaNet(FormulaNet):
    def forward(self, *args, **kwargs):
        logits = super().forward(*args, **kwargs)
        self.recorded_logits.append(logits.detach().cpu().clone())
        return logits


def predictor(*, tie=False):
    torch.manual_seed(812)
    cfg = config()
    encoder = HierarchicalSpectrumEncoder(d_model=32, num_layers=2, aggregation_layers=1,
        embedding_dim=16, heads=4, dropout=0.)
    model = RecordingFormulaNet(spectrum_encoder=encoder, embedding_dim=16, hidden_dim=32)
    model.recorded_logits = []
    model.recorded_spectra = []
    def record(_module, _inputs, result):
        model.recorded_spectra.append({name: value.detach().cpu().clone() for name, value in result.items()})
    encoder.register_forward_hook(record)
    if tie:
        with torch.no_grad():
            for parameter in model.ranker.parameters():
                parameter.zero_()
    result = original.FormulaPredictor(model, cfg, device='cpu', provenance={'checkpoint_sha256': 'f'*64})
    return result


@pytest.fixture
def fake_generation(monkeypatch):
    calls = []
    def generate(rows, cfg):
        assert not any('truth_formula' in row or 'normalized_smiles' in row for row in rows)
        index = int(rows[0]['spectrum_id']) if rows else -1
        calls.append(index)
        if index == -1:
            return original.FormulaUniverse('mass_failure', [], np.empty((0,16),dtype=np.float32), {'reason':'empty'})
        if index == 99:
            return original.FormulaUniverse('enumeration_budget_exceeded', [], np.empty((0,16),dtype=np.float32), {'error':'incomplete'})
        count = 1 + index % 11
        candidates = []
        for carbon in range(1,count+1):
            formula = 'C'+str(carbon)+'H'+str(2*carbon+2)
            counts = formula_counts(formula)
            candidates.append(FormulaCandidate(formula,counts,exact_formula_mass(counts),rdbe(counts)))
        features = np.random.default_rng(index).normal(size=(count,16)).astype(np.float32)
        return original.FormulaUniverse('ok',candidates,features,{'synthetic_feature_fixture':index})
    monkeypatch.setattr(batched,'generate_formula_universe',generate)
    monkeypatch.setattr(original,'generate_formula_universe',generate)
    return calls


def rank(result):
    return sorted(result['probabilities'],key=lambda formula:(-result['probabilities'][formula],formula))


def test_batch_one_vs_32_ragged_spectra_peaks_candidates_fp32_invariant(fake_generation):
    groups = [observations(index) for index in range(32)]
    model = predictor()
    prepared = batched.prepare_formula_many(model.config,groups)
    assert len(fake_generation) == 32
    first = batched.predict_formula_many(model,groups,batch_size=1,prepared=prepared)
    scalar_logits = model.model.recorded_logits[:]
    scalar_spectra = model.model.recorded_spectra[:]
    model.model.recorded_logits.clear(); model.model.recorded_spectra.clear()
    before_provenance = deepcopy(model.provenance)
    together = batched.predict_formula_many(model,groups,batch_size=32,prepared=prepared)
    assert len(fake_generation) == 32  # Reusing a universe never regenerates chemistry.
    assert model.provenance == before_provenance
    assert len(model.model.recorded_logits) == len(model.model.recorded_spectra) == 1
    for name in ('embedding','fingerprint_logits'):
        expected = torch.cat([row[name] for row in scalar_spectra])
        actual = model.model.recorded_spectra[0][name]
        assert (actual-expected).abs().max().item() < 1e-5
    for index,(single,batch) in enumerate(zip(first,together)):
        count=single['candidate_count']
        assert (scalar_logits[index][0]-model.model.recorded_logits[0][index,:count]).abs().max().item() < 1e-5
        assert list(single['probabilities']) == list(batch['probabilities'])
        assert batch['status']=='ok' and batch['candidate_count']==count
        assert max(abs(single['probabilities'][key]-batch['probabilities'][key])
                   for key in single['probabilities']) < 1e-5
        assert rank(single)==rank(batch)
        assert sum(batch['probabilities'].values()) == pytest.approx(1.,abs=2e-7)
    assert prepared.report()['status_counts']=={'ok':32}


def test_agrees_with_existing_single_predictor_and_preserves_exact_ties(fake_generation):
    model=predictor(tie=True)
    groups=[observations(index) for index in (7,0,20,3)]
    single=[model.predict(group) for group in groups]
    result=batched.predict_formula_many(model,groups,batch_size=4)
    assert result==single
    for row in result:
        assert rank(row)==sorted(row['probabilities'])
        assert len(set(row['probabilities'].values()))==1


def test_generation_and_spectrum_failures_do_not_poison_healthy_batch(fake_generation):
    model=predictor()
    groups=[observations(3),[],observations(99),observations(4,empty=True),observations(7)]
    single=[model.predict(group) for group in groups]
    result=batched.predict_formula_many(model,groups,batch_size=8)
    assert [row['status'] for row in result]==['ok','mass_failure','enumeration_budget_exceeded','spectrum_feature_failure','ok']
    for expected,actual in zip(single,result):
        assert expected['status']==actual['status']
        assert expected['candidate_count']==actual['candidate_count']
        assert expected['diagnostics']==actual['diagnostics']
        assert list(expected['probabilities'])==list(actual['probabilities'])
        for formula,value in expected['probabilities'].items():
            assert actual['probabilities'][formula]==pytest.approx(value,abs=1e-5)


def test_prepared_binding_ignores_truth_and_learning_settings_but_rejects_changed_observations(fake_generation):
    model=predictor()
    groups=[observations(2),observations(3)]
    prepared=batched.prepare_formula_many(model.config,groups)
    altered=deepcopy(groups)
    for group in altered:
        for row in group:
            row.update(truth_formula='C999',normalized_smiles='secret',exact_neutral_mass=-999.)
    batched.predict_formula_many(model,altered,prepared=prepared)
    model.config=replace(model.config,steps=model.config.steps+1,learning_rate=3e-4)
    batched.predict_formula_many(model,altered,prepared=prepared)
    altered[0][0]['ms2_mzs'][0] += 1.
    with pytest.raises(ValueError,match='observations or generation'):
        batched.predict_formula_many(model,altered,prepared=prepared)
    model.config=replace(model.config,ppm=12.)
    with pytest.raises(ValueError,match='observations or generation'):
        batched.predict_formula_many(model,groups,prepared=prepared)
    assert len(fake_generation)==2


def test_results_cannot_mutate_prepared_diagnostics(fake_generation):
    model=predictor();groups=[observations(1)]
    prepared=batched.prepare_formula_many(model.config,groups)
    result=batched.predict_formula_many(model,groups,prepared=prepared)
    result[0]['diagnostics']['changed']=True
    assert 'changed' not in prepared.universes[0].diagnostics


@pytest.mark.parametrize('name,value',[('batch_size',0),('batch_size',True),('workers',0),('workers',65)])
def test_invalid_runtime_options_rejected(fake_generation,name,value):
    with pytest.raises(ValueError,match='positive integer'):
        batched.predict_formula_many(predictor(),[observations(1)],**{name:value})


def test_empty_groups_and_fp32_eval_preconditions(fake_generation):
    model=predictor()
    assert batched.predict_formula_many(model,[])==[]
    model.model.train()
    with pytest.raises(ValueError,match='eval mode'):
        batched.predict_formula_many(model,[observations(1)])
    model.model.eval().half()
    with pytest.raises(ValueError,match='FP32'):
        batched.predict_formula_many(model,[observations(1)])


def test_real_mechanical_generation_is_identical_to_existing_single_inference():
    from src.chemistry.adducts import neutral_mass_to_precursor_mz
    model=predictor()
    groups=[]
    for index,formula in enumerate(('C2H6O','C6H12O6')):
        mass=exact_formula_mass(formula_counts(formula))
        groups.append([{'precursor_mz':neutral_mass_to_precursor_mz(mass,'[M+H]+'),
            'adduct':'[M+H]+','ionization_mode':'positive','ms2_mzs':[10.,20.],
            'ms2_normalized_intensities':[1.,.5],'collision_energy_ev':[20.]}])
    expected=[model.predict(group) for group in groups]
    prepared=batched.prepare_formula_many(model.config,groups)
    actual=batched.predict_formula_many(model,groups,batch_size=2,prepared=prepared)
    for single,batch in zip(expected,actual):
        assert batch['status']==single['status']=='ok'
        assert batch['diagnostics']==single['diagnostics']
        assert list(batch['probabilities'])==list(single['probabilities'])
        assert rank(batch)==rank(single)
        for formula,value in single['probabilities'].items():
            assert batch['probabilities'][formula]==pytest.approx(value,abs=1e-5)


def test_spawned_cpu_preparation_keeps_alignment_and_exact_universes():
    from src.chemistry.adducts import neutral_mass_to_precursor_mz
    cfg=config()
    groups=[]
    for formula in ('C6H12O6','C2H6O'):
        mass=exact_formula_mass(formula_counts(formula))
        groups.append([{'precursor_mz':neutral_mass_to_precursor_mz(mass,'[M+H]+'),
            'adduct':'[M+H]+','ionization_mode':'positive','ms2_mzs':[10.,20.],
            'ms2_normalized_intensities':[1.,.5]}])
    serial=batched.prepare_formula_many(cfg,groups,workers=1)
    parallel=batched.prepare_formula_many(cfg,groups,workers=2)
    assert parallel.generation_key==serial.generation_key
    assert parallel.observed_keys==serial.observed_keys
    for expected,actual in zip(serial.universes,parallel.universes):
        assert actual.status==expected.status=='ok'
        assert actual.candidates==expected.candidates
        np.testing.assert_array_equal(actual.features,expected.features)
        assert actual.diagnostics==expected.diagnostics
