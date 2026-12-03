"""Atom-balanced natural-product modification hypotheses, with real SMARTS.

The 44 single-step entries include inverse reactions and functional-group scope
variants needed to conserve explicit hydrogens. The 24 two-step entries compose
these rules rather than substituting a mass-only lookup for a chemical reaction.
Examples are small, author-created chemistry fixtures, not competition records.
Stereochemistry is intentionally unspecified because the official metric removes
it. These are candidate-generating hypotheses, not validated enzyme mechanisms.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache

from rdkit import Chem


@dataclass(frozen=True)
class TransformationSpec:
    id: str
    name: str
    delta_mass: float
    reaction_smarts: tuple[str, ...] = ()
    steps: tuple[str, ...] = ()
    formula_delta: tuple[tuple[str, int], ...] = ()
    diagnostic_losses: tuple[float, ...] = ()
    example_parent: str = ""

    @property
    def smarts(self):
        return self.reaction_smarts

    def as_dict(self):
        return asdict(self)


def _formula_mass(formula):
    table = Chem.GetPeriodicTable()
    return float(sum(table.GetMostCommonIsotopeMass(table.GetAtomicNumber(element)) * count
                     for element, count in formula))


# (id, name, signed elemental delta, reaction SMARTS, small substrate witness)
_SINGLE_RULES = (('o_methyl_add', 'O methylation', (('C', 1), ('H', 2)), '[O;H1:1]>>[O;H0:1]C', 'CCO'),
 ('o_methyl_remove', 'reverse O methylation', (('C', -1), ('H', -2)), '[O;H0:1][CH3]>>[O;H1:1]', 'CCOC'),
 ('n_primary_methyl_add',
  'primary-amine N methylation',
  (('C', 1), ('H', 2)),
  '[N;X3;H2;+0:1]>>[N;H1;+0:1]C',
  'CCN'),
 ('n_primary_methyl_remove',
  'reverse primary-amine N methylation',
  (('C', -1), ('H', -2)),
  '[N;X3;H1;+0:1][CH3]>>[N;H2;+0:1]',
  'CCNC'),
 ('n_secondary_methyl_add',
  'secondary-amine N methylation',
  (('C', 1), ('H', 2)),
  '[N;X3;H1;+0:1]>>[N;H0;+0:1]C',
  'CCNC'),
 ('n_secondary_methyl_remove',
  'reverse secondary-amine N methylation',
  (('C', -1), ('H', -2)),
  '[N;X3;H0;+0:1][CH3]>>[N;H1;+0:1]',
  'CCN(C)C'),
 ('aryl_methyl_add', 'aromatic C methylation', (('C', 1), ('H', 2)), '[cH:1]>>[cH0:1]C', 'c1ccccc1'),
 ('aryl_methyl_remove',
  'reverse aromatic C methylation',
  (('C', -1), ('H', -2)),
  '[cH0:1][CH3]>>[cH:1]',
  'Cc1ccccc1'),
 ('aryl_hydroxy_add', 'aromatic hydroxylation', (('O', 1),), '[cH:1]>>[cH0:1]O', 'c1ccccc1'),
 ('aryl_hydroxy_remove', 'reverse aromatic hydroxylation', (('O', -1),), '[cH0:1][OH]>>[cH:1]', 'Oc1ccccc1'),
 ('methyl_hydroxy_add', 'terminal aliphatic hydroxylation', (('O', 1),), '[CH3:1]>>[CH2:1]O', 'CC'),
 ('methyl_hydroxy_remove',
  'reverse terminal aliphatic hydroxylation',
  (('O', -1),),
  '[CH2:1][OH]>>[CH3:1]',
  'CCO'),
 ('methylene_hydroxy_add', 'secondary aliphatic hydroxylation', (('O', 1),), '[CH2:1]>>[CH:1]O', 'CCC'),
 ('methylene_hydroxy_remove',
  'reverse secondary aliphatic hydroxylation',
  (('O', -1),),
  '[CH:1]([OH])>>[CH2:1]',
  'CC(O)C'),
 ('methine_hydroxy_add', 'tertiary aliphatic hydroxylation', (('O', 1),), '[CH:1]>>[C;H0:1]O', 'CC(C)C'),
 ('methine_hydroxy_remove',
  'reverse tertiary aliphatic hydroxylation',
  (('O', -1),),
  '[C;X4;H0:1]([OH])>>[CH:1]',
  'CC(O)(C)C'),
 ('aryl_methoxy_add',
  'aromatic methoxylation',
  (('C', 1), ('H', 2), ('O', 1)),
  '[cH:1]>>[cH0:1]OC',
  'c1ccccc1'),
 ('aryl_methoxy_remove',
  'reverse aromatic methoxylation',
  (('C', -1), ('H', -2), ('O', -1)),
  '[cH0:1]O[CH3]>>[cH:1]',
  'COc1ccccc1'),
 ('o_acetyl_add',
  'O acetylation',
  (('C', 2), ('H', 2), ('O', 1)),
  '[O;H1:1]-[#6;!$([#6]=[O,S]):2]>>[O;H0:1](-[#6:2])C(=O)C',
  'CCO'),
 ('o_acetyl_remove',
  'reverse O acetylation',
  (('C', -2), ('H', -2), ('O', -1)),
  '[O;H0:1](-[#6;!$([#6]=[O,S]):2])C(=O)[CH3]>>[O;H1:1]-[#6:2]',
  'CCOC(C)=O'),
 ('n_primary_acetyl_add',
  'primary-amine N acetylation',
  (('C', 2), ('H', 2), ('O', 1)),
  '[N;X3;H2;+0:1]-[#6;!$([#6]=[O,S]):2]>>[N;H1;+0:1](-[#6:2])C(=O)C',
  'CCN'),
 ('n_primary_acetyl_remove',
  'reverse primary-amine N acetylation',
  (('C', -2), ('H', -2), ('O', -1)),
  '[N;X3;H1;+0:1](-[#6;!$([#6]=[O,S]):2])C(=O)[CH3]>>[N;H2;+0:1]-[#6:2]',
  'CCNC(C)=O'),
 ('o_prenyl_add', 'O prenylation', (('C', 5), ('H', 8)), '[O;H1:1]>>[O;H0:1]CC=C(C)C', 'CCO'),
 ('o_prenyl_remove',
  'reverse O prenylation',
  (('C', -5), ('H', -8)),
  '[O;H0:1]CC=C(C)C>>[O;H1:1]',
  'CCOCC=C(C)C'),
 ('aryl_prenyl_add', 'aromatic C prenylation', (('C', 5), ('H', 8)), '[cH:1]>>[cH0:1]CC=C(C)C', 'c1ccccc1'),
 ('aryl_prenyl_remove',
  'reverse aromatic C prenylation',
  (('C', -5), ('H', -8)),
  '[cH0:1]CC=C(C)C>>[cH:1]',
  'CC(C)=CCc1ccccc1'),
 ('o_hexosyl_add',
  'O hexosylation',
  (('C', 6), ('H', 10), ('O', 5)),
  '[O;H1:1]>>[O;H0:1]C1OC(CO)C(O)C(O)C1O',
  'CCO'),
 ('o_hexosyl_remove',
  'reverse O hexosylation',
  (('C', -6), ('H', -10), ('O', -5)),
  '[O;H0:1]C1OC(CO)C(O)C(O)C1O>>[O;H1:1]',
  'CCOC1OC(CO)C(O)C(O)C1O'),
 ('o_rhamnosyl_add',
  'O deoxyhexosylation (rhamnose-like)',
  (('C', 6), ('H', 10), ('O', 4)),
  '[O;H1:1]>>[O;H0:1]C1OC(C)C(O)C(O)C1O',
  'CCO'),
 ('o_rhamnosyl_remove',
  'reverse O deoxyhexosylation (rhamnose-like)',
  (('C', -6), ('H', -10), ('O', -4)),
  '[O;H0:1]C1OC(C)C(O)C(O)C1O>>[O;H1:1]',
  'CCOC1OC(C)C(O)C(O)C1O'),
 ('o_glucuronyl_add',
  'O glucuronidation',
  (('C', 6), ('H', 8), ('O', 6)),
  '[O;H1:1]>>[O;H0:1]C1OC(C(=O)O)C(O)C(O)C1O',
  'CCO'),
 ('o_glucuronyl_remove',
  'reverse O glucuronidation',
  (('C', -6), ('H', -8), ('O', -6)),
  '[O;H0:1]C1OC(C(=O)O)C(O)C(O)C1O>>[O;H1:1]',
  'CCOC1OC(C(=O)O)C(O)C(O)C1O'),
 ('o_sulfate_add', 'O sulfation', (('O', 3), ('S', 1)), '[O;H1:1]>>[O;H0:1]S(=O)(=O)O', 'CCO'),
 ('o_sulfate_remove',
  'reverse O sulfation',
  (('O', -3), ('S', -1)),
  '[O;H0:1]S(=O)(=O)[OH]>>[O;H1:1]',
  'CCOS(=O)(=O)O'),
 ('aryl_carboxy_add', 'aromatic carboxylation', (('C', 1), ('O', 2)), '[cH:1]>>[cH0:1]C(=O)O', 'c1ccccc1'),
 ('aryl_carboxy_remove',
  'reverse aromatic carboxylation',
  (('C', -1), ('O', -2)),
  '[cH0:1]C(=O)[OH]>>[cH:1]',
  'OC(=O)c1ccccc1'),
 ('alkene_hydrogenation_add', 'alkene hydrogenation', (('H', 2),), '[C:1]=[C:2]>>[C:1]-[C:2]', 'CC=C'),
 ('alkene_hydrogenation_remove',
  'reverse alkene hydrogenation',
  (('H', -2),),
  '[C;!H0:1]-[C;!H0:2]>>[C:1]=[C:2]',
  'CCC'),
 ('aldehyde_reduction_add',
  'aldehyde reduction',
  (('H', 2),),
  '[CH:1](=[O;H0:2])[#6:3]>>[CH2:1]([OH:2])[#6:3]',
  'CC=O'),
 ('aldehyde_reduction_remove',
  'reverse aldehyde reduction',
  (('H', -2),),
  '[CH2:1]([OH:2])[#6:3]>>[CH:1](=[O;H0:2])[#6:3]',
  'CCO'),
 ('ketone_reduction_add',
  'ketone reduction',
  (('H', 2),),
  '[C;H0:1](=[O;H0:2])([#6:3])[#6:4]>>[CH:1]([OH:2])([#6:3])[#6:4]',
  'CC(=O)C'),
 ('ketone_reduction_remove',
  'reverse ketone reduction',
  (('H', -2),),
  '[CH:1]([OH:2])([#6:3])[#6:4]>>[C;H0:1](=[O;H0:2])([#6:3])[#6:4]',
  'CC(O)C'),
 ('vinyl_hydration_add',
  'terminal-vinyl hydration',
  (('H', 2), ('O', 1)),
  '[CH2:1]=[CH:2]>>[CH3:1][CH:2]O',
  'CC=C'),
 ('vinyl_hydration_remove',
  'reverse terminal-vinyl hydration',
  (('H', -2), ('O', -1)),
  '[CH3:1][CH:2]([OH])>>[CH2:1]=[CH:2]',
  'CC(O)C'))

# (id, name, ordered single-step ids, small substrate witness)
_COMBINATIONS = (('o_dimethyl', 'o dimethyl', ('o_methyl_add', 'o_methyl_add'), 'OCCO'),
 ('n_dimethyl', 'n dimethyl', ('n_primary_methyl_add', 'n_secondary_methyl_add'), 'CCN'),
 ('aryl_dihydroxy', 'aryl dihydroxy', ('aryl_hydroxy_add', 'aryl_hydroxy_add'), 'c1ccccc1'),
 ('aryl_c_o_methyl', 'aryl c o methyl', ('aryl_methyl_add', 'o_methyl_add'), 'Oc1ccccc1'),
 ('hydroxy_o_methyl', 'hydroxy o methyl', ('aryl_hydroxy_add', 'o_methyl_add'), 'c1ccccc1'),
 ('hydroxy_o_acetyl', 'hydroxy o acetyl', ('aryl_hydroxy_add', 'o_acetyl_add'), 'c1ccccc1'),
 ('hydroxy_o_sulfate', 'hydroxy o sulfate', ('aryl_hydroxy_add', 'o_sulfate_add'), 'c1ccccc1'),
 ('hydroxy_o_hexosyl', 'hydroxy o hexosyl', ('aryl_hydroxy_add', 'o_hexosyl_add'), 'c1ccccc1'),
 ('hydroxy_o_rhamnosyl', 'hydroxy o rhamnosyl', ('aryl_hydroxy_add', 'o_rhamnosyl_add'), 'c1ccccc1'),
 ('hydroxy_o_glucuronyl', 'hydroxy o glucuronyl', ('aryl_hydroxy_add', 'o_glucuronyl_add'), 'c1ccccc1'),
 ('hexosyl_o_acetyl', 'hexosyl o acetyl', ('o_hexosyl_add', 'o_acetyl_add'), 'CCO'),
 ('hexosyl_o_methyl', 'hexosyl o methyl', ('o_hexosyl_add', 'o_methyl_add'), 'CCO'),
 ('hexosyl_o_sulfate', 'hexosyl o sulfate', ('o_hexosyl_add', 'o_sulfate_add'), 'CCO'),
 ('double_hexosyl', 'double hexosyl', ('o_hexosyl_add', 'o_hexosyl_add'), 'CCO'),
 ('hexosyl_rhamnosyl', 'hexosyl rhamnosyl', ('o_hexosyl_add', 'o_rhamnosyl_add'), 'CCO'),
 ('rhamnosyl_o_acetyl', 'rhamnosyl o acetyl', ('o_rhamnosyl_add', 'o_acetyl_add'), 'CCO'),
 ('glucuronyl_o_methyl', 'glucuronyl o methyl', ('o_glucuronyl_add', 'o_methyl_add'), 'CCO'),
 ('o_prenyl_hydrogenate', 'o prenyl hydrogenate', ('o_prenyl_add', 'alkene_hydrogenation_add'), 'CCO'),
 ('aryl_prenyl_hydrogenate',
  'aryl prenyl hydrogenate',
  ('aryl_prenyl_add', 'alkene_hydrogenation_add'),
  'c1ccccc1'),
 ('ketone_reduce_hexosyl', 'ketone reduce hexosyl', ('ketone_reduction_add', 'o_hexosyl_add'), 'CC(=O)C'),
 ('aldehyde_reduce_acetyl', 'aldehyde reduce acetyl', ('aldehyde_reduction_add', 'o_acetyl_add'), 'CC=O'),
 ('carboxy_methyl_ester', 'carboxy methyl ester', ('aryl_carboxy_add', 'o_methyl_add'), 'c1ccccc1'),
 ('aliphatic_hydroxy_methyl', 'aliphatic hydroxy methyl', ('methyl_hydroxy_add', 'o_methyl_add'), 'CC'),
 ('o_diacetyl', 'o diacetyl', ('o_acetyl_add', 'o_acetyl_add'), 'OCCO'))


@lru_cache(maxsize=1)
def _specifications():
    specs = []
    for id_, name, formula, smarts, example in _SINGLE_RULES:
        losses = ()
        if id_ in {"o_hexosyl_add", "o_rhamnosyl_add", "o_glucuronyl_add", "o_sulfate_add"}:
            losses = (_formula_mass(formula),)
        elif id_ in {"o_acetyl_add", "n_primary_acetyl_add"}:
            losses = (_formula_mass(formula), _formula_mass((("C", 2), ("H", 4), ("O", 2))))
        specs.append(TransformationSpec(id_, name, _formula_mass(formula), (smarts,),
                                        formula_delta=formula, diagnostic_losses=losses,
                                        example_parent=example))
    by_id = {spec.id: spec for spec in specs}
    for id_, name, steps, example in _COMBINATIONS:
        elemental = {}
        for step in steps:
            for element, amount in by_id[step].formula_delta:
                elemental[element] = elemental.get(element, 0) + amount
        formula = tuple(sorted((element, amount) for element, amount in elemental.items() if amount))
        losses = tuple(sorted({loss for step in steps for loss in by_id[step].diagnostic_losses}))
        specs.append(TransformationSpec(id_, name, _formula_mass(formula), steps=steps,
                                        formula_delta=formula, diagnostic_losses=losses,
                                        example_parent=example))
    return tuple(specs)


def transformation_specs() -> list[TransformationSpec]:
    """Return 68 deterministic, immutable reaction specifications."""
    return list(_specifications())
