"""Finite current-byte admission of the two public author MSG forward releases.

Only source text, JSON, ZIP metadata and byte hashes are read. No checkpoint
deserialization, numeric-table parsing, downloads, or model execution occurs.
Source MIT and competition permission are separate from checkpoint licensing.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import zipfile
from urllib.parse import urlparse, parse_qs

COMMIT = "e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6"
TREE_SHA = "9e03117d6e375948d2dddd36ac86a61327b63c40bc544028b2a138c39d24dbe7"
README_SHA = "7c971d39e935f46125db2a6859d2f6130996794abeaab4375740bb44ce88529e"
README_BLOB = "52b938accb400045c2f9c31da5553177d2672f80"
LICENSE_SHA = "611892e1b74471385c70d627fbc8466ba143ff6e92a17e32e9d937da67c62d0c"
LICENSE_BLOB = "9adbe3238e983aca158203d0079c6041d1ad2479"
SCHEMA = "casmi26-clean-forward-gate-v1"
OWN_SOURCES = {
    "src/models/forward_sim_wrapper.py": "c3881ed8bc8fda9882e2822a6763a3084fe43b49c2ecbfaa9875b36aeda96037",
    "src/models/stage5_iceberg_tensor.py": "7cc84bd8711a696aa224c62a56f149af56616334545fb8908be88bd32c7c1353",
    "src/models/stage5_glacier_tensor.py": "f03f771403816719ce30aff22ece440c6cbd54964e1e55153e90124f3f3cc716",
}
SPECTRAL_SHA = "38831e6f63ff827e1a1042c733bb4555e801a6404a597c38fdc6ecc94a384760"
RELEASES = {
    "iceberg": {
        "release": "iceberg_msg_all",
        "url": "https://www.dropbox.com/scl/fo/kwm35ih8tlfnshfrcq8ot/AOeS4M0_v9MhqeEZys9sCRQ?rlkey=f1n6pbzx94g1k2el2wcbmee61&dl=1",
        "archive": "models/iceberg_msg_all/author-release.zip",
        "archive_sha256": "aef7d540072f77e8a2ff698874e25868581ec2322dd5dceaac4d7acec3295ea1",
        "checkpoints": {
            "gen": ("models/iceberg_msg_all/gen/best.ckpt", "2752e31fb7acbc51ce7c7b4de089fd57dbb66ce93349a4fb8521108ffc933109", "gen/best.ckpt"),
            "inten": ("models/iceberg_msg_all/inten_contr/best.ckpt", "b0d87deabc470dfa8379287f443067cfc2bec4999f17ef0f507702b3e4640b5b", "inten_contr/best.ckpt")},
    },
    "glacier": {
        "release": "glacier_msg",
        "url": "https://www.dropbox.com/scl/fo/r82eluc6qhm48h9b4xgze/AK_SVKXUOcJlGk8TnC6na9I?rlkey=c4upk39c21h6go4rbzxfmd9jo&dl=1",
        "archive": "models/glacier_msg/author-release.zip",
        "archive_sha256": "85de2ebcaa1d7b65d08b2c0d7945874275ed6129c24bfe70876bc42305eebc77",
        "checkpoints": {
            "joint": ("models/glacier_msg/best.ckpt", "59c8d1d7f8838fda53282bed99af3988d070f1c9928a4d78d8a96b4d7265dd2a", "best.ckpt")},
    },
}
# Git blob SHA1s obtained independently through the connected GitHub API at COMMIT.
AUTHOR_BLOBS = {
    "src/ms_pred/__init__.py": "24f75b90dab7182482b1eec205b9741d1ea74d70",
    "src/ms_pred/__main__.py": "f995faccebb7a6e1344cc7c14aee8d8e25cb5682",
    "src/ms_pred/autoregr_gen/autoregr_data.py": "90d1b1313b523f94e7630c5e984a5b5dbceec963",
    "src/ms_pred/autoregr_gen/autoregr_model.py": "989008c5d65d0977fcc4b63e14cea9646e34df43",
    "src/ms_pred/autoregr_gen/hyperopt.py": "78dc3264a340ed37b318cbba11d78490d74ac313",
    "src/ms_pred/autoregr_gen/predict.py": "75fa9870b7be0afe3fd12bfcdf4c129d9b6e57d6",
    "src/ms_pred/autoregr_gen/train.py": "01059af219913d3081464dff29e565a10021ca16",
    "src/ms_pred/common/__init__.py": "452465cad06257a5de56d596c349fd67faa2155c",
    "src/ms_pred/common/adduct_validation.py": "28891a74b79cface2ab62297fdf0c6987c654b95",
    "src/ms_pred/common/annotate_checkpoint_adducts.py": "dc747b78a6be6dc3fd11165fdc7f8bf29ad07929",
    "src/ms_pred/common/bootstrap_utils.py": "39f8b9eb930bcd1106ee6779676413258e65278b",
    "src/ms_pred/common/chem_utils.py": "5c49f1c81da673c50bac5739e2b6954ff60e537b",
    "src/ms_pred/common/denoising_utils.py": "d5bf9c7f162e23120619d21a5a23bf4f7f8f51ab",
    "src/ms_pred/common/fingerprint.py": "7a72933f1eb5764f999cba3df1432014948624a2",
    "src/ms_pred/common/mces_utils.py": "8172a053209cd0de071ccab894ca447df1e08614",
    "src/ms_pred/common/misc_utils.py": "f8441983cea3e5212f661c4be31b9eb8c537d8c7",
    "src/ms_pred/common/parallel_utils.py": "dac377d0cc1ffd3082b31df0944eefc123f6cded",
    "src/ms_pred/common/plot_utils.py": "07e7f8201784f30f49240f7dad1872a639fc00ce",
    "src/ms_pred/common/splitter.py": "8dad7b7a55f9950f101c3d42a9b647a939052aa9",
    "src/ms_pred/ffn_pred/ffn_data.py": "fb3f64e0165c1c4ba9f5ee2e1f17b4538c3ea85b",
    "src/ms_pred/ffn_pred/ffn_hyperopt.py": "e48101bbf9a3cb95fb20c0a653f40fdfdcd5f3ce",
    "src/ms_pred/ffn_pred/ffn_model.py": "7b112693ba5c2534b14aa9997e859d8e73f971cf",
    "src/ms_pred/ffn_pred/predict.py": "0bd589d7b8a4538ed2e852f4e82c3c390c5f70dc",
    "src/ms_pred/ffn_pred/train.py": "6ece1fc56210899ca3b75487ebb08dcda2f250fd",
    "src/ms_pred/glacier/dataset.py": "6c079483b8b5eddc783b7b9e62f20b62759317e4",
    "src/ms_pred/glacier/joint_model.py": "a94f4acdce81bca23803e6e7567bc11e249c5b20",
    "src/ms_pred/glacier/predict_inten_joint.py": "e18591c1d1d8b8f36dcf53b9abd980fab453a619",
    "src/ms_pred/glacier/predict_smis_joint.py": "9375a22b610172e1f953572001962880f5391abc",
    "src/ms_pred/glacier/train_contr_joint.py": "b382519337bd6b8c5eb71853d269ccd556d8f588",
    "src/ms_pred/glacier/train_joint.py": "f1ddc74a4f6cc588129413f7ed5b6e83e845b151",
    "src/ms_pred/gnn_pred/gnn_data.py": "2c425bee3b8c468eaaf92bbfe2bbf97bac82e6df",
    "src/ms_pred/gnn_pred/gnn_hyperopt.py": "c7753fe4ce300aa5084558b74b6764a6036c256d",
    "src/ms_pred/gnn_pred/gnn_model.py": "3bb912d500ed6502bfe9de6ef3aedecbaa7885af",
    "src/ms_pred/gnn_pred/predict.py": "7e8804492621b34a00f694b2ad156eeb8db907a6",
    "src/ms_pred/gnn_pred/train.py": "5190a70c53b638bb5d375c905104ccc5fa65e5eb",
    "src/ms_pred/graff_ms/graff_ms_data.py": "443c6a2e5594684aa8b83728a721a967dea5b189",
    "src/ms_pred/graff_ms/graff_ms_hyperopt.py": "87226c335dbc98077dd209bb5529d149f5a61e27",
    "src/ms_pred/graff_ms/graff_ms_model.py": "f759c0c8a9507fc69be5a0770e49edda4fdb726b",
    "src/ms_pred/graff_ms/predict.py": "f0bf546afcef5f02231197e35082894877d9dfde",
    "src/ms_pred/graff_ms/prepare_form_dataset.py": "6fa4e275a4319ea5ebe754613fb5b58ce55ac5f1",
    "src/ms_pred/graff_ms/train.py": "27b9e8fdd31457f6665ec6028b921b8341dd137a",
    "src/ms_pred/graphormer/__init__.py": "a9eb5b05de24509d907b3953afbd12ce6af2af97",
    "src/ms_pred/graphormer/graphormer_graph_encoder.py": "29c8690cce0d76aaa21c211c2bc7fa66d1bfccf6",
    "src/ms_pred/graphormer/graphormer_graph_encoder_layer.py": "47cd6cbd94712da670ce151c083f7d5e38a58f69",
    "src/ms_pred/graphormer/graphormer_layers.py": "59fd173aaaca2fc192ebd1093b43de818bce9fa9",
    "src/ms_pred/graphormer/multihead_attention.py": "44e7a527fdf4d27470e8bb51d0d0520f988c57dc",
    "src/ms_pred/iceberg/dag_data.py": "54fdfc343ffa66eae821df4ce2c63b616322b9b0",
    "src/ms_pred/iceberg/gen_hyperopt.py": "337ce8f4604e5e442af036babb7d9d817aa5587d",
    "src/ms_pred/iceberg/gen_model.py": "3cb180236de21c70ad6e54a86a6e8c2e0f559613",
    "src/ms_pred/iceberg/graph_mutate.py": "cfc4f40330c30d6a2dff9f592398b0094921fff3",
    "src/ms_pred/iceberg/iceberg_elucidation.py": "f0d2bf37293a351f195efa999c3a15392328c889",
    "src/ms_pred/iceberg/iceberg_extract_fragments.py": "48c81a31f588d434c3fa71046527997cac213116",
    "src/ms_pred/iceberg/inten_hyperopt.py": "66983a21160f93b9d6cfd9660f8432ad6a7e6dde",
    "src/ms_pred/iceberg/inten_model.py": "920697594f23badf163eb3a0a78cacc87a650542",
    "src/ms_pred/iceberg/joint_model.py": "02f5bbd86b906a39d5835ad940c35bac9047146d",
    "src/ms_pred/iceberg/predict_gen.py": "b02d75ef9684c42ffd0f9c8802ae309359c87502",
    "src/ms_pred/iceberg/predict_inten.py": "c261f7cf0cb2695fa5b8a20d58a367ed848a8b12",
    "src/ms_pred/iceberg/predict_smis.py": "066b030940e3b9f395b1ef3dae7e6450236a3cc0",
    "src/ms_pred/iceberg/train_contr_inten.py": "917a6b3a2ef25594ce12563ffa1af3721978495c",
    "src/ms_pred/iceberg/train_gen.py": "dbf3a55dbdbe21f2779a6fe85311203b89956164",
    "src/ms_pred/iceberg/train_inten.py": "ab75bec82df21bf8a7d84cc4fa9c945724cdc878",
    "src/ms_pred/magma/fragmentation.py": "6cf0a82204dee9433beb61977da111565c7b5aa9",
    "src/ms_pred/magma/run_magma.py": "98c66670a678572b9548ae87c6769d55bd2bc7c1",
    "src/ms_pred/marason/dag_data.py": "3183424e7d837ceaac64c203e6c81d8da6d0d7b0",
    "src/ms_pred/marason/gen_hyperopt.py": "fedff3bb8fdaad1471c0218dd9828a4645b3817d",
    "src/ms_pred/marason/gen_model.py": "6b36b145cce4c8bf251f6643a1c2d96e9ec2f07b",
    "src/ms_pred/marason/inten_hyperopt.py": "444d6aa2f0bd4dda2acf5fd20f51c3843cfd6194",
    "src/ms_pred/marason/inten_model.py": "e9c476ce468aea50d1ed5210c447f567724d15c1",
    "src/ms_pred/marason/joint_model.py": "07aeb1db13528872996a14248a4fc062a9abdd37",
    "src/ms_pred/marason/predict_gen.py": "9f8e01329a81e40c73ade30eee7de8ddfcc1b678",
    "src/ms_pred/marason/predict_inten.py": "62ee1f4d4a0d955854b4396b349888bdc0c481a9",
    "src/ms_pred/marason/predict_smis.py": "d449816fd77f6335225190730ceae7b5b5ca7f81",
    "src/ms_pred/marason/test_inten.py": "15e68cf5d2238772072abc13a3678e9e5c24fec8",
    "src/ms_pred/marason/train_gen.py": "3e4c1e5970ad9ed4ee2398f01f515f8b7d551752",
    "src/ms_pred/marason/train_inten.py": "4f5fe0619fce2c1246e1fbb416e88892c18f2ad0",
    "src/ms_pred/massformer_pred/__init__.py": "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391",
    "src/ms_pred/massformer_pred/_massformer_graph_featurizer.py": "eff8a11e06778be1d75979c9686530de8c830eee",
    "src/ms_pred/massformer_pred/massformer_code/__init__.py": "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391",
    "src/ms_pred/massformer_pred/massformer_code/algos2.pyx": "118a3a5abad955a34b0faaea53a68828d14a4139",
    "src/ms_pred/massformer_pred/massformer_code/gf_data_utils.py": "4a45e6f3b2b8189cf856d738fe4b12e04a465453",
    "src/ms_pred/massformer_pred/massformer_code/gf_model.py": "d69482204452bea247fd831217effc9c553d23f5",
    "src/ms_pred/massformer_pred/massformer_code/model_extract.py": "90f0dd936afe194d3139136c6bd07a9dbc86104d",
    "src/ms_pred/massformer_pred/massformer_data.py": "866b17ec9c68b9b6b50342a002f353c79903adef",
    "src/ms_pred/massformer_pred/massformer_hyperopt.py": "e9ece002e2fadbb20e062bbddde4b6a9673b8dc4",
    "src/ms_pred/massformer_pred/massformer_model.py": "6870567c213e0c5317a0ac84908400dc2a09b7d7",
    "src/ms_pred/massformer_pred/predict.py": "f0b4e52d2f94ce48fb263526381e4e45acbe31a0",
    "src/ms_pred/massformer_pred/test.py": "9945f5f916ece5196c1b41750d58650daa34b51a",
    "src/ms_pred/massformer_pred/train.py": "8d8cfa626b599ea8c0f23441fb3f94a58654c5d8",
    "src/ms_pred/model_registry.py": "15eeb29d2c58d0e1bc7a15841f8722cfd5b2158b",
    "src/ms_pred/molnetms/molnetms_data.py": "08ca4f7b65c7c8f2b1ea177211898c7799dc3748",
    "src/ms_pred/molnetms/molnetms_hyperopt.py": "ce5d1ff91a862bd8a225554c2f73f31e42ccc9ce",
    "src/ms_pred/molnetms/molnetms_model.py": "6a464df36e1a9834440f486059d135c2b5e63d67",
    "src/ms_pred/molnetms/predict.py": "589bff161dcbf4f70c9c28a48670d7f7193e9f3f",
    "src/ms_pred/molnetms/train.py": "f7e6a30b6785e9838843ffd7fa9b29c8abc75a46",
    "src/ms_pred/nn_utils/__init__.py": "fef9a3f688df8b09f74c7fb38616c11bbb4be77f",
    "src/ms_pred/nn_utils/base_hyperopt.py": "3ba6a30dc20d23080acd1777972ac19f3fa942d4",
    "src/ms_pred/nn_utils/dgl_graph_ops.py": "cba018dbbf1107692e6ca563cb3ea91209c7ade1",
    "src/ms_pred/nn_utils/dgl_modules.py": "7f9c156e3e5880679dbddf7f5cd00ff53ee2c946",
    "src/ms_pred/nn_utils/form_embedder.py": "5c56ab5042ff631bacd1806f6e6cfd73a9ef9318",
    "src/ms_pred/nn_utils/mol_graph.py": "1bcee1eac98ed92a5cfb9eb556e4bdcafc349578",
    "src/ms_pred/nn_utils/nn_utils.py": "bf465838f6a85751d75875886a815c810b849271",
    "src/ms_pred/nn_utils/transformer_layer.py": "dc0657bc4dc19d1f87fa85a7a8cf86eff2d8a1a1",
    "src/ms_pred/nn_utils/tune_utils.py": "4622e52054c77c36a1998a99e2173bbb5a1a2b67",
    "src/ms_pred/retrieval/add_top1_mces.py": "93bf3feadcdc2ffc869743ed9f4f9ae23064717e",
    "src/ms_pred/retrieval/bootstrap_metrics.py": "8e23b20b7107c8908b726a45738163e4d78830bd",
    "src/ms_pred/retrieval/rank_binned.py": "b13f282eb64fdbe0a67307ba11551b772fb69c15",
    "src/ms_pred/retrieval/retrieval_benchmark.py": "8708b2822b838c18495ea63e31891c90f616b737",
    "src/ms_pred/retrieval/retrieval_benchmark_msg.py": "93296f11bfd60fbf2f56a2f2f58fd7d539256721",
    "src/ms_pred/retrieval/retrieval_benchmark_torchmetrics.py": "4c47fab510f1e3d2a5524791ff8aa1b089eed0f1",
    "src/ms_pred/scarf_pred/gen_hyperopt.py": "7703a26a07d73cc1b8783ec943e808494cbad62d",
    "src/ms_pred/scarf_pred/inten_hyperopt.py": "1393b603c4e2d9d259ffcd97ac9b15c3686cc130",
    "src/ms_pred/scarf_pred/predict_gen.py": "a63b8cdc857b87610fd105f56d8fb4daf3cc7b18",
    "src/ms_pred/scarf_pred/predict_inten.py": "40bac65ffcb07a90e2a7429355b317be886f62b6",
    "src/ms_pred/scarf_pred/predict_smis.py": "bed5a9523ce24f2e9c20aa35f7f866292b9e85b4",
    "src/ms_pred/scarf_pred/scarf_data.py": "be4fb3460128e9cbbf1ad35930ee3cf6cc593148",
    "src/ms_pred/scarf_pred/scarf_model.py": "4a5c87a07e6d885649ab5a829a229c6d33e60a51",
    "src/ms_pred/scarf_pred/train_gen.py": "6ce32a1ce4027654e70765a242215fd5a4b3ba89",
    "src/ms_pred/scarf_pred/train_inten.py": "62db45a41f58e187be09b3432fdc4b05dfaa497b"
}


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def git_blob(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def inside(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("asset path escapes its declared root: " + str(relative))
    if not path.is_file():
        raise ValueError("required file missing: " + str(path))
    return path


def checked(path, expected, verified):
    path = Path(path).resolve()
    actual = sha256(path)
    if actual != expected:
        raise ValueError("current SHA256 differs from reviewed bytes: " + str(path))
    verified.append({"path": str(path), "sha256": actual, "bytes": path.stat().st_size})
    return path


def canonical_dropbox(value):
    url = urlparse(value)
    if url.scheme != "https" or url.netloc != "www.dropbox.com":
        raise ValueError("release must be the original HTTPS Dropbox link")
    params = parse_qs(url.query, strict_parsing=True)
    if set(params) - {"rlkey", "st", "dl"} or len(params.get("rlkey", [])) != 1:
        raise ValueError("unreviewed Dropbox URL parameter")
    return url.netloc, url.path, params["rlkey"][0]


def readme_binding(readme, releases=RELEASES):
    links = re.findall(r"https://www\.dropbox\.com/[^\s)<>]+", readme)
    normalized = {canonical_dropbox(link) for link in links}
    for channel, spec in releases.items():
        if canonical_dropbox(spec["url"]) not in normalized:
            raise ValueError("author README does not identify release: " + channel)
    return {k: v["url"] for k, v in releases.items()}


def verify_author_tree(root, blobs=AUTHOR_BLOBS, aggregate=TREE_SHA):
    root = Path(root).resolve()
    actual_names = {p.relative_to(root).as_posix() for p in (root / "src/ms_pred").rglob("*")
                    if p.is_file() and p.suffix in (".py", ".pyx")}
    if actual_names != set(blobs):
        raise ValueError("author source file set differs from pinned commit")
    digest, verified = hashlib.sha256(), []
    for relative in sorted(blobs):
        path = inside(root, relative)
        data = path.read_bytes()
        if git_blob(data) != blobs[relative]:
            raise ValueError("author Git blob mismatch: " + relative)
        actual = hashlib.sha256(data).hexdigest()
        digest.update(relative.encode() + b"\0" + bytes.fromhex(actual))
        verified.append({"path": str(path), "sha256": actual, "git_blob_sha1": blobs[relative],
                         "bytes": len(data)})
    if digest.hexdigest() != aggregate:
        raise ValueError("author source aggregate mismatch")
    return verified


def verify_archive_members(archive, checkpoints):
    """Hash the exact ZIP member bytes; never extract or deserialize them."""
    result = {}
    with zipfile.ZipFile(archive) as handle:
        for info in handle.infolist():
            name = PurePosixPath(info.filename)
            if info.is_dir() and info.filename == "/":
                continue
            if name.is_absolute() or ".." in name.parts:
                raise ValueError("unsafe member name in reviewed archive")
        for role, (_, expected, suffix) in checkpoints.items():
            matches = [i for i in handle.infolist() if not i.is_dir()
                       and (i.filename == suffix or i.filename.endswith("/" + suffix))]
            if len(matches) != 1:
                raise ValueError("ambiguous/missing checkpoint member: " + role)
            member = matches[0]
            if not 0 < member.file_size < 300 * 1024**2:
                raise ValueError("checkpoint ZIP member size outside reviewed bound")
            with handle.open(member) as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != expected:
                raise ValueError("archive member checkpoint SHA mismatch: " + role)
            result[role] = {"member": member.filename, "sha256": actual, "bytes": member.file_size}
    return result


def verify_assets(root, *, source_root=None, own_source_root=None, author_readme=None,
                  spectral_source=None):
    root = Path(root).resolve()
    source_root = Path(source_root or root / "r1/vendor/ms-pred").resolve()
    own_source_root = Path(own_source_root or root / "r1/project").resolve()
    author_readme = Path(author_readme or root / "package-author-r1/README.md").resolve()
    spectral_source = Path(spectral_source or
                           root.parent / "source/repo-r8/casmi26/src/retrieval/spectral_library.py").resolve()
    # Runtime source and own numerical ports must belong to the selected local bundle.
    if not source_root.is_relative_to(root) or not own_source_root.is_relative_to(root):
        raise ValueError("runtime source root must stay in the selected forward bundle")
    verified = []
    readme = checked(author_readme, README_SHA, verified).read_bytes()
    if git_blob(readme) != README_BLOB:
        raise ValueError("README Git blob mismatch")
    readme_binding(readme.decode("utf-8"))
    license_path = checked(inside(source_root, "LICENSE"), LICENSE_SHA, verified)
    if git_blob(license_path.read_bytes()) != LICENSE_BLOB:
        raise ValueError("author license Git blob mismatch")
    verified.extend(verify_author_tree(source_root))
    own = {}
    for relative, expected in OWN_SOURCES.items():
        own[relative] = str(checked(inside(own_source_root, relative), expected, verified))
    checked(spectral_source, SPECTRAL_SHA, verified)
    models = {}
    for channel, spec in RELEASES.items():
        archive = checked(inside(root, spec["archive"]), spec["archive_sha256"], verified)
        checkpoint_paths = {}
        for role, (relative, expected, _) in spec["checkpoints"].items():
            checkpoint_paths[role] = str(checked(inside(root, relative), expected, verified))
        members = verify_archive_members(archive, spec["checkpoints"])
        models[channel] = {"release": spec["release"], "checkpoints": checkpoint_paths,
                           "archive": str(archive), "archive_sha256": spec["archive_sha256"],
                           "author_url": spec["url"], "archive_member_bindings": members}
    return {"schema": SCHEMA, "status": "GREEN", "green": True,
            "root": str(root), "source_root": str(source_root),
            "own_source_root": str(own_source_root), "own_source_paths": own,
            "spectral_source": str(spectral_source), "author_readme": str(author_readme),
            "source_commit": COMMIT, "source_tree_sha256": TREE_SHA,
            "verified_files": verified, "models": models,
            "verifier_sha256": sha256(__file__),
            "permissions": {
                "source_license": "MIT; original LICENSE accompanies author source",
                "checkpoint_license": "no separate MIT checkpoint license asserted",
                "competition_permission": "host topics #748882 and #744338 allow original author MSG checkpoints plus original training code/data references; live host evidence retained by parent",
                "author_readme": "https://github.com/coleygroup/ms-pred/blob/" + COMMIT + "/README.md",
                "training_code": ["src/ms_pred/iceberg/train_gen.py", "src/ms_pred/iceberg/train_inten.py",
                                  "src/ms_pred/glacier/train_joint.py", "src/ms_pred/glacier/train_contr_joint.py"],
                "training_configs": ["configs/iceberg/msg_all/dag_train_msg_all_iceberg.yaml",
                                     "configs/glacier/joint_train_msg.yaml"],
                "training_data": "author README: MassSpecGym; ICEBERG msg_all uses author-described MSG CE-imputation/pseudo-label pipeline"},
            "scope": {"checkpoint_deserialization": False, "numeric_asset_values_read": False,
                      "release_binding": "author README URL + exact ZIP bytes + embedded checkpoint SHA + current checkpoint SHA",
                      "numerical_runtime_parity_or_speed_certified": False}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--source-root")
    parser.add_argument("--own-source-root")
    parser.add_argument("--author-readme")
    parser.add_argument("--spectral-source")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    try:
        result = verify_assets(args.root, source_root=args.source_root,
                               own_source_root=args.own_source_root,
                               author_readme=args.author_readme, spectral_source=args.spectral_source)
        code = 0
    except (ValueError, OSError, KeyError, zipfile.BadZipFile) as error:
        result = {"schema": SCHEMA, "status": "NOT_GREEN", "green": False,
                  "error": type(error).__name__ + ": " + str(error),
                  "verifier_sha256": sha256(__file__)}
        code = 2
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "output": str(target),
                      "sha256": sha256(target), "error": result.get("error")}))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
