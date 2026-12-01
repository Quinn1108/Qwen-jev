import csv
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn
from unittest.mock import patch

from model import JevModel, LABELS, cache_metadata, fingerprint_texts, load_head, read_head_metadata, save_head
from predict_posts import read_posts, write_predictions
from train import normalize_label, read_rows, split_rows
from features import format_post, select_primary_text, build_structured_preprocessor
from model import encode
from types import SimpleNamespace


class Config:
    hidden_size = 4


class FakeBackbone(nn.Module):
    def __init__(self):
        super().__init__(); self.config = Config(); self.embedding = nn.Embedding(20, 4)
    def forward(self, input_ids, attention_mask, **kwargs):
        return type("Output", (), {"last_hidden_state": self.embedding(input_ids)})()


class FakeTokenizer:
    padding_side = "right"
    def __call__(self, text, truncation=False, max_length=None, add_special_tokens=True, return_attention_mask=False):
        if isinstance(text, list): return {"input_ids": [[ord(c) % 200 + 1 for c in t] for t in text]}
        ids = [ord(c) % 200 + 1 for c in text]
        if truncation and max_length is not None: ids = ids[:max_length]
        if add_special_tokens: ids = self.build_inputs_with_special_tokens(ids)
        return {"input_ids": ids}
    def num_special_tokens_to_add(self, pair=False): return 2
    def build_inputs_with_special_tokens(self, ids): return [201] + list(ids) + [202]
    def pad(self, rows, padding=True, return_tensors="pt"):
        width=max(len(r["input_ids"]) for r in rows)
        ids=[]; masks=[]
        for r in rows:
            seq=list(r["input_ids"]); n=width-len(seq)
            ids.append(seq+[0]*n); masks.append([1]*len(seq)+[0]*n)
        return {"input_ids":torch.tensor(ids),"attention_mask":torch.tensor(masks)}


class TinyTokenizer(FakeTokenizer):
    def __call__(self, text, truncation=False, max_length=None, add_special_tokens=True, return_attention_mask=False):
        if isinstance(text, list):
            return {"input_ids": [[1 + (ord(c) % 18) for c in t] for t in text]}
        ids = [1 + (ord(c) % 18) for c in text]
        if truncation and max_length is not None: ids = ids[:max_length]
        if add_special_tokens: ids = self.build_inputs_with_special_tokens(ids)
        return {"input_ids": ids}
    def build_inputs_with_special_tokens(self, ids): return [1] + list(ids) + [2]


class ClimateTests(unittest.TestCase):
    def test_cuda_auto_dtype_never_falls_back_to_fp32(self):
        from model import resolve_dtype
        with patch("torch.cuda.is_bf16_supported", return_value=False):
            self.assertEqual(resolve_dtype("auto", torch.device("cuda")), torch.float16)

    def test_label_mapping(self):
        self.assertEqual(normalize_label("no"), LABELS[0])
        self.assertEqual(normalize_label("yes"), LABELS[1])
        self.assertEqual(normalize_label("unsure"), LABELS[2])

    def test_language_selection_and_missing_translation(self):
        english = select_primary_text({"text": "This is a clear English post about climate policy.", "translation": "translated"})
        self.assertEqual(english.text_source, "original")
        foreign = select_primary_text({"text": "texto de ejemplo sobre el cambio climático", "translation": "Example English translation about climate change"})
        self.assertEqual(foreign.text_source, "translation")
        mixed = select_primary_text({"text": "unused", "translation": "provided translation"}, detector=lambda _t: ("mixed", 0.51))
        self.assertEqual(mixed.text_selection_status, "translated_mixed_language")
        missing = select_primary_text({"text": "texto de ejemplo sobre el cambio climático", "translation": ""})
        self.assertEqual(missing.text_selection_status, "missing_translation_original_fallback")
        self.assertEqual(missing.selected_text, "texto de ejemplo sobre el cambio climático")
        self.assertEqual(missing.text_source, "original")
        self.assertFalse(missing.translation_available)

    def test_codebook_context_formatting(self):
        selection = select_primary_text({"text": "This is a clear English climate post."})
        formatted = format_post({"text":"x", "country":"Kenya", "bio":"Climate scientist"}, selection,
            codebook_mode="full_codebook", codebook_text="Approved criteria", metadata_groups=["geotemporal","author"])
        self.assertIn("Approved criteria", formatted)
        self.assertIn("Country: Kenya", formatted)
        self.assertIn("Primary social media post:", formatted)
        with self.assertRaises(ValueError): format_post({}, selection, codebook_mode="full_codebook")

    def test_supplied_codebook_is_preserved(self):
        codebook = Path(__file__).resolve().parents[1] / "codebook" / "climate_codebook.txt"
        text = codebook.read_text(encoding="utf-8")
        self.assertIn("Insufficient Context", text)
        self.assertIn("Return exactly one classification label.", text)

    def test_structured_preprocessor_excludes_identifier(self):
        prep = build_structured_preprocessor(["followers_count", "url"], ["country", "account"])
        import pandas as pd
        train_frame = pd.DataFrame([{"followers_count": 100, "url":"u1", "country":"A", "account":"id1"},
                                    {"followers_count": None, "url":"u2", "country":"B", "account":"id2"}])
        prep.fit(train_frame)
        result = prep.transform(pd.DataFrame([{"followers_count": 300, "url":"u3", "country":"unseen", "account":"id3"}]))
        self.assertEqual(result.shape[0], 1)
        self.assertFalse(any("url" in name or "account" in name for name in prep.get_feature_names_out()))
        with self.assertRaises(ValueError):
            build_structured_preprocessor(["is_climate_change_related"], [])

    def test_dataset_validation(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.csv"
            p.write_text("text,label\nhello,climate\nnot enough context,unsure\n", encoding="utf-8")
            self.assertEqual(read_rows(p)[1]["label"], LABELS[2])
            p.write_text("text,label\n,climate\n", encoding="utf-8")
            with self.assertRaises(ValueError): read_rows(p)

    def test_stratified_train_validation_separation(self):
        rows = ([{"id": f"a{i}", "text": f"post a {i}", "label": LABELS[0]} for i in range(50)] +
                [{"id": f"b{i}", "text": f"post b {i}", "label": LABELS[1]} for i in range(50)])
        splits = split_rows(rows, seed=17)
        ids = {name: {row["id"] for row in part} for name, part in splits.items()}
        self.assertFalse(ids["train"] & ids["validation"])
        self.assertEqual([len(splits[k]) for k in ("train", "validation")], [89, 11])
        self.assertEqual(splits, split_rows(rows, seed=17))

    def test_prepare_splits_preserves_translation_metadata_and_excludes_unsure(self):
        from prepare_splits import prepare
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); source=root/"master.csv"
            with source.open("w",newline="",encoding="utf-8") as f:
                fields=["url","country","text","translation","new_label","note","is_climate_change_related"]
                writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
                for i in range(10):
                    writer.writerow({"url":f"u{i}","country":"A","text":f"English post {i}",
                                     "translation":f"English translation {i}","new_label":"yes",
                                     "note":"annotation metadata","is_climate_change_related":"yes"})
                for i in range(10,20):
                    writer.writerow({"url":f"u{i}","country":"B","text":f"Other post {i}",
                                     "translation":f"Other translation {i}","new_label":"no",
                                     "note":"annotation metadata","is_climate_change_related":"no"})
                writer.writerow({"url":"u20","country":"C","text":"uncertain post",
                                 "translation":"uncertain translation","new_label":"unsure"})
            prepare(SimpleNamespace(input=str(source),label_column="new_label",
                dev_output=str(root/"climate_dev.csv"),split_dir=str(root/"splits"),
                test_output=str(root/"blind.csv"),test_fraction=0.1,seed=0,overwrite=False))
            with (root/"climate_dev.csv").open(newline="",encoding="utf-8") as f:
                dev=list(csv.DictReader(f))
            self.assertTrue(all(row["label"] in {"climate","non-climate"} for row in dev))
            self.assertEqual(dev[0]["translation"].startswith("English translation") or
                             dev[0]["translation"].startswith("Other translation"),True)
            self.assertIn("note",dev[0]); self.assertIn("is_climate_change_related",dev[0])
            self.assertTrue((root/"splits"/"train.csv").is_file())
            self.assertTrue((root/"splits"/"validation.csv").is_file())

    def test_attention_mask_pooling_and_freezing(self):
        model = JevModel(FakeBackbone())
        ids = torch.tensor([[1, 2, 0], [0, 3, 4]])
        mask = torch.tensor([[1, 1, 0], [0, 1, 1]])
        features = model.extract_features(ids, mask)
        expected = torch.stack([model.backbone.embedding(torch.tensor(2)), model.backbone.embedding(torch.tensor(4))])
        self.assertTrue(torch.allclose(features, expected))
        model.train(); logits = model(ids, mask)
        self.assertEqual(logits.shape, (2, len(LABELS))); self.assertFalse(model.backbone.training)
        logits.sum().backward()
        self.assertTrue(all(p.grad is None for p in model.backbone.parameters()))
        self.assertIsNotNone(model.score.weight.grad)

    def test_smoke_test_checks_finite_head_only_update(self):
        from train import smoke_test
        model = JevModel(FakeBackbone())
        self.assertTrue(smoke_test(model, TinyTokenizer(), torch.device("cpu"), max_length=128))

    def test_prompt_truncation_preserves_primary_post(self):
        tokenizer=FakeTokenizer()
        ids,mask=encode(tokenizer,["long context "*20+"Primary social media post:\nKEEP POST"],torch.device("cpu"),max_length=28)
        decoded="".join(chr((int(token)-1)%200) for token in ids[0].tolist() if int(token) not in {0,201,202})
        self.assertLessEqual(ids.shape[1],28)
        self.assertIn("KEEP POST",decoded)

    def test_head_save_load(self):
        a, b = JevModel(FakeBackbone()), JevModel(FakeBackbone())
        a.input_config = {"max_length": 128, "codebook_mode": "full_codebook", "codebook_text": "criteria"}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "head.pt"; save_head(a, path); load_head(b, path)
            self.assertTrue(torch.equal(a.score.weight, b.score.weight))
            self.assertEqual(b.input_config, a.input_config)
            self.assertEqual(read_head_metadata(path)["input_config"], a.input_config)

    def test_binary_head_checkpoint_restores_label_mapping(self):
        binary_labels = (LABELS[0], LABELS[1])
        source, destination = JevModel(FakeBackbone(), labels=binary_labels), JevModel(FakeBackbone())
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "binary.pt"
            save_head(source, path)
            load_head(destination, path)
            self.assertEqual(destination.labels, binary_labels)
            self.assertEqual(destination.score.out_features, 2)

    def test_cache_metadata(self):
        tokenizer = type("Tok", (), {"name_or_path": "fake", "padding_side": "right", "pad_token_id": 0, "truncation_side": "right"})()
        first = cache_metadata(tokenizer, 192, fingerprint_texts(["a"]))
        second = cache_metadata(tokenizer, 128, fingerprint_texts(["a"]))
        self.assertNotEqual(first, second)
        self.assertNotEqual(fingerprint_texts(["a"]), fingerprint_texts(["b"]))

    def test_embedding_cache_fingerprint_includes_metadata(self):
        from extract_embeddings import fingerprint_dataset
        rows = [{"id": "1", "text": "post", "translation": "", "label": "climate", "country": "A"}]
        first = fingerprint_dataset(rows, ["Primary social media post:\npost"])
        changed = [dict(rows[0], country="B")]
        self.assertNotEqual(first, fingerprint_dataset(changed, ["Primary social media post:\npost"]))
        changed_translation = [dict(rows[0], translation="English translation")]
        self.assertNotEqual(first, fingerprint_dataset(changed_translation, ["Primary social media post:\npost"]))

    def test_grouped_cv_separation(self):
        from nested_cv import feasible_splits, groups_for
        rows = []
        for label in (0, 1):
            for account in range(10):
                rows.append({"id": f"{label}-{account}-a", "account": f"{label}-{account}",
                             "text": f"unique post {label} {account} first", "label": label})
                rows.append({"id": f"{label}-{account}-b", "account": f"{label}-{account}",
                             "text": f"unique post {label} {account} second", "label": label})
        y = torch.tensor([r["label"] for r in rows]).numpy()
        groups = groups_for(rows, use_account=True)
        folds = feasible_splits(y, groups, requested=5, seed=7)
        for train_ids, val_ids in folds:
            self.assertFalse(set(groups[train_ids]) & set(groups[val_ids]))
            self.assertTrue(set(y[train_ids]) == {0, 1})
            self.assertTrue(set(y[val_ids]) == {0, 1})

    def test_nested_cv_writes_out_of_fold_scores(self):
        from nested_cv import run as run_cv
        with tempfile.TemporaryDirectory() as d:
            rows=[]; vectors=[]; labels=[]
            for label_index, label in enumerate((LABELS[0], LABELS[1])):
                for account in range(10):
                    for copy in range(2):
                        ident = f"{label_index}-{account}-{copy}"
                        rows.append({"id":ident,"text":f"unique {label_index} account {account} copy {copy}",
                                     "account":f"{label_index}-{account}","label":label,
                                     "text_source":"original","country":"A"})
                        vectors.append([float(label_index), float(1-label_index), account / 10])
                        labels.append(label)
            cache_path=Path(d)/"cache.pt"
            torch.save({"metadata":{"backbone_checkpoint":"Qwen/Qwen2.5-1.5B-Instruct"},
                        "rows":rows,"ids":[r["id"] for r in rows],"labels":labels,
                        "class_labels":[LABELS[0],LABELS[1]],"features":torch.tensor(vectors)},cache_path)
            run_cv(SimpleNamespace(cache=str(cache_path),output_dir=d,binary_only=True,outer_folds=2,
                inner_folds=2,seed=3,group_by_account=True,numeric_features=[],categorical_features=[],
                c_values=[1.0],thresholds=[0.5],class_weight=None,metadata_groups=[]))
            pred_path=Path(d)/"qwen2.5-1.5b"/"predictions.csv"
            with pred_path.open(newline="",encoding="utf-8") as f:
                predictions=list(csv.DictReader(f))
            self.assertEqual(len(predictions),len(rows))
            self.assertTrue(all(row["fold_id"] in {"1","2"} for row in predictions))
            self.assertTrue(all(float(row["climate_score"]) >= 0 for row in predictions))

    def test_prediction_csv_format(self):
        with tempfile.TemporaryDirectory() as d:
            source, dest = Path(d)/"in.csv", Path(d)/"out.csv"
            source.write_text("text,url\nhello,#tag\n", encoding="utf-8")
            cols, rows = read_posts(source)
            pred = [{"predicted_label":"climate", "confidence":0.8,
                     "climate_probability":0.8, "non_climate_probability":0.1,
                     "not_sufficient_context_probability":0.1}]
            write_predictions(cols, rows, pred, dest)
            with dest.open(newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f); result = next(reader)
            self.assertEqual(result["url"], "#tag")
            self.assertEqual(result["predicted_label"], "climate")
            self.assertIn("non_climate_probability", result)

    def test_cached_cpu_classifier_training(self):
        from train_cached import run as run_cached
        with tempfile.TemporaryDirectory() as d:
            rows=[]; vectors=[]; labels=[]
            for i in range(40):
                label=LABELS[0] if i<20 else LABELS[1]
                rows.append({"id":str(i),"text":f"post {i}","translation":"","label":label})
                vectors.append([float(i>=20), float(i<20), i/40])
                labels.append(label)
            cache_path=Path(d)/"synthetic.pt"
            torch.save({"metadata":{"backbone_checkpoint":"Qwen/Qwen2.5-1.5B-Instruct"},
                        "ids":[r["id"] for r in rows],"labels":labels,
                        "class_labels":[LABELS[0],LABELS[1]],
                        "features":torch.tensor(vectors),"rows":rows},cache_path)
            run_cached(SimpleNamespace(cache=str(cache_path),binary_only=True,seed=0,
                numeric_features=[],categorical_features=[],output_dir=d,classifier="torch",
                lr=0.01,weight_decay=0.001,batch_size=8,epochs=3,patience=2,class_weight=None))
            out=Path(d)/"qwen2.5-1.5b"/"development_metrics.json"
            self.assertTrue(out.is_file())
            self.assertFalse(__import__("json").loads(out.read_text())["test_data_used"])


if __name__ == "__main__": unittest.main()
