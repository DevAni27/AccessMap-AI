"""The NLI wrapper, training loop and saved model, on a tiny random model built
locally (no download). Skipped when torch / transformers are not installed."""

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from app.ml import text_model as tm          # noqa: E402
from app.ml.text_tasks import FEATURE_KEYS, Thresholds, training_pairs   # noqa: E402

WORDS = "amanora mall has a ramp lift no lifts the place this text is about in pune wheelchair users or".split()


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny_nli")
    (path / "vocab.txt").write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", ":", ".", ","] + WORDS))
    tok = transformers.BertTokenizerFast(vocab_file=str(path / "vocab.txt"))
    tok.save_pretrained(path)
    # label order on purpose different from ours: the wrapper must map by name
    cfg = transformers.DebertaV2Config(vocab_size=len(tok), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                                       intermediate_size=32, num_labels=3, type_vocab_size=2,
                                       id2label={0: "CONTRADICTION", 1: "ENTAILMENT", 2: "NEUTRAL"},
                                       label2id={"CONTRADICTION": 0, "ENTAILMENT": 1, "NEUTRAL": 2})
    torch.manual_seed(0)
    transformers.DebertaV2ForSequenceClassification(cfg).save_pretrained(path)
    return path


def rows():
    none = {k: "not_stated" for k in FEATURE_KEYS}
    return [{"id": "a", "place_key": "amanora", "place_name": "Amanora Mall", "category": "mall",
             "source": "result page", "context": "", "text": "Amanora Mall has a ramp.", "about": True,
             "labels": {**none, "ramp": "present"}},
            {"id": "b", "place_key": "amanora", "place_name": "Amanora Mall", "category": "mall",
             "source": "result page", "context": "", "text": "No lifts in Pune.", "about": False, "labels": none}]


def test_labels_are_mapped_by_name_and_probabilities_sum_to_one(tiny):
    s = tm.NLIScorer(str(tiny), device="cpu")
    assert s.index == {"entailment": 1, "neutral": 2, "contradiction": 0}
    probs = s.probs(training_pairs(rows()))
    assert len(probs) == 12 and all(abs(sum(p.values()) - 1) < 1e-4 for p in probs)


def test_fine_tuning_lowers_the_loss_and_calls_the_epoch_hook(tiny):
    s = tm.NLIScorer(str(tiny), device="cpu")
    pairs = training_pairs(rows()) * 4
    seen = []
    target = torch.tensor([s.index[p.nli_label] for p in pairs])

    def loss():
        s.model.eval()
        with torch.no_grad():
            return torch.nn.functional.cross_entropy(s.model(**s._encode(pairs)).logits, target).item()

    before = loss()
    tm.fine_tune(s, pairs, epochs=3, lr=5e-3, batch_size=8, on_epoch=seen.append, label_smoothing=0.0,
                 average_from=None)
    assert seen == [1, 2, 3] and loss() < before


def test_weight_averaging_is_what_is_validated_and_deployed(tiny):
    """The run with averaging follows the same trajectory as the plain run;
    the hook and the final model see the running mean of the epoch-end weights."""
    pairs = training_pairs(rows()) * 4
    key = "classifier.weight"

    def run(average_from):
        s = tm.NLIScorer(str(tiny), device="cpu")
        seen = {}
        tm.fine_tune(s, pairs, epochs=3, lr=5e-3, batch_size=8, average_from=average_from,
                     on_epoch=lambda e: seen.__setitem__(e, s.model.state_dict()[key].clone()))
        return seen, s.model.state_dict()[key].clone()

    raw, raw_final = run(None)
    avg, avg_final = run(2)
    assert torch.allclose(avg[1], raw[1]) and torch.allclose(avg[2], raw[2])       # nothing to average yet
    assert torch.allclose(avg[3], (raw[2] + raw[3]) / 2, atol=1e-6)
    assert torch.allclose(avg_final, avg[3]) and torch.allclose(raw_final, raw[3])


def test_the_saved_model_reads_sentences_with_its_thresholds(tiny, tmp_path):
    s = tm.NLIScorer(str(tiny), device="cpu")
    s.save(tmp_path)
    tm.save_meta(tmp_path, {"kind": "fine_tuned", "thresholds": {"about": 0.0, "feature": 0.0}})
    model = tm.TextAccessModel(tmp_path, device="cpu")
    assert model.thresholds == Thresholds(0.0, 0.0)
    found = model.read("Amanora Mall", "mall", [{"text": "Amanora Mall has a ramp.", "source": "result page",
                                                  "url": "https://x.example/"}])
    assert len(found) == 1 and found[0].url == "https://x.example/"           # about threshold 0: always kept
    assert all(f["label"] in ("present", "absent") for f in found[0].features.values())


def test_a_missing_model_says_how_to_make_one(tmp_path):
    with pytest.raises(FileNotFoundError, match="train_text_model.py"):
        tm.TextAccessModel(tmp_path)
