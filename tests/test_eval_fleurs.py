"""eval/fleurs.py: the fixed sample of FLEURS utterances and the plan of the test clips."""
from eval import fleurs

TSV = (
    "10\ta.wav\tFirst sentence.\tfirst sentence\tf i r s t |\t100\tMALE\n"
    "10\tb.wav\tFirst sentence.\tfirst sentence\tf i r s t |\t100\tFEMALE\n"
    "11\tc.wav\tSecond one.\tsecond one\ts e c |\t100\tMALE\n"
    "12\td.wav\tThird, with \"3\" words.\tthird with 3 words\tt |\t100\tFEMALE\n"
)


def test_read_tsv(tmp_path):
    path = tmp_path / "test.tsv"
    path.write_text(TSV, encoding="utf-8")
    rows = fleurs.read_tsv(path)
    assert len(rows) == 4
    assert rows[0] == {"id": "10", "file": "a.wav", "text": "First sentence."}
    assert rows[3]["text"] == 'Third, with "3" words.'


def rows(n):
    return [{"id": str(i // 2), "file": f"{i}.wav", "text": f"text {i // 2}"} for i in range(n)]


def test_sample_takes_each_sentence_once():
    picked = fleurs.sample_rows(rows(40), n=10, seed=1)
    assert len(picked) == 10
    assert len({r["id"] for r in picked}) == 10


def test_sample_is_the_same_for_the_same_seed():
    assert fleurs.sample_rows(rows(40), 10, seed=1) == fleurs.sample_rows(rows(40), 10, seed=1)
    assert fleurs.sample_rows(rows(40), 10, seed=1) != fleurs.sample_rows(rows(40), 10, seed=2)


def test_sample_never_asks_for_more_than_there_is():
    assert len(fleurs.sample_rows(rows(6), n=10, seed=1)) == 3


def test_plan_cuts_the_sample_into_clips_with_seeded_gaps():
    picked = fleurs.sample_rows(rows(60), 25, seed=1)
    plan = fleurs.plan_clips(picked, per_clip=10, seed=1)
    assert [len(c["files"]) for c in plan] == [10, 10, 5]
    assert all(len(c["gaps"]) == len(c["files"]) - 1 for c in plan)
    assert all(g in fleurs.GAPS_S for c in plan for g in c["gaps"])
    assert [f for c in plan for f in c["files"]] == [r["file"] for r in picked]
    assert plan == fleurs.plan_clips(picked, per_clip=10, seed=1)


def test_the_committed_sample_is_well_formed():
    manifest = fleurs.load_manifest()
    assert manifest["dataset"] == "google/fleurs"
    assert set(manifest["languages"]) == set(fleurs.LANGUAGES)
    for lang, entry in manifest["languages"].items():
        files = [f for c in entry["clips"] for f in c["files"]]
        assert len(files) == len(set(files)) >= 60
        assert len(entry["utterances"]) == len(files)
