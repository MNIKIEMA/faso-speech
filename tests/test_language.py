from faso_speech.extraction import processing_language, reclassify_moore_glosses
from faso_speech.language import (
    infer_app_builder_language,
    infer_text_language,
    looks_french,
    looks_french_in_moore,
)
from faso_speech.scraping.app_builder import parse_text_blocks


def test_moore_sentence_with_shared_french_stopwords_stays_moore():
    text = "n le wẽ yɛsa:"

    assert not looks_french(text)
    assert infer_text_language(text, "moore") == "moore"
    assert (
        infer_app_builder_language(
            node_html='<div class="txs bdit" id="T1">n le wẽ yɛsa:</div>',
            text=text,
            source_language="moore",
        )
        == "moore"
    )


def test_french_translation_with_function_words_is_french():
    text = "La perdrix dit que tant qu il y a la vie il y a des oeufs."

    assert looks_french(text)
    assert infer_text_language(text, "moore") == "french"


def test_short_french_dioula_fragments_are_french():
    texts = [
        "La poule et le scorpion",
        "Un jour,",
        "Oui !",
        "ton ventre est plein,",
        "si non,",
        "Une fois sortie,",
        "singe,",
        "Chaque jour,",
        "Quand elle finit de travailler,",
        "personne ne sait comment le monde va finir mon enfant .»",
        "doucement,",
        "Su r ce fait,",
        "le lionceau pleure.",
        "Elle dit :",
        "sommes-nous pareils ?",
    ]

    for text in texts:
        assert looks_french(text)
        assert infer_text_language(text, "dioula") == "french"


def test_legacy_app_builder_scraper_does_not_trust_bdit_alone():
    html = """
    <div id="T1" class="txs bdit">n le wẽ yɛsa:</div>
    <div id="T2" class="txs bdit">C'est bon.</div>
    """

    assert parse_text_blocks(html) == [
        {"label": "1", "language_hint": "", "text": "n le wẽ yɛsa:"},
        {"label": "2", "language_hint": "french", "text": "C'est bon."},
    ]


def test_app_builder_marks_french_without_bdit_hint():
    assert (
        infer_app_builder_language(
            node_html='<div class="txs" id="T2">C est un bon repas.</div>',
            text="C est un bon repas.",
            source_language="dioula",
        )
        == "french"
    )


def test_extraction_reclassifies_archived_dioula_french_text():
    language, review_note = processing_language(
        {"language": "dioula", "text": "C est un bon repas."},
        {"language": "dioula"},
    )

    assert language == "french"
    assert review_note == "language_reclassified:dioula->french"


def test_extraction_trusts_archived_text_language():
    language, review_note = processing_language(
        {"language": "moore", "text": "Le y n wa."},
        {"language": "moore"},
    )

    assert language == "moore"
    assert review_note == ""


def gloss_row(label, start, text, language="moore", record="moore-proverbes-vol1-01-001-006"):
    return {
        "chunk_id": f"{record}_{label}",
        "record_id": record,
        "start": start,
        "text": text,
        "language": language,
        "review_note": "",
    }


def test_french_gloss_fragment_between_french_blocks_is_relabelled():
    rows = [
        gloss_row("6e", 137.0, "C’est encore mieux).", "french"),
        gloss_row("6f", 138.54, "Autrement dit,"),
        gloss_row("6g", 139.96, "mieux vaut prévenir que guérir.", "french"),
        gloss_row("6h", 143.0, "Bas-m goabga,"),
    ]

    assert reclassify_moore_glosses(rows) == 1
    assert [row["language"] for row in rows] == ["french", "french", "french", "moore"]
    assert rows[1]["review_note"] == "language_reclassified:moore->french"


def test_moore_with_french_homographs_stays_moore():
    texts = [
        "La b wa n yãame tɩ sõyã na n paam-b lame.",
        "la a pag la a kamba.",
        "Mam na n tɩ sõsa ne naab la m wa.",
        "« Ând n maan foo Woto »?",
        "T’a le yeel-a :",
        "ka pam ye.",
    ]
    for text in texts:
        assert not looks_french_in_moore(text, french_neighbour=True)


def test_moore_fragment_without_french_neighbour_needs_more_evidence():
    assert not looks_french_in_moore("(La perdrix dit :")
    assert looks_french_in_moore("(La perdrix dit :", french_neighbour=True)
    assert looks_french_in_moore("(Lorsque la force emprunte un chemin,")
